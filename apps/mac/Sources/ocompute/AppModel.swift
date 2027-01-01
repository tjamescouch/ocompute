import AppKit
import Foundation
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class AppModel: ObservableObject {
    @Published var phase: EnginePhase = .starting
    @Published var status: FabricStatus?
    @Published var result: JobResult?
    @Published var dropTargeted = false
    @Published var banner: String = "Starting the local coordinator…"
    @Published var jobTitle: String = ""
    @Published var lastError: String = ""

    private let client = EngineClient()
    private var pollTask: Task<Void, Never>?
    private var watchingJob: String?

    var machines: [Machine] { status?.machines ?? [] }
    var job: JobStatus? { status?.job }
    var busy: Bool {
        guard let state = job?.state else { return false }
        return state == "queued" || state == "running"
    }

    func start() {
        phase = .starting
        banner = "Starting the local coordinator…"
        Task.detached { [client] in
            do {
                try client.start()
                let snap = try await client.status()
                await MainActor.run {
                    self.status = snap
                    self.phase = .ready
                    self.banner = Self.readyBanner(snap)
                    self.startPolling()
                }
            } catch {
                await MainActor.run {
                    self.phase = .failed(error.localizedDescription)
                    self.banner = error.localizedDescription
                }
            }
        }
    }

    func stop() {
        pollTask?.cancel()
        pollTask = nil
        client.stop()
    }

    func openPanel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json, UTType(filenameExtension: "ocjob") ?? .json]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.message = "Choose an ocompute job file"
        if panel.runModal() == .OK, let url = panel.url {
            submit(url: url)
        }
    }

    func submitSample(_ name: String) {
        guard let url = Bundle.main.url(forResource: name, withExtension: "ocjob", subdirectory: "Jobs")
                ?? Bundle.main.url(forResource: name, withExtension: "ocjob") else {
            lastError = "The sample job \(name).ocjob is not in this app."
            return
        }
        submit(url: url)
    }

    func submit(url: URL) {
        lastError = ""
        result = nil
        do {
            let data = try Data(contentsOf: url)
            try submit(data: data, title: url.deletingPathExtension().lastPathComponent)
        } catch {
            lastError = error.localizedDescription
        }
    }

    func submit(data: Data, title: String) {
        lastError = ""
        result = nil
        jobTitle = title
        guard (try? JSONSerialization.jsonObject(with: data)) != nil else {
            lastError = "Drop an ocompute job file: JSON with a program and inputs. Python scripts are not jobs."
            return
        }
        Task {
            do {
                let submitted = try await client.submit(job: data)
                watchingJob = submitted.id
                banner = "Running \(title)…"
                await refresh()
            } catch {
                lastError = error.localizedDescription
            }
        }
    }

    func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        guard let provider = providers.first else { return false }
        if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                let url: URL?
                if let data = item as? Data {
                    url = URL(dataRepresentation: data, relativeTo: nil)
                } else if let value = item as? URL {
                    url = value
                } else if let value = item as? NSURL {
                    url = value as URL
                } else {
                    url = nil
                }
                guard let url else { return }
                Task { @MainActor in self.submit(url: url) }
            }
            return true
        }
        if provider.hasItemConformingToTypeIdentifier(UTType.json.identifier) {
            provider.loadDataRepresentation(forTypeIdentifier: UTType.json.identifier) { data, _ in
                guard let data else { return }
                Task { @MainActor in self.submit(data: data, title: "Dropped job") }
            }
            return true
        }
        lastError = "Drop a .ocjob or .json file that ocompute already understands."
        return false
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refresh()
                try? await Task.sleep(nanoseconds: 150_000_000)
            }
        }
    }

    private func refresh() async {
        do {
            let snap = try await client.status()
            status = snap
            if phase == .ready {
                banner = Self.readyBanner(snap)
            }
            if let job = snap.job, job.state == "done", watchingJob == job.id, result?.id != job.id {
                result = try await client.result(job.id)
                watchingJob = nil
            }
            if let job = snap.job, job.state == "failed" {
                lastError = job.error ?? "The job failed."
                watchingJob = nil
            }
        } catch {
            if phase == .ready {
                lastError = error.localizedDescription
            }
        }
    }

    private static func readyBanner(_ snap: FabricStatus) -> String {
        if let job = snap.job, job.state == "running" || job.state == "queued" {
            if let done = job.done, let tiles = job.tiles, tiles > 0 {
                return "Spreading across the fabric · \(done) of \(tiles) tiles"
            }
            return "The cluster is working"
        }
        let others = snap.machines.filter { !$0.local && $0.available }.count
        if others == 0 {
            return "\(snap.host.friendly) is ready. No other machine is in the fabric."
        }
        return "\(snap.host.friendly) and \(others) other machine\(others == 1 ? "" : "s") ready."
    }
}
