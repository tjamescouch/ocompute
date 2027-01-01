import Foundation
import SwiftUI
import OComputeProtocol
import UIKit

@MainActor
final class AppModel: ObservableObject {
    @Published var host = ""
    @Published var port = "7117"
    @Published var room = ""
    @Published var pastedAddress = ""
    @Published var enabled = false
    @Published var foreground = true
    @Published var status = "Off. Turn the switch on to join a ring on this LAN."
    @Published var currentJob = "None"
    @Published var throughput = "—"
    @Published var lastSelfTest = "Not run yet."
    @Published var capability = DeviceCapability.current(metal: nil)

    private var metal: MetalMatmul?
    private var runner: StageRunner
    private var client: RingClient?
    private var worker: Task<Void, Never>?
    private var session = 0

    init() {
        metal = try? MetalMatmul()
        runner = StageRunner(metal: metal)
        capability = DeviceCapability.current(metal: metal)
    }

    var canCompute: Bool { enabled && foreground }

    func applyPastedAddress() {
        guard let parsed = RingMessages.parseRoomAddress(pastedAddress) else {
            status = "Paste the full address ocompute printed, including #room=…"
            return
        }
        host = parsed.host
        port = String(parsed.port)
        room = parsed.room
        status = "Address read. Turn the switch on to join."
    }

    func setEnabled(_ on: Bool) {
        enabled = on
        UIApplication.shared.isIdleTimerDisabled = on && foreground
        if on {
            startIfAllowed()
        } else {
            stopWorker(reason: "Off. Compute stopped.")
        }
    }

    func sceneChanged(_ phase: ScenePhase) {
        foreground = phase == .active
        UIApplication.shared.isIdleTimerDisabled = enabled && foreground
        if canCompute {
            startIfAllowed()
        } else if enabled && !foreground {
            stopWorker(reason: "Paused. Compute runs only while the app is in the foreground.")
        }
    }

    func runSelfTest() {
        guard let metal else {
            lastSelfTest = "Metal is not available on this device."
            return
        }
        do {
            let report = try SelfTest.run(metal: metal)
            lastSelfTest = String(
                format: "max error %.3g · %@ · kernel %.2f ms · sha256 %@",
                report.maxError,
                report.passed ? "PASS" : "FAIL",
                report.kernelS * 1000,
                report.hash
            )
        } catch {
            lastSelfTest = error.localizedDescription
        }
    }

    private func startIfAllowed() {
        guard canCompute else { return }
        guard worker == nil else { return }
        guard let portNumber = Int(port), !host.isEmpty, !room.isEmpty else {
            status = "Enter the coordinator host, port and room key, or paste the ring address."
            enabled = false
            return
        }
        let endpoint = RingEndpoint(host: host.trimmingCharacters(in: .whitespaces), port: portNumber, room: room)
        let adapter = capability.gpuName
        let client = RingClient(runner: runner)
        client.onStatus = { [weak self] text in Task { @MainActor in self?.status = text } }
        client.onJob = { [weak self] text in Task { @MainActor in self?.currentJob = text } }
        client.onThroughput = { [weak self] jobsPerS in
            Task { @MainActor in self?.throughput = String(format: "%.2f jobs/s", jobsPerS) }
        }
        self.client = client
        status = "Connecting…"
        session += 1
        let mine = session
        worker = Task { [weak self] in
            do {
                try await client.run(
                    endpoint: endpoint,
                    info: .init(gpu: true, adapter: adapter, links: false),
                    shouldContinue: { [weak self] in
                        guard let self else { return false }
                        return await MainActor.run { self.canCompute && self.session == mine }
                    }
                )
            } catch is CancellationError {
                // switched off
            } catch {
                await MainActor.run {
                    self?.status = error.localizedDescription
                    self?.enabled = false
                }
            }
            await MainActor.run { self?.worker = nil }
        }
    }

    private func stopWorker(reason: String) {
        session += 1
        worker?.cancel()
        worker = nil
        client = nil
        currentJob = "None"
        status = reason
        UIApplication.shared.isIdleTimerDisabled = false
    }
}
