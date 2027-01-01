import Foundation
import OComputeProtocol

struct RingEndpoint {
    var host: String
    var port: Int
    var room: String

    var baseURL: URL {
        URL(string: "http://\(host):\(port)/")!
    }
}

enum RingClientError: LocalizedError {
    case refused(Int)
    case message(String)
    var errorDescription: String? {
        switch self {
        case .refused(let code): return "The ring refused this node (\(code)). Check the room key."
        case .message(let s): return s
        }
    }
}

/// Speaks the existing browser-ring protocol: join, poll, fetch a job frame, post a result.
/// Joins with `links: false`, the same path ocompute already uses for a peer without WebRTC.
final class RingClient {
    private let session: URLSession
    private let runner: StageRunner
    private(set) var peerId = 0
    var onStatus: ((String) -> Void)?
    var onJob: ((String) -> Void)?
    var onThroughput: ((Double) -> Void)?

    init(runner: StageRunner) {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 20
        config.waitsForConnectivity = false
        self.session = URLSession(configuration: config)
        self.runner = runner
    }

    func run(endpoint: RingEndpoint, info: RingMessages.JoinInfo, shouldContinue: @escaping () -> Bool) async throws {
        peerId = 0
        onStatus?("Joining \(endpoint.host):\(endpoint.port)")
        let joinData = try await post(endpoint, path: "join", body: try RingMessages.joinBody(info: info), peer: 0)
        let joined = try RingMessages.parseJoin(joinData)
        peerId = joined.id
        onStatus?("Joined as peer \(peerId). Waiting for work.")

        var boot: String?
        var misses = 0
        var last = CFAbsoluteTimeGetCurrent()
        var cadence = 1.0
        var jobsDone = 0
        var kernelS = 0.0
        let started = CFAbsoluteTimeGetCurrent()

        while shouldContinue() && misses < 5 {
            do {
                let now = CFAbsoluteTimeGetCurrent()
                cadence = 0.7 * cadence + 0.3 * min(1, 1 / max(now - last, 0.001))
                last = now
                let pollBody = try RingMessages.pollBody(cadence: cadence, links: [], boot: boot, status: nil)
                let pollData = try await post(endpoint, path: "poll", body: pollBody, peer: peerId)
                let poll = try RingMessages.parsePoll(pollData)
                boot = poll.boot ?? boot
                misses = 0
                if poll.job != 0 {
                    try await take(job: poll.job, endpoint: endpoint)
                    jobsDone += 1
                    kernelS = CFAbsoluteTimeGetCurrent() - started
                    onThroughput?(Double(jobsDone) / max(kernelS, 0.001))
                }
            } catch {
                misses += 1
                onStatus?("Ring poll failed: \(error.localizedDescription)")
                try await Task.sleep(nanoseconds: 500_000_000)
            }
        }
        if shouldContinue() {
            throw RingClientError.message("Lost the ring after repeated poll failures.")
        }
    }

    private func take(job: Int, endpoint: RingEndpoint) async throws {
        onJob?("Job \(job)")
        onStatus?("Running job \(job)")
        let frameData = try await get(endpoint, path: "job?id=\(job)")
        let frame = try Wire.unpack(frameData)
        guard let stages = frame.head["stages"] as? [[String: Any]] else {
            throw RingClientError.message("the job frame has no stages")
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        var current = frame.arrays
        var records: [[String: Any]] = []
        do {
            for (index, stage) in stages.enumerated() {
                let inBytes = current.reduce(0) { $0 + $1.data.count }
                let result = try runner.run(stage: stage, arrays: current)
                records.append(RingMessages.record(
                    stage: index,
                    peer: peerId,
                    kind: result.kind,
                    note: result.note,
                    ms: result.kernelS * 1000,
                    device: result.kind == "metal" ? "Apple GPU" : "javascriptcore",
                    inBytes: inBytes
                ))
                current = result.outputs.enumerated().map { i, array in
                    applyGive(array, like: stage, index: i)
                }
            }
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000
            let body = try Wire.pack(head: RingMessages.resultHead(records: records, healed: 0, ms: ms), arrays: current)
            _ = try await postRaw(endpoint, path: "result?id=\(job)", body: body)
            let hash = current.first.map { Digest.jobsSHA256($0.data) } ?? ""
            onJob?("Job \(job) done · sha256 \(hash.prefix(12))…")
            onStatus?("Finished job \(job)")
        } catch {
            let body = try Wire.pack(head: ["error": error.localizedDescription], arrays: [])
            _ = try? await postRaw(endpoint, path: "result?id=\(job)", body: body)
            throw error
        }
    }

    private func applyGive(_ array: Wire.ArrayBuffer, like stage: [String: Any], index: Int) -> Wire.ArrayBuffer {
        guard let gives = stage["gives"] as? [[String: Any]], index < gives.count else { return array }
        var copy = array
        if let dtype = gives[index]["dtype"] as? String { copy.dtype = dtype }
        if let shape = gives[index]["shape"] as? [Any] {
            let dims = shape.compactMap { ($0 as? Int) ?? ($0 as? NSNumber)?.intValue }
            if !dims.isEmpty { copy.shape = dims }
        }
        return copy
    }

    private func post(_ endpoint: RingEndpoint, path: String, body: Data, peer: Int) async throws -> Data {
        var req = URLRequest(url: URL(string: endpoint.baseURL.absoluteString + path)!)
        req.httpMethod = "POST"
        req.setValue(endpoint.room, forHTTPHeaderField: "X-Ring-Token")
        req.setValue(String(peer), forHTTPHeaderField: "X-Ring-Peer")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        let (data, response) = try await session.data(for: req)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code == 403 || code == 404 { throw RingClientError.refused(code) }
        if code != 200 { throw RingClientError.message("POST /\(path) returned \(code)") }
        return data
    }

    private func postRaw(_ endpoint: RingEndpoint, path: String, body: Data) async throws -> Data {
        var req = URLRequest(url: URL(string: endpoint.baseURL.absoluteString + path)!)
        req.httpMethod = "POST"
        req.setValue(endpoint.room, forHTTPHeaderField: "X-Ring-Token")
        req.setValue(String(peerId), forHTTPHeaderField: "X-Ring-Peer")
        req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        let (data, response) = try await session.data(for: req)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code != 200 { throw RingClientError.message("POST /\(path) returned \(code)") }
        return data
    }

    private func get(_ endpoint: RingEndpoint, path: String) async throws -> Data {
        var req = URLRequest(url: URL(string: endpoint.baseURL.absoluteString + path)!)
        req.setValue(endpoint.room, forHTTPHeaderField: "X-Ring-Token")
        req.setValue(String(peerId), forHTTPHeaderField: "X-Ring-Peer")
        let (data, response) = try await session.data(for: req)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code != 200 { throw RingClientError.message("GET /\(path) returned \(code)") }
        return data
    }
}
