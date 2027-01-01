import Foundation

enum EngineError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self {
        case .message(let text): return text
        }
    }
}

final class EngineClient: @unchecked Sendable {
    private var process: Process?
    private var port: Int = 0
    private var token: String = ""
    private let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 8
        config.timeoutIntervalForResource = 30
        return URLSession(configuration: config)
    }()

    deinit { stop() }

    func start() throws {
        stop()
        let python = try Self.findPython()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: python)
        proc.arguments = ["-u", "-m", "ocompute.macd"]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        if let site = Self.bundledSitePath() {
            let existing = env["PYTHONPATH"] ?? ""
            env["PYTHONPATH"] = existing.isEmpty ? site : site + ":" + existing
        }
        proc.environment = env
        let out = Pipe()
        let err = Pipe()
        proc.standardOutput = out
        proc.standardError = err
        proc.standardInput = FileHandle.nullDevice
        try proc.run()
        process = proc

        let handle = out.fileHandleForReading
        let line = try Self.readLine(from: handle, timeout: 12)
        guard let data = line.data(using: .utf8) else {
            throw EngineError.message("The coordinator printed nothing.")
        }
        let hello: Handshake
        do {
            hello = try JSONDecoder().decode(Handshake.self, from: data)
        } catch {
            let stderr = String(data: err.fileHandleForReading.availableData, encoding: .utf8) ?? ""
            throw EngineError.message("The coordinator did not start. \(line) \(stderr)".trimmingCharacters(in: .whitespacesAndNewlines))
        }
        guard hello.ok else {
            throw EngineError.message("The coordinator refused to start.")
        }
        port = hello.port
        token = hello.token
    }

    func stop() {
        process?.terminate()
        process = nil
        port = 0
        token = ""
    }

    func status() async throws -> FabricStatus {
        try await get("/v1/status")
    }

    func submit(job: Data) async throws -> JobStatus {
        try await send("/v1/jobs", method: "POST", body: job)
    }

    func job(_ id: String) async throws -> JobStatus {
        try await get("/v1/jobs/\(id)")
    }

    func result(_ id: String) async throws -> JobResult {
        try await get("/v1/jobs/\(id)/result")
    }

    private func get<T: Decodable>(_ path: String) async throws -> T {
        try await send(path, method: "GET", body: nil)
    }

    private func send<T: Decodable>(_ path: String, method: String, body: Data?) async throws -> T {
        guard port != 0, let url = URL(string: "http://127.0.0.1:\(port)\(path)") else {
            throw EngineError.message("The coordinator is not running.")
        }
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await session.data(for: req)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code >= 400 {
            if let api = try? JSONDecoder().decode(APIError.self, from: data) {
                throw EngineError.message(api.error)
            }
            throw EngineError.message("The coordinator returned HTTP \(code).")
        }
        do {
            return try JSONDecoder().decode(T.self, from: data)
        } catch {
            throw EngineError.message("Could not read the coordinator's answer.")
        }
    }

    static func findPython() throws -> String {
        let env = ProcessInfo.processInfo.environment
        var candidates: [String] = []
        if let custom = env["OCOMPUTE_PYTHON"], !custom.isEmpty {
            candidates.append(custom)
        }
        candidates += [
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
        ]
        if let path = env["PATH"] {
            for dir in path.split(separator: ":") {
                candidates.append("\(dir)/python3")
            }
        }
        var seen = Set<String>()
        for candidate in candidates where seen.insert(candidate).inserted {
            if FileManager.default.isExecutableFile(atPath: candidate), pythonHasOcompute(candidate) {
                return candidate
            }
        }
        throw EngineError.message("Python 3 with ocompute and numpy is required. Install with pip install -e . from the ocompute repo, or set OCOMPUTE_PYTHON.")
    }

    static func pythonHasOcompute(_ python: String) -> Bool {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: python)
        proc.arguments = ["-c", "import ocompute, numpy"]
        var env = ProcessInfo.processInfo.environment
        if let site = bundledSitePath() {
            let existing = env["PYTHONPATH"] ?? ""
            env["PYTHONPATH"] = existing.isEmpty ? site : site + ":" + existing
        }
        proc.environment = env
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
            proc.waitUntilExit()
            return proc.terminationStatus == 0
        } catch {
            return false
        }
    }

    static func bundledSitePath() -> String? {
        if let resource = Bundle.main.resourcePath {
            let site = (resource as NSString).appendingPathComponent("site")
            let marker = (site as NSString).appendingPathComponent("ocompute/macd.py")
            if FileManager.default.fileExists(atPath: marker) {
                return site
            }
        }
        let cwd = FileManager.default.currentDirectoryPath
        let guesses = [
            (cwd as NSString).appendingPathComponent("src"),
            ((cwd as NSString).deletingLastPathComponent as NSString).appendingPathComponent("src"),
            (((cwd as NSString).deletingLastPathComponent as NSString).deletingLastPathComponent as NSString).appendingPathComponent("src"),
        ]
        for site in guesses {
            let marker = (site as NSString).appendingPathComponent("ocompute/macd.py")
            if FileManager.default.fileExists(atPath: marker) {
                return site
            }
        }
        return nil
    }

    private static func readLine(from handle: FileHandle, timeout: TimeInterval) throws -> String {
        let deadline = Date().addingTimeInterval(timeout)
        var buffer = Data()
        while Date() < deadline {
            let chunk = handle.availableData
            if chunk.isEmpty {
                Thread.sleep(forTimeInterval: 0.05)
                continue
            }
            buffer.append(chunk)
            if let range = buffer.range(of: Data([0x0A])) {
                let line = buffer.subdata(in: buffer.startIndex..<range.lowerBound)
                return String(data: line, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            }
        }
        throw EngineError.message("The coordinator did not announce a port.")
    }
}
