import Foundation

/// Browser-ring HTTP paths and JSON bodies from `backends/browser.py` and `web/ring.js`.
public enum RingMessages {
    public static let defaultPort = 7117
    public static let protocolNote = "browser-ring HTTP + ocompute.wire frames"

    public struct JoinInfo: Equatable {
        public var gpu: Bool
        public var adapter: String
        public var links: Bool
        public var jsOps: Double
        public var f16: Bool

        public init(gpu: Bool, adapter: String, links: Bool = false, jsOps: Double = 1e8, f16: Bool = false) {
            self.gpu = gpu
            self.adapter = adapter
            self.links = links
            self.jsOps = jsOps
            self.f16 = f16
        }

        public var json: [String: Any] {
            [
                "gpu": gpu,
                "adapter": adapter,
                "links": links,
                "jsOps": jsOps,
                "f16": f16,
            ]
        }
    }

    public static func joinBody(info: JoinInfo) throws -> Data {
        try JSONSerialization.data(withJSONObject: ["info": info.json], options: [.sortedKeys])
    }

    public static func pollBody(cadence: Double, links: [Int], boot: String?, status: [String: Int]?) throws -> Data {
        var body: [String: Any] = [
            "cadence": cadence,
            "links": links,
        ]
        if let boot { body["boot"] = boot }
        if let status { body["status"] = status }
        return try JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
    }

    public static func parseJoin(_ data: Data) throws -> (id: Int, peers: [Int]) {
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let id = intValue(obj["id"])
        else { throw Wire.WireError.json }
        let peers = (obj["peers"] as? [Any] ?? []).compactMap(intValue)
        return (id, peers)
    }

    public static func parsePoll(_ data: Data) throws -> (job: Int, boot: String?) {
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Wire.WireError.json
        }
        return (intValue(obj["job"]) ?? 0, obj["boot"] as? String)
    }

    /// Result body the ring coordinator unpacks in `BrowserRing._run`.
    public static func resultHead(records: [[String: Any]], healed: Int, ms: Double) -> [String: Any] {
        ["records": records, "healed": healed, "ms": ms]
    }

    public static func record(stage: Int, peer: Int, kind: String, note: String, ms: Double, device: String, inBytes: Int) -> [String: Any] {
        [
            "stage": stage,
            "peer": peer,
            "kind": kind,
            "note": note,
            "ms": ms,
            "device": device,
            "in_bytes": inBytes,
        ]
    }

    public static func parseRoomAddress(_ text: String) -> (host: String, port: Int, room: String)? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed), let host = url.host, !host.isEmpty else { return nil }
        let port = url.port ?? defaultPort
        let fragment = url.fragment ?? ""
        var room = ""
        for part in fragment.split(separator: "&") {
            let kv = part.split(separator: "=", maxSplits: 1)
            if kv.count == 2, kv[0] == "room" {
                room = String(kv[1]).removingPercentEncoding ?? String(kv[1])
            }
        }
        guard !room.isEmpty else { return nil }
        return (host, port, room)
    }

    private static func intValue(_ value: Any?) -> Int? {
        if let i = value as? Int { return i }
        if let n = value as? NSNumber { return n.intValue }
        return nil
    }
}
