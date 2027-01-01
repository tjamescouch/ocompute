import Foundation

struct Handshake: Decodable {
    var ok: Bool
    var port: Int
    var token: String
    var host: String
}

struct HostInfo: Decodable, Hashable {
    var name: String
    var friendly: String
    var system: String
    var cores: Int
}

struct DiscoveryInfo: Decodable, Hashable {
    var lan: Bool
    var registry: String
    var registryPresent: Bool
    var lanNames: [String]
    var bonjour: Bool
    var note: String

    enum CodingKeys: String, CodingKey {
        case lan, registry, bonjour, note
        case registryPresent = "registry_present"
        case lanNames = "lan_names"
    }
}

struct Machine: Decodable, Identifiable, Hashable {
    var id: String
    var name: String
    var kind: String
    var available: Bool
    var device: String
    var why: String
    var load: Double?
    var heat: Int?
    var heatSays: String
    var freeMemoryGb: Double?
    var working: Bool
    var lane: String
    var leases: Int
    var tiles: Int
    var local: Bool

    enum CodingKeys: String, CodingKey {
        case id, name, kind, available, device, why, load, heat, working, lane, leases, tiles, local
        case heatSays = "heat_says"
        case freeMemoryGb = "free_memory_gb"
    }

    var symbol: String {
        switch kind {
        case "metal", "cuda": return "cpu.fill"
        case "lan": return "laptopcomputer"
        case "fpga-board": return "memorychip"
        default: return local ? "desktopcomputer" : "server.rack"
        }
    }

    var statusWord: String {
        if working { return "Working" }
        if !available { return "Unavailable" }
        if lane == "reserve" { return "In reserve" }
        if lane == "gone" { return "Lost" }
        return "Ready"
    }
}

struct LaneShare: Decodable, Hashable {
    var name: String
    var state: String
    var why: String
    var leases: Int
    var copies: Int
    var busyS: Double
    var hot: Bool
    var working: Bool
    var tiles: Int

    enum CodingKeys: String, CodingKey {
        case name, state, why, leases, copies, hot, working, tiles
        case busyS = "busy_s"
    }
}

struct JobStatus: Decodable, Hashable {
    var id: String
    var state: String
    var submitted: Double?
    var started: Double?
    var finished: Double?
    var error: String?
    var trust: String?
    var spread: String?
    var progress: Double?
    var tiles: Int?
    var done: Int?
    var lanes: [LaneShare]?
    var note: String?
    var ranOn: [RanOn]?

    enum CodingKeys: String, CodingKey {
        case id, state, submitted, started, finished, error, trust, spread, progress, tiles, done, lanes, note
        case ranOn = "ran_on"
    }
}

struct RanOn: Decodable, Hashable {
    var machine: String
    var device: String
    var pieces: Int
    var kernelS: Double

    enum CodingKeys: String, CodingKey {
        case machine, device, pieces
        case kernelS = "kernel_s"
    }
}

struct FabricStatus: Decodable {
    var real: Bool
    var via: String
    var engine: String
    var host: HostInfo
    var discovery: DiscoveryInfo
    var machines: [Machine]
    var usable: Int
    var job: JobStatus?
    var notes: [String]
}

struct JobResult: Decodable {
    var id: String
    var state: String
    var trust: String?
    var ranOn: [RanOn]?
    var notes: [String]?
    var outputs: [JobOutput]?
    var error: String?

    enum CodingKeys: String, CodingKey {
        case id, state, trust, notes, outputs, error
        case ranOn = "ran_on"
    }
}

struct JobOutput: Decodable, Hashable {
    var dtype: String
    var shape: [Int]
    var sha256: String
    var summary: String?
}

struct APIError: Decodable {
    var error: String
}

enum EnginePhase: Equatable {
    case starting
    case ready
    case failed(String)
}
