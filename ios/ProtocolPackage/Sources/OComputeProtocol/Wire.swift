import Foundation

/// ocompute `wire.py` frames: a little-endian JSON header, then raw array bytes.
/// Stream messages wrap that payload in an 8-byte little-endian length.
public enum Wire {
    public static let maxFrame = 8 << 30
    public static let dtypes: [String: Int] = [
        "uint8": 1, "uint32": 4, "int32": 4, "int64": 8, "uint64": 8,
        "float16": 2, "float32": 4, "float64": 8,
    ]

    public struct ArrayBuffer: Equatable {
        public var dtype: String
        public var shape: [Int]
        public var data: Data

        public init(dtype: String, shape: [Int], data: Data) {
            self.dtype = dtype
            self.shape = shape
            self.data = data
        }

        public var count: Int {
            shape.reduce(1, *)
        }
    }

    public struct Frame {
        public var head: [String: Any]
        public var arrays: [ArrayBuffer]

        public init(head: [String: Any], arrays: [ArrayBuffer]) {
            self.head = head
            self.arrays = arrays
        }
    }

    public enum WireError: Error, Equatable {
        case truncated
        case unknownDtype(String)
        case negativeDimension
        case notAStream
        case json
        case sizeMismatch
    }

    /// Same layout as `ocompute.wire.pack`: `<I` header length, JSON, then arrays.
    public static func pack(head: [String: Any], arrays: [ArrayBuffer]) throws -> Data {
        var object = head
        object["arrays"] = arrays.map { ["dtype": $0.dtype, "shape": $0.shape] as [String: Any] }
        let header = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        var out = Data()
        var n = UInt32(header.count).littleEndian
        withUnsafeBytes(of: &n) { out.append(contentsOf: $0) }
        out.append(header)
        for array in arrays {
            try check(array)
            out.append(array.data)
        }
        return out
    }

    public static func unpack(_ data: Data) throws -> Frame {
        guard data.count >= 4 else { throw WireError.truncated }
        let n = Int(data.prefix(4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self).littleEndian })
        guard n <= data.count - 4 else { throw WireError.truncated }
        let headerData = data.subdata(in: 4..<(4 + n))
        guard var head = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw WireError.json
        }
        guard let specs = head.removeValue(forKey: "arrays") as? [[String: Any]] else {
            throw WireError.json
        }
        var arrays: [ArrayBuffer] = []
        var at = 4 + n
        for spec in specs {
            guard let dtype = spec["dtype"] as? String else { throw WireError.json }
            guard let item = dtypes[dtype] else { throw WireError.unknownDtype(dtype) }
            let shape = try shape(of: spec["shape"])
            var size = 1
            for dim in shape {
                if dim < 0 { throw WireError.negativeDimension }
                size *= dim
            }
            let bytes = size * item
            let end = at + bytes
            guard end <= data.count else { throw WireError.truncated }
            arrays.append(ArrayBuffer(dtype: dtype, shape: shape, data: data.subdata(in: at..<end)))
            at = end
        }
        return Frame(head: head, arrays: arrays)
    }

    /// `wire.write`: 8-byte length, then the packed frame.
    public static func writeStream(head: [String: Any], arrays: [ArrayBuffer]) throws -> Data {
        let payload = try pack(head: head, arrays: arrays)
        var out = Data()
        var n = UInt64(payload.count).littleEndian
        withUnsafeBytes(of: &n) { out.append(contentsOf: $0) }
        out.append(payload)
        return out
    }

    public static func readStream(_ data: Data) throws -> Frame? {
        if data.isEmpty { return nil }
        guard data.count >= 8 else { throw WireError.notAStream }
        let raw = data.prefix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
        guard raw <= UInt64(maxFrame) else { throw WireError.notAStream }
        let size = Int(raw)
        guard data.count >= 8 + size else { throw WireError.truncated }
        return try unpack(data.subdata(in: 8..<(8 + size)))
    }

    public static func floats32(_ array: ArrayBuffer) throws -> [Float] {
        guard array.dtype == "float32" else { throw WireError.unknownDtype(array.dtype) }
        try check(array)
        return array.data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self))
        }
    }

    public static func float32Array(_ values: [Float], shape: [Int]) -> ArrayBuffer {
        var copy = values
        let data = copy.withUnsafeMutableBytes { Data($0) }
        return ArrayBuffer(dtype: "float32", shape: shape, data: data)
    }

    private static func check(_ array: ArrayBuffer) throws {
        guard let item = dtypes[array.dtype] else { throw WireError.unknownDtype(array.dtype) }
        var size = 1
        for dim in array.shape {
            if dim < 0 { throw WireError.negativeDimension }
            size *= dim
        }
        guard array.data.count == size * item else { throw WireError.sizeMismatch }
    }

    private static func shape(of value: Any?) throws -> [Int] {
        guard let raw = value as? [Any] else { throw WireError.json }
        return try raw.map { item in
            if let i = item as? Int { return i }
            if let n = item as? NSNumber { return n.intValue }
            throw WireError.json
        }
    }
}
