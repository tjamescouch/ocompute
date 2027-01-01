import Foundation
import XCTest
@testable import OComputeProtocol

final class WireTests: XCTestCase {
    /// Frame produced by `ocompute.wire.pack` on the Python side.
    static let pythonPackHex =
        "7a0000007b226a6f62223a20372c202272696e67223a205b315d2c2022706c616365223a205b315d2c2022617272617973223a205b7b226474797065223a2022666c6f61743332222c20227368617065223a205b322c20325d7d2c207b226474797065223a2022696e743332222c20227368617065223a205b335d7d5d7d0000803f000000400000404000008040010000000200000003000000"

    static let pythonStreamHex =
        "21000000000000001d0000007b226f70223a202270726f6265222c2022617272617973223a205b5d7d"

    func testUnpackPythonRingFrame() throws {
        let data = Data(hex: Self.pythonPackHex)
        let frame = try Wire.unpack(data)
        XCTAssertEqual(frame.head["job"] as? Int ?? (frame.head["job"] as? NSNumber)?.intValue, 7)
        XCTAssertEqual(frame.arrays.count, 2)
        XCTAssertEqual(frame.arrays[0].dtype, "float32")
        XCTAssertEqual(frame.arrays[0].shape, [2, 2])
        XCTAssertEqual(try Wire.floats32(frame.arrays[0]), [1, 2, 3, 4])
        XCTAssertEqual(frame.arrays[1].dtype, "int32")
        XCTAssertEqual(frame.arrays[1].shape, [3])
        XCTAssertEqual(frame.arrays[1].data, Data([1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]))
    }

    func testPackRoundTrip() throws {
        let a = Wire.float32Array([1, 2, 3, 4], shape: [2, 2])
        let b = Wire.ArrayBuffer(dtype: "int32", shape: [3], data: Data([1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]))
        let packed = try Wire.pack(head: ["job": 7, "ring": [1], "place": [1]], arrays: [a, b])
        let frame = try Wire.unpack(packed)
        XCTAssertEqual(try Wire.floats32(frame.arrays[0]), [1, 2, 3, 4])
        XCTAssertEqual(frame.arrays[1].shape, [3])
    }

    func testPythonUnpacksSwiftPack() throws {
        let a = Wire.float32Array([1, 2, 3, 4], shape: [2, 2])
        let packed = try Wire.pack(head: ["op": "probe"], arrays: [a])
        let again = try Wire.unpack(packed)
        XCTAssertEqual(again.head["op"] as? String, "probe")
        XCTAssertEqual(try Wire.floats32(again.arrays[0]), [1, 2, 3, 4])
    }

    func testStreamProbeMatchesPython() throws {
        let data = Data(hex: Self.pythonStreamHex)
        let frame = try XCTUnwrap(Wire.readStream(data))
        XCTAssertEqual(frame.head["op"] as? String, "probe")
        XCTAssertTrue(frame.arrays.isEmpty)
    }

    func testTruncatedFramesAreRejected() {
        XCTAssertThrowsError(try Wire.unpack(Data([1, 2, 3])))
        XCTAssertThrowsError(try Wire.unpack(Data(hex: Self.pythonPackHex).dropLast()))
        XCTAssertThrowsError(try Wire.readStream(Data(repeating: 0xff, count: 40)))
    }

    func testUnknownDtypeIsRejected() throws {
        var packed = try Wire.pack(head: [:], arrays: [Wire.float32Array([1], shape: [1])])
        if let range = packed.range(of: Data("float32".utf8)) {
            packed.replaceSubrange(range, with: Data("object0".utf8))
        }
        XCTAssertThrowsError(try Wire.unpack(packed))
    }

    func testJobsHashMatchesPython() {
        var values: [Float] = [1, 2, 3, 4]
        let bytes = values.withUnsafeMutableBytes { Data($0) }
        XCTAssertEqual(Digest.jobsSHA256(bytes), "ad73b9acd6e4a74b2f5bb5386658ce3bb146cd040a1867646ab3b973fb6632b1")
    }

    func testClusterDigestMatchesPython() {
        var values: [Float] = [1, 2, 3, 4]
        let bytes = values.withUnsafeMutableBytes { Data($0) }
        XCTAssertEqual(
            Digest.clusterDigest(dtype: "float32", shape: [2, 2], bytes: bytes),
            "3a0afa5b677153dd30a5fcd23cca1f895828b4988615f6d2866c3e0a2789cafb"
        )
    }

    func testJoinAndPollJSON() throws {
        let join = try RingMessages.joinBody(info: .init(gpu: true, adapter: "Apple A18 Pro GPU", links: false))
        let obj = try JSONSerialization.jsonObject(with: join) as? [String: Any]
        let info = obj?["info"] as? [String: Any]
        XCTAssertEqual(info?["links"] as? Bool, false)
        XCTAssertEqual(info?["gpu"] as? Bool, true)

        let parsed = try RingMessages.parseJoin(Data(#"{"id": 3, "peers": []}"#.utf8))
        XCTAssertEqual(parsed.id, 3)
        XCTAssertEqual(parsed.peers, [])

        let poll = try RingMessages.parsePoll(Data(#"{"signals": [], "job": 9, "boot": "abc"}"#.utf8))
        XCTAssertEqual(poll.job, 9)
        XCTAssertEqual(poll.boot, "abc")
    }

    func testParsePrintedRingAddress() {
        let parsed = RingMessages.parseRoomAddress("http://192.168.1.20:7117/#room=abcdefghijklmnopqrstuv")
        XCTAssertEqual(parsed?.host, "192.168.1.20")
        XCTAssertEqual(parsed?.port, 7117)
        XCTAssertEqual(parsed?.room, "abcdefghijklmnopqrstuv")
    }
}

private extension Data {
    init(hex: String) {
        var data = Data()
        var chars = Array(hex)
        while chars.count >= 2 {
            let byte = String(chars.prefix(2))
            chars.removeFirst(2)
            data.append(UInt8(byte, radix: 16)!)
        }
        self = data
    }
}
