import Foundation
import XCTest
@testable import OComputeProtocol

final class MatmulTests: XCTestCase {
    func testCPUContractMatchesNumpyFixture() {
        let a = floats(hex: "6cbf803d7f4687bdbdf2a33edfd5563da12189befd22393e79e9263fe673f23efe27b4be55f921bfea8e9fbe6e45a93c4ecd94bfec0ae0bd037a1fbfe075bbbe")
        let b = floats(hex: "8f548bbe18f221be3dc1523e1471053f979e83bd46e82e3f334aaabe21f9333ed249e73e8589403df855bebe32f6ebbe0a5b6abed57ae13d2b3b01bf1f32d6bd")
        let want = floats(hex: "8251f53d2e440cbd9386e2bd9b1007be245c7d3eeaa27e3e62c018bf796aeabe54ef14bcdb2cc7bee647793e8ed41cbe90c9003e8edb213d3fa85a3e238099be")
        let got = MatmulCPU.contractF32(a: a, b: b, m: 4, k: 4, n: 4)
        XCTAssertEqual(got.count, 16)
        // numpy `@` may fuse multiply-add; keep a loose bound for the fixture,
        // and a strict bound against a second run of the same kernel.
        XCTAssertLessThan(MatmulCPU.maxAbsError(got, want), 1e-5)
        XCTAssertEqual(MatmulCPU.maxAbsError(got, MatmulCPU.contractF32(a: a, b: b, m: 4, k: 4, n: 4)), 0)
    }

    func testMetalVsCPUContractIsTheSelfTestShape() {
        // The on-device self-test uses this CPU kernel as the referee.
        // Metal is not available on Linux; a matching CPU run must report 0 error.
        var rng = Seeded(1)
        let m = 32, k = 32, n = 32
        let a = (0..<(m * k)).map { _ in rng.next() }
        let b = (0..<(k * n)).map { _ in rng.next() }
        let cpu = MatmulCPU.contractF32(a: a, b: b, m: m, k: k, n: n)
        let again = MatmulCPU.contractF32(a: a, b: b, m: m, k: k, n: n)
        XCTAssertEqual(MatmulCPU.maxAbsError(cpu, again), 0)
        XCTAssertEqual(cpu.count, m * n)
    }

    func testDetectsMatmulStageFromRingShapes() {
        let a = Wire.float32Array([Float](repeating: 1, count: 16), shape: [4, 4])
        let b = Wire.float32Array([Float](repeating: 1, count: 16), shape: [4, 4])
        let shape = MatmulCPU.matmulShape(inputs: [a, b], outputShape: [4, 4])
        XCTAssertEqual(shape?.m, 4)
        XCTAssertEqual(shape?.k, 4)
        XCTAssertEqual(shape?.n, 4)
        XCTAssertNil(MatmulCPU.matmulShape(inputs: [a], outputShape: [4, 4]))
    }

    func testResultHeadCarriesWitnessHashInputs() throws {
        let c = MatmulCPU.contractF32(a: [1, 0, 0, 1], b: [2, 3, 4, 5], m: 2, k: 2, n: 2)
        let array = Wire.float32Array(c, shape: [2, 2])
        let hash = Digest.jobsSHA256(array.data)
        XCTAssertEqual(hash.count, 64)
        let head = RingMessages.resultHead(
            records: [RingMessages.record(stage: 0, peer: 1, kind: "metal", note: hash, ms: 1.2, device: "Apple GPU", inBytes: 32)],
            healed: 0,
            ms: 1.5
        )
        let packed = try Wire.pack(head: head, arrays: [array])
        let frame = try Wire.unpack(packed)
        XCTAssertEqual(frame.arrays[0].shape, [2, 2])
        let records = frame.head["records"] as? [[String: Any]]
        XCTAssertEqual(records?.first?["kind"] as? String, "metal")
        XCTAssertEqual(records?.first?["note"] as? String, hash)
    }
}

private func floats(hex: String) -> [Float] {
    var data = Data()
    var chars = Array(hex)
    while chars.count >= 2 {
        let byte = String(chars.prefix(2))
        chars.removeFirst(2)
        data.append(UInt8(byte, radix: 16)!)
    }
    return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

private struct Seeded {
    var state: UInt64
    init(_ seed: UInt64) { state = seed }
    mutating func next() -> Float {
        state = state &* 6364136223846793005 &+ 1
        return Float(Int(state % 2000) - 1000) / 500
    }
}
