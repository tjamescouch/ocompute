import XCTest
@testable import OComputeNode
import OComputeProtocol

final class MetalCPUTests: XCTestCase {
    func testMetalMatchesCPUReference() throws {
        let metal = try MetalMatmul()
        let report = try SelfTest.run(metal: metal, n: 32)
        XCTAssertTrue(report.passed, "max error \(report.maxError)")
        XCTAssertLessThanOrEqual(report.maxError, 1e-4)
        XCTAssertEqual(report.hash.count, 64)
    }

    func testCPUContractIsDeterministic() {
        let a: [Float] = [1, 2, 3, 4]
        let b: [Float] = [5, 6, 7, 8]
        let c = MatmulCPU.contractF32(a: a, b: b, m: 2, k: 2, n: 2)
        XCTAssertEqual(c, [19, 22, 43, 50])
    }
}
