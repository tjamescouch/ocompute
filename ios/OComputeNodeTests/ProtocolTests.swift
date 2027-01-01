import XCTest
@testable import OComputeNode
import OComputeProtocol

final class ProtocolTests: XCTestCase {
    func testUnpackPythonFrame() throws {
        let hex = "7a0000007b226a6f62223a20372c202272696e67223a205b315d2c2022706c616365223a205b315d2c2022617272617973223a205b7b226474797065223a2022666c6f61743332222c20227368617065223a205b322c20325d7d2c207b226474797065223a2022696e743332222c20227368617065223a205b335d7d5d7d0000803f000000400000404000008040010000000200000003000000"
        let frame = try Wire.unpack(Data(hex: hex))
        XCTAssertEqual(try Wire.floats32(frame.arrays[0]), [1, 2, 3, 4])
        XCTAssertEqual(frame.arrays[1].dtype, "int32")
    }

    func testJobsHash() {
        var values: [Float] = [1, 2, 3, 4]
        let bytes = values.withUnsafeMutableBytes { Data($0) }
        XCTAssertEqual(Digest.jobsSHA256(bytes), "ad73b9acd6e4a74b2f5bb5386658ce3bb146cd040a1867646ab3b973fb6632b1")
    }
}

private extension Data {
    init(hex: String) {
        var data = Data()
        var chars = Array(hex)
        while chars.count >= 2 {
            data.append(UInt8(String(chars.prefix(2)), radix: 16)!)
            chars.removeFirst(2)
        }
        self = data
    }
}
