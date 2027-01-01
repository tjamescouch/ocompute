import Foundation
import Metal
import UIKit

struct DeviceCapability {
    var model: String
    var gpuName: String
    var gpuFamily: String
    var memoryBytes: UInt64
    var metalMemoryBytes: UInt64

    static func current(metal: MetalMatmul?) -> DeviceCapability {
        DeviceCapability(
            model: UIDevice.current.model + " · " + UIDevice.current.systemName + " " + UIDevice.current.systemVersion,
            gpuName: metal?.deviceName ?? "no Metal device",
            gpuFamily: metal?.gpuFamily ?? "unavailable",
            memoryBytes: ProcessInfo.processInfo.physicalMemory,
            metalMemoryBytes: metal?.recommendedMemoryBytes ?? 0
        )
    }

    var memoryLabel: String {
        ByteCountFormatter.string(fromByteCount: Int64(memoryBytes), countStyle: .memory)
    }

    var metalMemoryLabel: String {
        ByteCountFormatter.string(fromByteCount: Int64(metalMemoryBytes), countStyle: .memory)
    }
}
