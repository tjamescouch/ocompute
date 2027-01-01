import Foundation
import Metal
import OComputeProtocol

enum MetalMatmulError: LocalizedError {
    case noDevice
    case compile(String)
    case failed(String)

    var errorDescription: String? {
        switch self {
        case .noDevice: return "This device has no Metal GPU."
        case .compile(let s): return "Metal kernel failed to compile: \(s)"
        case .failed(let s): return s
        }
    }
}

final class MetalMatmul {
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw MetalMatmulError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw MetalMatmulError.failed("no command queue") }
        let library: MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: .main)
        } catch {
            throw MetalMatmulError.compile(error.localizedDescription)
        }
        guard let fn = library.makeFunction(name: "contract_f32") else {
            throw MetalMatmulError.compile("contract_f32 is missing")
        }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: fn)
    }

    var deviceName: String { device.name }

    var gpuFamily: String {
        if device.supportsFamily(.apple9) { return "Apple GPU family 9" }
        if device.supportsFamily(.apple8) { return "Apple GPU family 8" }
        if device.supportsFamily(.apple7) { return "Apple GPU family 7" }
        if device.supportsFamily(.apple6) { return "Apple GPU family 6" }
        return "Apple GPU"
    }

    var recommendedMemoryBytes: UInt64 {
        UInt64(device.recommendedMaxWorkingSetSize)
    }

    func contractF32(a: [Float], b: [Float], m: Int, k: Int, n: Int) throws -> (values: [Float], kernelS: Double) {
        let aBuf = try buffer(a)
        let bBuf = try buffer(b)
        guard let cBuf = device.makeBuffer(length: m * n * MemoryLayout<Float>.stride, options: .storageModeShared) else {
            throw MetalMatmulError.failed("could not allocate the output buffer")
        }
        var dims = SIMD3<UInt32>(UInt32(m), UInt32(k), UInt32(n))
        guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            throw MetalMatmulError.failed("could not encode the kernel")
        }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(aBuf, offset: 0, index: 0)
        enc.setBuffer(bBuf, offset: 0, index: 1)
        enc.setBuffer(cBuf, offset: 0, index: 2)
        enc.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.stride, index: 3)
        let threads = m * n
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 64)
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        enc.endEncoding()
        let t0 = CFAbsoluteTimeGetCurrent()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let error = cmd.error {
            throw MetalMatmulError.failed(error.localizedDescription)
        }
        let kernelS = CFAbsoluteTimeGetCurrent() - t0
        let ptr = cBuf.contents().bindMemory(to: Float.self, capacity: m * n)
        return (Array(UnsafeBufferPointer(start: ptr, count: m * n)), kernelS)
    }

    private func buffer(_ values: [Float]) throws -> MTLBuffer {
        let bytes = values.count * MemoryLayout<Float>.stride
        guard let buf = values.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: max(bytes, 4), options: .storageModeShared)
        }) else {
            throw MetalMatmulError.failed("could not allocate an input buffer")
        }
        return buf
    }
}

enum SelfTest {
    struct Report {
        var maxError: Float
        var kernelS: Double
        var hash: String
        var passed: Bool
    }

    static func run(metal: MetalMatmul, n: Int = 64) throws -> Report {
        var a = [Float](repeating: 0, count: n * n)
        var b = [Float](repeating: 0, count: n * n)
        for i in 0..<(n * n) {
            a[i] = Float((i * 17) % 200 - 100) / 50
            b[i] = Float((i * 13) % 200 - 100) / 40
        }
        let cpu = MatmulCPU.contractF32(a: a, b: b, m: n, k: n, n: n)
        let gpu = try metal.contractF32(a: a, b: b, m: n, k: n, n: n)
        let err = MatmulCPU.maxAbsError(gpu.values, cpu)
        let hash = Digest.jobsSHA256(Wire.float32Array(gpu.values, shape: [n, n]).data)
        return Report(maxError: err, kernelS: gpu.kernelS, hash: hash, passed: err <= 1e-4)
    }
}
