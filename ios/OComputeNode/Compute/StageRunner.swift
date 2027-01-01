import Foundation
import JavaScriptCore
import OComputeProtocol

struct StageResult {
    var outputs: [Wire.ArrayBuffer]
    var kind: String
    var note: String
    var kernelS: Double
}

/// Runs one browser-ring stage. f32 matmul goes to Metal; every other shipped
/// JS kernel runs in JavaScriptCore, the same source `web/worker.js` evaluates.
final class StageRunner {
    private let metal: MetalMatmul?
    private let quotaBytes = 1 << 30
    private let quotaInvocations = 1e10

    init(metal: MetalMatmul?) {
        self.metal = metal
    }

    func run(stage: [String: Any], arrays: [Wire.ArrayBuffer]) throws -> StageResult {
        let t0 = CFAbsoluteTimeGetCurrent()
        if let metalHit = try runMetalMatmul(stage: stage, arrays: arrays) {
            return metalHit
        }
        let js = try runJS(stage: stage, arrays: arrays)
        return StageResult(outputs: js.outputs, kind: "js", note: js.note, kernelS: CFAbsoluteTimeGetCurrent() - t0)
    }

    private func runMetalMatmul(stage: [String: Any], arrays: [Wire.ArrayBuffer]) throws -> StageResult? {
        guard let metal else { return nil }
        guard let gives = stage["gives"] as? [[String: Any]], gives.count == 1,
              let shape = intArray(gives[0]["shape"]),
              let dtype = gives[0]["dtype"] as? String, dtype == "float32" || dtype == "f32"
        else { return nil }
        guard let dims = MatmulCPU.matmulShape(inputs: arrays, outputShape: shape) else { return nil }
        let program = (stage["js"] as? [String: Any]) ?? (stage["wgsl"] as? [String: Any])
        guard let steps = program?["steps"] as? [[String: Any]], steps.count == 1,
              steps[0]["body"] == nil
        else { return nil }
        let a = try Wire.floats32(arrays[0])
        let b = try Wire.floats32(arrays[1])
        let gpu = try metal.contractF32(a: a, b: b, m: dims.m, k: dims.k, n: dims.n)
        let out = Wire.float32Array(gpu.values, shape: shape)
        return StageResult(outputs: [out], kind: "metal", note: "", kernelS: gpu.kernelS)
    }

    private func runJS(stage: [String: Any], arrays: [Wire.ArrayBuffer]) throws -> (outputs: [Wire.ArrayBuffer], note: String) {
        guard let program = stage["js"] as? [String: Any] else {
            throw StageError.message("this stage has no JavaScript kernel")
        }
        guard let buffers = program["buffers"] as? [[String: Any]],
              let steps = program["steps"] as? [Any],
              let outputs = program["outputs"] as? [[String: Any]]
        else { throw StageError.message("the stage program is missing buffers, steps or outputs") }

        let bytes = buffers.reduce(0) { sum, buf in
            sum + (intValue(buf["size"]) ?? 0) * width(buf["type"] as? String ?? "f32")
        }
        if bytes > quotaBytes {
            throw StageError.message("quota: this stage needs \(bytes) bytes, over this peer's \(quotaBytes)")
        }
        if invocations(steps) > quotaInvocations {
            throw StageError.message("quota: this stage runs too many kernel invocations")
        }

        guard let context = JSContext() else { throw StageError.message("JavaScriptCore is unavailable") }
        var env: [JSValue] = []
        for buf in buffers {
            env.append(try initial(buf, arrays: arrays, context: context))
        }
        try walk(steps, env: &env, header: program["header"] as? String ?? "", context: context)

        var outs: [Wire.ArrayBuffer] = []
        for spec in outputs {
            guard let index = intValue(spec["buffer"]), index < env.count,
                  let size = intValue(spec["size"]),
                  let wire = spec["wire"] as? String
            else { throw StageError.message("an output is missing its buffer") }
            outs.append(try finish(env[index], size: size, wire: wire, type: buffers[index]["type"] as? String ?? "f32"))
        }
        return (outs, "javascriptcore")
    }

    private func walk(_ steps: [Any], env: inout [JSValue], header: String, context: JSContext) throws {
        for item in steps {
            guard let step = item as? [String: Any] else { continue }
            if let body = step["body"] as? [Any] {
                let turns = intValue(step["turns"]) ?? 0
                let counter = intValue(step["counter"]) ?? 0
                let swaps = step["swaps"] as? [[Any]] ?? []
                for t in 0..<turns {
                    env[counter] = typedArray([Int32(t)], type: "i32", context: context)
                    try walk(body, env: &env, header: header, context: context)
                    for pair in swaps {
                        guard pair.count == 2, let a = intValue(pair[0]), let b = intValue(pair[1]) else { continue }
                        env.swapAt(a, b)
                    }
                }
                continue
            }
            guard let source = step["source"] as? String,
                  let reads = step["reads"] as? [Any],
                  let write = intValue(step["write"]),
                  let size = intValue(step["size"])
            else { throw StageError.message("a kernel step is incomplete") }
            let fnSrc = "(function(B, lo, hi) {\n\(header)\n\(source)\n})"
            guard let fn = context.evaluateScript(fnSrc), !fn.isUndefined else {
                throw StageError.message(context.exception?.toString() ?? "the kernel did not compile")
            }
            let args: [Any] = reads.compactMap { intValue($0) }.map { env[$0] } + [env[write]]
            let B = JSValue(object: args, in: context)!
            fn.call(withArguments: [B, 0, size])
            if let ex = context.exception {
                context.exception = nil
                throw StageError.message(ex.toString() ?? "the kernel failed")
            }
        }
    }

    private func initial(_ buf: [String: Any], arrays: [Wire.ArrayBuffer], context: JSContext) throws -> JSValue {
        let type = buf["type"] as? String ?? "f32"
        let size = intValue(buf["size"]) ?? 0
        let input = intValue(buf["input"]) ?? -1
        if input >= 0 {
            guard input < arrays.count else { throw StageError.message("an input index is out of range") }
            return try jsArray(from: arrays[input], type: type, context: context)
        }
        if let initVals = buf["init"] as? [Any] {
            return typedArray(initVals.map { floatValue($0) }, type: type, context: context)
        }
        return typedArray(Array(repeating: 0, count: size), type: type, context: context)
    }

    private func jsArray(from array: Wire.ArrayBuffer, type: String, context: JSContext) throws -> JSValue {
        switch array.dtype {
        case "float32":
            return typedArray(try Wire.floats32(array).map { Double($0) }, type: type, context: context)
        case "float64":
            let values = array.data.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
            return typedArray(values, type: type, context: context)
        case "int32":
            let values = array.data.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }.map { Double($0) }
            return typedArray(values, type: type, context: context)
        case "uint32", "uint8":
            if array.dtype == "uint8" {
                return typedArray(array.data.map { Double($0) }, type: type, context: context)
            }
            let values = array.data.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }.map { Double($0) }
            return typedArray(values, type: type, context: context)
        default:
            throw StageError.message("unsupported wire dtype \(array.dtype)")
        }
    }

    private func finish(_ value: JSValue, size: Int, wire: String, type: String) throws -> Wire.ArrayBuffer {
        var numbers: [Double] = []
        numbers.reserveCapacity(size)
        for i in 0..<size {
            numbers.append(value.objectAtIndexedSubscript(i)?.toDouble() ?? 0)
        }
        switch wire {
        case "float32":
            return Wire.float32Array(numbers.map { Float($0) }, shape: [size])
        case "uint8":
            return Wire.ArrayBuffer(dtype: "uint8", shape: [size], data: Data(numbers.map { UInt8(clamping: Int($0)) }))
        case "int32":
            var vals = numbers.map { Int32($0) }
            return Wire.ArrayBuffer(dtype: "int32", shape: [size], data: vals.withUnsafeMutableBytes { Data($0) })
        case "uint32":
            var vals = numbers.map { UInt32($0) }
            return Wire.ArrayBuffer(dtype: "uint32", shape: [size], data: vals.withUnsafeMutableBytes { Data($0) })
        case "float64":
            var vals = numbers
            return Wire.ArrayBuffer(dtype: "float64", shape: [size], data: vals.withUnsafeMutableBytes { Data($0) })
        default:
            _ = type
            throw StageError.message("unsupported output wire \(wire)")
        }
    }

    private func typedArray(_ values: [Double], type: String, context: JSContext) -> JSValue {
        let ctor: String
        switch type {
        case "f64": ctor = "Float64Array"
        case "i32": ctor = "Int32Array"
        case "u32": ctor = "Uint32Array"
        default: ctor = "Float32Array"
        }
        let array = JSValue(newArrayIn: context)!
        for (i, v) in values.enumerated() {
            array.setObject(v, atIndexedSubscript: i)
        }
        let maker = context.evaluateScript("(a => new \(ctor)(a))")!
        return maker.call(withArguments: [array])
    }

    private func typedArray(_ values: [Int32], type: String, context: JSContext) -> JSValue {
        typedArray(values.map { Double($0) }, type: type, context: context)
    }

    private func typedArray(_ values: [Float], type: String, context: JSContext) -> JSValue {
        typedArray(values.map { Double($0) }, type: type, context: context)
    }

    private func invocations(_ steps: [Any]) -> Double {
        var n = 0.0
        for item in steps {
            guard let step = item as? [String: Any] else { continue }
            if let body = step["body"] as? [Any] {
                n += Double(intValue(step["turns"]) ?? 0) * invocations(body)
            } else {
                n += Double(intValue(step["size"]) ?? 0)
            }
        }
        return n
    }

    private func width(_ type: String) -> Int { type == "f64" ? 8 : 4 }
}

enum StageError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        if case .message(let s) = self { return s }
        return nil
    }
}

private func intValue(_ value: Any?) -> Int? {
    if let i = value as? Int { return i }
    if let n = value as? NSNumber { return n.intValue }
    return nil
}

private func intArray(_ value: Any?) -> [Int]? {
    guard let raw = value as? [Any] else { return nil }
    return raw.compactMap(intValue)
}

private func floatValue(_ value: Any) -> Double {
    if let d = value as? Double { return d }
    if let n = value as? NSNumber { return n.doubleValue }
    if let i = value as? Int { return Double(i) }
    return 0
}
