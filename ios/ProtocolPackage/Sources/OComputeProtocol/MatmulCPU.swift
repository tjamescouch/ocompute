import Foundation

/// CPU reference for the f32 plus-times contraction ocompute ships.
/// Accumulation order matches the lowered JS/WGSL kernel: k from 0..<K,
/// each product and sum rounded to float32.
public enum MatmulCPU {
    public static func contractF32(a: [Float], b: [Float], m: Int, k: Int, n: Int) -> [Float] {
        precondition(a.count == m * k && b.count == k * n)
        var c = [Float](repeating: 0, count: m * n)
        for i in 0..<m {
            for j in 0..<n {
                var acc = a[i * k] * b[j]
                if k > 1 {
                    for r in 1..<k {
                        acc = acc + a[i * k + r] * b[r * n + j]
                    }
                } else if k == 0 {
                    acc = 0
                }
                c[i * n + j] = acc
            }
        }
        return c
    }

    public static func maxAbsError(_ got: [Float], _ want: [Float]) -> Float {
        precondition(got.count == want.count)
        var worst: Float = 0
        for i in 0..<got.count {
            worst = max(worst, abs(got[i] - want[i]))
        }
        return worst
    }

    /// Detect a lone f32 `a @ b` stage from the shapes the ring already sent.
    public static func matmulShape(inputs: [Wire.ArrayBuffer], outputShape: [Int]) -> (m: Int, k: Int, n: Int)? {
        guard inputs.count == 2,
              inputs[0].dtype == "float32", inputs[1].dtype == "float32",
              inputs[0].shape.count == 2, inputs[1].shape.count == 2,
              outputShape.count == 2
        else { return nil }
        let m = inputs[0].shape[0], k = inputs[0].shape[1]
        guard inputs[1].shape[0] == k else { return nil }
        let n = inputs[1].shape[1]
        guard outputShape == [m, n] else { return nil }
        return (m, k, n)
    }
}
