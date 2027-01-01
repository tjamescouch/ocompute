#include <metal_stdlib>
using namespace metal;

// Same k-order f32 contraction as ocompute's lowered JS/WGSL kernel.
kernel void contract_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant uint3 &dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint M = dims.x;
    const uint K = dims.y;
    const uint N = dims.z;
    if (gid >= M * N) {
        return;
    }
    const uint i = gid / N;
    const uint j = gid % N;
    float acc = 0.0f;
    if (K > 0) {
        acc = A[i * K] * B[j];
        for (uint r = 1; r < K; r++) {
            acc = acc + A[i * K + r] * B[r * N + j];
        }
    }
    C[gid] = acc;
}
