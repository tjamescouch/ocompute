// Hand-written C++ baselines. Linux: OpenMP. macOS: Grand Central Dispatch.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
template <class F> void par(long n, F f) {  // OCB_THREADS workers take chunks in turn
  static const long T = [] { const char *e = std::getenv("OCB_THREADS"); return e && std::atol(e) > 0 ? std::atol(e) : (long)std::thread::hardware_concurrency(); }();
  struct Job { F &f; long n; std::atomic<long> next; } job{f, n, {0}};
  dispatch_apply_f(std::min(T, n), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, [](void *c, size_t) {
    Job &j = *(Job *)c;
    for (long i; (i = j.next.fetch_add(1)) < j.n;) j.f(i);
  });
}
#else
static void vvlogf(float *y, const float *x, const int *n) { for (int i = 0; i < *n; i++) y[i] = std::log(x[i]); }
static void vvexpf(float *y, const float *x, const int *n) { for (int i = 0; i < *n; i++) y[i] = std::exp(x[i]); }
template <class F> void par(long n, F f) {
#pragma omp parallel for schedule(dynamic, 1)
  for (long i = 0; i < n; i++) f(i);
}
#endif
typedef const float *__restrict cf;
typedef float *__restrict mf;
extern "C" {
#ifdef __APPLE__
void matmul(cf a, cf b, mf c, long n) { cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1, a, n, b, n, 0, c, n); }
#else
void matmul(cf a, cf b, mf c, long n) {
  const long B = 16, K = 128;
  par((n + B - 1) / B, [=](long t) {
    long i0 = t * B, i1 = std::min(n, i0 + B);
    std::memset(c + i0 * n, 0, (i1 - i0) * n * 4);
    for (long k0 = 0; k0 < n; k0 += K)
      for (long i = i0; i < i1; i++) {
        mf r = c + i * n;
        for (long k = k0; k < std::min(n, k0 + K); k += 4) {
          cf p = b + k * n, q = p + n, s = q + n, u = s + n;
          float w = a[i * n + k], x = a[i * n + k + 1], y = a[i * n + k + 2], z = a[i * n + k + 3];
          for (long j = 0; j < n; j++) r[j] += w * p[j] + x * q[j] + y * s[j] + z * u[j];
        }
      }
  });
}
#endif
void minplus(cf a, cf b, mf c, long n) {
  par(n, [=](long i) {
    mf r = c + i * n;
    for (long j = 0; j < n; j++) r[j] = 3.4e38f;
    for (long k = 0; k < n; k++) {
      float x = a[i * n + k];
      cf p = b + k * n;
      for (long j = 0; j < n; j++) { float v = x + p[j]; r[j] = v < r[j] ? v : r[j]; }
    }
  });
}
void gfmul(const uint32_t *__restrict a, const uint32_t *__restrict b, uint32_t *__restrict c, long n) {
  const uint64_t P = 2147483647;
  par(n, [=](long i) {
    std::vector<uint64_t> acc(n, 0);
    uint64_t *__restrict s = acc.data();
    for (long k = 0; k < n; k++) {
      uint64_t x = a[i * n + k];
      const uint32_t *__restrict p = b + k * n;
      for (long j = 0; j < n; j++) { uint64_t t = x * p[j]; s[j] += (t & P) + (t >> 31); }
    }
    for (long j = 0; j < n; j++) c[i * n + j] = (uint32_t)(s[j] % P);
  });
}
float sumsq(cf a, long n) {
  const long B = 1 << 16, T = (n + B - 1) / B;
  std::vector<double> part(T);
  double *q = part.data();
  par(T, [=](long t) {
    float s = 0;
    for (long i = t * B; i < std::min(n, t * B + B); i++) s += a[i] * a[i];
    q[t] = s;
  });
  double r = 0;
  for (double x : part) r += x;
  return (float)r;
}
// Bit-packed: 64 cells per word.
void life(const uint8_t *in, uint8_t *out, long n, long steps) {
  long W = n / 64;
  std::vector<uint64_t> A(n * W), B(n * W);
  uint64_t *a = A.data(), *b = B.data();
  par(n, [=](long i) {
    for (long w = 0; w < W; w++) {
      uint64_t v = 0;
      for (int k = 0; k < 64; k++) v |= (uint64_t)in[i * n + w * 64 + k] << k;
      a[i * W + w] = v;
    }
  });
  const long G = 64;
  for (long t = 0; t < steps; t++) {
    par((n + G - 1) / G, [=](long g) {
      for (long i = g * G; i < std::min(n, g * G + G); i++) {
        const uint64_t *u = a + (i ? i - 1 : n - 1) * W, *m = a + i * W, *d = a + (i + 1 < n ? i + 1 : 0) * W;
        uint64_t *o = b + i * W;
        for (long w = 0; w < W; w++) {
          long l = w ? w - 1 : W - 1, r = w + 1 < W ? w + 1 : 0;
          auto L = [&](const uint64_t *x) { return x[w] << 1 | x[l] >> 63; };
          auto R = [&](const uint64_t *x) { return x[w] >> 1 | x[r] << 63; };
          uint64_t x0 = L(u), x1 = u[w], x2 = R(u), x3 = L(m), x4 = R(m), x5 = L(d), x6 = d[w], x7 = R(d);
          uint64_t s0 = x0 ^ x1 ^ x2, c0 = (x0 & x1) | (x2 & (x0 ^ x1));
          uint64_t s1 = x3 ^ x4 ^ x5, c1 = (x3 & x4) | (x5 & (x3 ^ x4));
          uint64_t s2 = x6 ^ x7, c2 = x6 & x7;
          uint64_t one = s0 ^ s1 ^ s2, c3 = (s0 & s1) | (s2 & (s0 ^ s1));
          uint64_t p = c0 ^ c1, q = c0 & c1, e = c2 ^ c3, f = c2 & c3;
          uint64_t two = p ^ e, four = q | f | (p & e);
          o[w] = two & ~four & (one | m[w]);
        }
      }
    });
    std::swap(a, b);
  }
  par(n, [=](long i) { for (long j = 0; j < n; j++) out[i * n + j] = a[i * W + j / 64] >> (j & 63) & 1; });
}
void rule110(const uint8_t *in, uint8_t *out, long rows, long steps) {  // rows of 64 cells
  for (long i = 0; i < rows; i++) {
    uint64_t v = 0;
    for (int k = 0; k < 64; k++) v |= (uint64_t)in[i * 64 + k] << k;
    for (long t = 0; t < steps; t++) {
      uint64_t l = v << 1 | v >> 63, r = v >> 1 | v << 63;
      v = (v | r) & ~(l & v & r);
    }
    for (int k = 0; k < 64; k++) out[i * 64 + k] = v >> k & 1;
  }
}
void grayscott(cf u0, cf v0, mf out, long b, long n, long steps) {
  par(b, [=](long f) {
    std::vector<float> U(u0 + f * n * n, u0 + (f + 1) * n * n), V(v0 + f * n * n, v0 + (f + 1) * n * n), X(n * n), Y(n * n);
    for (long t = 0; t < steps; t++) {
      for (long i = 0; i < n; i++) {
        long up = (i ? i - 1 : n - 1) * n, dn = (i + 1 < n ? i + 1 : 0) * n;
        cf u = &U[i * n], v = &V[i * n], uu = &U[up], ud = &U[dn], vu = &V[up], vd = &V[dn];
        mf x = &X[i * n], y = &Y[i * n];
        auto cell = [=](long j, long l, long r) {
          float lu = uu[j] + ud[j] + u[l] + u[r] - 4 * u[j], lv = vu[j] + vd[j] + v[l] + v[r] - 4 * v[j], w = u[j] * v[j] * v[j];
          x[j] = u[j] + (0.16f * lu - w + 0.035f * (1 - u[j]));
          y[j] = v[j] + (0.08f * lv + w - 0.095f * v[j]);
        };
        cell(0, n - 1, 1);
        for (long j = 1; j < n - 1; j++) cell(j, j - 1, j + 1);
        cell(n - 1, n - 2, 0);
      }
      U.swap(X); V.swap(Y);
    }
    std::memcpy(out + f * n * n, U.data(), n * n * 4);
  });
}
void mandel(cf cr, cf ci, int32_t *__restrict out, long n, long iters) {
  par(n, [=](long i) {
    const long L = 16;
    for (long j = i * n; j < i * n + n; j += L) {
      float x[L] = {}, y[L] = {};
      int32_t c[L] = {};
      for (long t = 0; t < iters; t++) {
        int32_t any = 0;
        for (long k = 0; k < L; k++) {
          float xx = x[k] * x[k], yy = y[k] * y[k];
          int32_t live = xx + yy <= 4.0f;
          float ny = 2 * x[k] * y[k] + ci[j + k], nx = xx - yy + cr[j + k];
          x[k] = live ? nx : x[k]; y[k] = live ? ny : y[k];
          c[k] += live; any |= live;
        }
        if (!any) break;
      }
      std::memcpy(out + j, c, sizeof c);
    }
  });
}
void nbody(cf p, cf m, mf out, long n) {  // p is 3 x n
  cf X = p, Y = p + n, Z = p + 2 * n;
  par(n, [=](long i) {
    float ax = 0, ay = 0, az = 0, x = X[i], y = Y[i], z = Z[i];
    for (long j = 0; j < n; j++) {
      float dx = X[j] - x, dy = Y[j] - y, dz = Z[j] - z, r2 = dx * dx + dy * dy + dz * dz + 1e-3f;
      float w = m[j] / (r2 * std::sqrt(r2));
      ax += w * dx; ay += w * dy; az += w * dz;
    }
    out[i] = ax; out[n + i] = ay; out[2 * n + i] = az;
  });
}
static inline float cdf_tail(float x, float e) {  // e = exp(-x*x/2)
  float k = 1 / (1 + 0.2316419f * std::fabs(x));
  float w = 0.39894228f * e * k * (0.31938153f + k * (-0.356563782f + k * (1.781477937f + k * (-1.821255978f + k * 1.330274429f))));
  return x < 0 ? w : 1 - w;
}
void blackscholes(cf S, cf K, cf T, mf out, long n) {
  const long B = 1 << 14, C = 1024;
  par((n + B - 1) / B, [=](long t) {
    float l[C], d1[C], d2[C], e1[C], e2[C], e3[C];
    for (long i0 = t * B, end = std::min(n, i0 + B); i0 < end; i0 += C) {
      const int m = (int)std::min(C, end - i0);
      cf s = S + i0, k = K + i0, y = T + i0;
      for (int i = 0; i < m; i++) l[i] = s[i] / k[i];
      vvlogf(l, l, &m);
      for (int i = 0; i < m; i++) {
        float q = std::sqrt(y[i]);
        d1[i] = (l[i] + 0.065f * y[i]) / (0.3f * q); d2[i] = d1[i] - 0.3f * q;
        e1[i] = -0.5f * d1[i] * d1[i]; e2[i] = -0.5f * d2[i] * d2[i]; e3[i] = -0.02f * y[i];
      }
      vvexpf(e1, e1, &m); vvexpf(e2, e2, &m); vvexpf(e3, e3, &m);
      for (int i = 0; i < m; i++) out[i0 + i] = s[i] * cdf_tail(d1[i], e1[i]) - k[i] * e3[i] * cdf_tail(d2[i], e2[i]);
    }
  });
}
}
