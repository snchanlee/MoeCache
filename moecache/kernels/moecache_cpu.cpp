// Single-token BF16 GEMV over existing row-major expert weights.
// Only this leaf uses AVX512 BF16. Activation and BF16 multiply remain in torch.
#include <ATen/Parallel.h>
#include <c10/util/BFloat16.h>
#include <immintrin.h>
#include <cstdint>

extern "C" int moecache_cpu_supported() {
#if defined(__x86_64__) && defined(__GNUC__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f");
#else
    return 0;
#endif
}

__attribute__((target("avx512f,avx512bf16")))
static void rows(const c10::BFloat16* x, const c10::BFloat16* weight,
                 c10::BFloat16* out, int64_t begin, int64_t end, int64_t cols) {
    for (int64_t row = begin; row < end; ++row) {
        const auto* w = weight + row * cols;
        __m512 a = _mm512_setzero_ps(), b = a, c = a, d = a;
        int64_t col = 0;
        for (; col + 128 <= cols; col += 128) {
            a = _mm512_dpbf16_ps(a, (__m512bh)_mm512_loadu_si512(x + col),
                                  (__m512bh)_mm512_loadu_si512(w + col));
            b = _mm512_dpbf16_ps(b, (__m512bh)_mm512_loadu_si512(x + col + 32),
                                  (__m512bh)_mm512_loadu_si512(w + col + 32));
            c = _mm512_dpbf16_ps(c, (__m512bh)_mm512_loadu_si512(x + col + 64),
                                  (__m512bh)_mm512_loadu_si512(w + col + 64));
            d = _mm512_dpbf16_ps(d, (__m512bh)_mm512_loadu_si512(x + col + 96),
                                  (__m512bh)_mm512_loadu_si512(w + col + 96));
        }
        a = _mm512_add_ps(_mm512_add_ps(a,b), _mm512_add_ps(c,d));
        for (; col + 32 <= cols; col += 32)
            a = _mm512_dpbf16_ps(a, (__m512bh)_mm512_loadu_si512(x + col),
                                  (__m512bh)_mm512_loadu_si512(w + col));
        float value = _mm512_reduce_add_ps(a);
        for (; col < cols; ++col)
            value += float(x[col]) * float(w[col]);
        out[row] = c10::BFloat16(value); // round-to-nearest-even, like torch BF16
    }
}

extern "C" int moecache_cpu_gemv(const void* x, const void* weight, void* out,
                              int64_t nrows, int64_t ncols) {
    if (!x || !weight || !out || nrows <= 0 || ncols <= 0) return -1;
    try {
        // Reuses torch's intraop workers, thread count and OpenMP placement.
        at::parallel_for(0, nrows, 16, [&](int64_t begin, int64_t end) {
            rows(static_cast<const c10::BFloat16*>(x),
                 static_cast<const c10::BFloat16*>(weight),
                 static_cast<c10::BFloat16*>(out), begin, end, ncols);
        });
        return 0;
    } catch (...) { return -2; }
}

// Flatten expert and row axes into one parallel region. Every matrix remains
// in its original allocation; the pointer array is tiny and stores no weights.
extern "C" int moecache_cpu_grouped_gemv(const void* x, const void* const* weights,
                                      void* out, int64_t nexperts, int64_t nrows,
                                      int64_t ncols, int64_t input_stride) {
    if (!x || !weights || !out || nexperts <= 0 || nrows <= 0 || ncols <= 0
        || (input_stride != 0 && input_stride != ncols)) return -1;
    for (int64_t e = 0; e < nexperts; ++e)
        if (!weights[e]) return -1;
    try {
        at::parallel_for(0, nexperts * nrows, 16, [&](int64_t begin, int64_t end) {
            while (begin < end) {
                const int64_t expert = begin / nrows;
                const int64_t first = begin % nrows;
                const int64_t last = std::min(nrows, first + end - begin);
                // Identical row kernel/reduction/rounding to standalone GEMV.
                rows(static_cast<const c10::BFloat16*>(x) + expert * input_stride,
                     static_cast<const c10::BFloat16*>(weights[expert]),
                     static_cast<c10::BFloat16*>(out) + expert * nrows,
                     first, last, ncols);
                begin += last - first;
            }
        });
        return 0;
    } catch (...) { return -2; }
}
