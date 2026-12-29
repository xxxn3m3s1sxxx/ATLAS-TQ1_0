// atlas_vnni.cpp - AVX-512 VNNI kernels for int4/ternary matmul
// Compiles on clang >= 19 on Linux only; Windows and older compilers get stubs
// (atlas_vnni_available() == 0 -> AVX2 fallback).

#include <stdint.h>
#include <string.h>
#include <omp.h>
#include <immintrin.h>

extern "C" {

// VNNI kernels use only AVX512F / AVX512BW / AVX512_VNNI instructions, matching
// the runtime dispatch check in atlas_api.cpp (check_avx512_vnni). Do NOT use
// AVX10.2-only intrinsics (e.g. _mm512_dpbssd_epi32): CPUs with AVX512_VNNI
// (Ice Lake, Zen 4, ...) do not implement them and would fault at runtime.
#if defined(__clang__) && __clang_major__ >= 19 && !defined(_WIN32)
int atlas_vnni_available(void) { return 1; }

// Ternary block dot product via VNNI.
// Both operands are signed int8. Uses _mm512_dpbusd_epi32 (uint8 x int8 -> int32).
// Signed activations are biased by XOR 0x80 (+128 in uint8); the bias sum is
// accumulated separately and subtracted from the horizontal sum.
__attribute__((target("avx2,avx512f,avx512bw,avx512vnni")))
int atlas_matmul_block_vnni(const int8_t* act, const int8_t* row, int blk_end, int blk_start) {
    __m512i acc_v = _mm512_setzero_si512();
    __m512i acc_w = _mm512_setzero_si512();
    const __m512i flip = _mm512_set1_epi8((char)0x80);
    const __m512i ones = _mm512_set1_epi8(1);
    int j = blk_start;
    for (; j + 64 <= blk_end; j += 64) {
        __m512i av = _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(act + j)), flip);
        __m512i wv = _mm512_loadu_si512((const __m512i*)(row + j));
        acc_v = _mm512_dpbusd_epi32(acc_v, av, wv);
        acc_w = _mm512_dpbusd_epi32(acc_w, ones, wv);
    }
    __m256i lo = _mm512_castsi512_si256(acc_v);
    __m256i hi = _mm512_extracti64x4_epi64(acc_v, 1);
    __m256i sum = _mm256_add_epi32(lo, hi);
    __m256i wlo = _mm512_castsi512_si256(acc_w);
    __m256i whi = _mm512_extracti64x4_epi64(acc_w, 1);
    __m256i wsum = _mm256_add_epi32(wlo, whi);
    __m128i l = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    __m128i wl = _mm_add_epi32(_mm256_castsi256_si128(wsum), _mm256_extracti128_si256(wsum, 1));
    l = _mm_hadd_epi32(l, l);
    l = _mm_hadd_epi32(l, l);
    wl = _mm_hadd_epi32(wl, wl);
    wl = _mm_hadd_epi32(wl, wl);
    int32_t dot = _mm_cvtsi128_si32(l) - 128 * _mm_cvtsi128_si32(wl);
    for (; j < blk_end; j++) {
        dot += (int32_t)act[j] * (int32_t)row[j];
    }
    return dot;
}

// Per-row i4 kernel body without OpenMP pragmas so clang compiles its AVX-512
// intrinsics with the target attribute below. OpenMP-outlined parallel bodies do
// not reliably inherit per-function target attributes, so atlas_matmul_i4_vnni()
// calls this noinline helper from the #pragma omp loop (pointer/int args only).
__attribute__((target("avx2,avx512f,avx512bw,avx512vnni"), noinline))
static void vnni_i4_row_body(int r, int t0, int t_end, int rows, int cols,
                             const uint8_t* __restrict__ packed_weights,
                             const uint8_t* __restrict__ act_u8,
                             const int32_t* __restrict__ row_sums,
                             float* __restrict__ output) {
    const __m256i c8 = _mm256_set1_epi8(8);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);

    const uint8_t* pw = packed_weights + (int64_t)r * cols / 2;
    int sum_w = row_sums[r];

    for (int t = t0; t < t_end; t++) {
        const uint8_t* a = act_u8 + (int64_t)t * cols;
        int c = 0;
        int dot = 0;
        __m512i acc = _mm512_setzero_si512();

        for (; c + 64 <= cols; c += 64) {
            int pc = c / 2;
            __m256i packed = _mm256_loadu_si256((const __m256i*)(pw + pc));
            __m256i low  = _mm256_and_si256(packed, mask_0f);
            __m256i high = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_0f);
            __m256i w_low_s  = _mm256_sub_epi8(_mm256_xor_si256(low,  c8), c8);
            __m256i w_high_s = _mm256_sub_epi8(_mm256_xor_si256(high, c8), c8);
            __m256i wt_lo = _mm256_unpacklo_epi8(w_low_s, w_high_s);
            __m256i wt_hi = _mm256_unpackhi_epi8(w_low_s, w_high_s);
            __m256i w_lo  = _mm256_permute2f128_si256(wt_lo, wt_hi, 0x20);
            __m256i w_hi  = _mm256_permute2f128_si256(wt_lo, wt_hi, 0x31);
            __m512i w512 = _mm512_inserti64x4(_mm512_castsi256_si512(w_lo), w_hi, 1);
            __m512i a512 = _mm512_loadu_si512((const __m512i*)(a + c));
            acc = _mm512_dpbusd_epi32(acc, a512, w512);
        }

        __m256i lo = _mm512_castsi512_si256(acc);
        __m256i hi = _mm512_extracti64x4_epi64(acc, 1);
        __m256i s256 = _mm256_add_epi32(lo, hi);
        __m128i l128 = _mm256_castsi256_si128(s256);
        __m128i h128 = _mm256_extracti128_si256(s256, 1);
        __m128i s128 = _mm_add_epi32(l128, h128);
        s128 = _mm_hadd_epi32(s128, s128);
        s128 = _mm_hadd_epi32(s128, s128);
        dot = _mm_cvtsi128_si32(s128);

        for (; c < cols; c++) {
            int packed_idx = ((int64_t)r * cols + c) / 2;
            int nibble = (c & 1)
                ? (packed_weights[packed_idx] >> 4)
                : (packed_weights[packed_idx] & 0x0F);
            int8_t w_val = (int8_t)((nibble ^ 8) - 8);
            dot += (int)a[c] * (int)w_val;
        }

        int result = dot - 128 * sum_w;
        output[(int64_t)t * rows + r] = (float)result;
    }
}

// i4 matmul via VNNI: nibble-unpack (256-bit) + VNNI (512-bit).
// Activations are uint8, weights are int4 packed 2/byte, sign-extended to int8.
__attribute__((target("avx2,avx512f,avx512bw,avx512vnni")))
void atlas_matmul_i4_vnni(int rows, int cols,
                          const uint8_t* __restrict__ packed_weights,
                          const uint8_t* __restrict__ act_u8,
                          const int32_t* __restrict__ row_sums,
                          float* __restrict__ output,
                          int n_tokens) {
    const int TILE_B = 8;
    for (int t0 = 0; t0 < n_tokens; t0 += TILE_B) {
        int t_end = t0 + TILE_B;
        if (t_end > n_tokens) t_end = n_tokens;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 64)
        #endif
        for (int r = 0; r < rows; r++) {
            vnni_i4_row_body(r, t0, t_end, rows, cols,
                             packed_weights, act_u8, row_sums, output);
        }
    }
}

#else
// Stub — no VNNI compile target available
int atlas_vnni_available(void) { return 0; }

int atlas_matmul_block_vnni(const int8_t* act, const int8_t* row, int blk_end, int blk_start) {
    (void)act; (void)row; (void)blk_end; (void)blk_start;
    return 0;
}

void atlas_matmul_i4_vnni(int rows, int cols,
                          const uint8_t* packed_weights,
                          const uint8_t* act_u8,
                          const int32_t* row_sums,
                          float* output,
                          int n_tokens) {
    (void)rows; (void)cols; (void)packed_weights;
    (void)act_u8; (void)row_sums; (void)output; (void)n_tokens;
}
#endif

} // extern "C"
