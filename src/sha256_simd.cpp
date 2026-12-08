#include "sha256_simd.hpp"
#include <immintrin.h>
#include <omp.h>

namespace pow_miner {

namespace {

inline constexpr std::uint32_t K256_SIMD[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline constexpr std::uint32_t rotr32_s(std::uint32_t x, unsigned int n) noexcept {
    return (x >> n) | (x << (32u - n));
}

// ============================================================================
// OpenMP SIMD 8-Lane Compression Helper (`#pragma omp simd`)
// ============================================================================
inline void omp_simd_compress_8way(
    std::uint32_t state[8][8],
    std::uint32_t w[16][8]) noexcept
{
    alignas(32) std::uint32_t a[8], b[8], c[8], d[8], e[8], f[8], g[8], h[8];

    for (int lane = 0; lane < 8; ++lane) {
        a[lane] = state[0][lane];
        b[lane] = state[1][lane];
        c[lane] = state[2][lane];
        d[lane] = state[3][lane];
        e[lane] = state[4][lane];
        f[lane] = state[5][lane];
        g[lane] = state[6][lane];
        h[lane] = state[7][lane];
    }

    for (int r = 0; r < 64; ++r) {
        if (r >= 16) {
            const int i0  = r & 15;
            const int i1  = (r + 1) & 15;
            const int i9  = (r + 9) & 15;
            const int i14 = (r + 14) & 15;
            #pragma omp simd
            for (int lane = 0; lane < 8; ++lane) {
                const std::uint32_t x0 = w[i1][lane];
                const std::uint32_t x1 = w[i14][lane];
                const std::uint32_t s0 = rotr32_s(x0, 7) ^ rotr32_s(x0, 18) ^ (x0 >> 3);
                const std::uint32_t s1 = rotr32_s(x1, 17) ^ rotr32_s(x1, 19) ^ (x1 >> 10);
                w[i0][lane] = w[i0][lane] + s0 + w[i9][lane] + s1;
            }
        }

        const std::uint32_t kr = K256_SIMD[r];
        const int wi = r & 15;

        #pragma omp simd
        for (int lane = 0; lane < 8; ++lane) {
            const std::uint32_t el = e[lane];
            const std::uint32_t al = a[lane];
            const std::uint32_t S1 = rotr32_s(el, 6) ^ rotr32_s(el, 11) ^ rotr32_s(el, 25);
            const std::uint32_t ch = (el & f[lane]) ^ (~el & g[lane]);
            const std::uint32_t t1 = h[lane] + S1 + ch + kr + w[wi][lane];
            const std::uint32_t S0 = rotr32_s(al, 2) ^ rotr32_s(al, 13) ^ rotr32_s(al, 22);
            const std::uint32_t mj = (al & (b[lane] | c[lane])) | (b[lane] & c[lane]);
            const std::uint32_t t2 = S0 + mj;

            h[lane] = g[lane];
            g[lane] = f[lane];
            f[lane] = el;
            e[lane] = d[lane] + t1;
            d[lane] = c[lane];
            c[lane] = b[lane];
            b[lane] = al;
            a[lane] = t1 + t2;
        }
    }

    #pragma omp simd
    for (int lane = 0; lane < 8; ++lane) {
        state[0][lane] += a[lane];
        state[1][lane] += b[lane];
        state[2][lane] += c[lane];
        state[3][lane] += d[lane];
        state[4][lane] += e[lane];
        state[5][lane] += f[lane];
        state[6][lane] += g[lane];
        state[7][lane] += h[lane];
    }
}

// ============================================================================
// Explicit AVX2 8-Lane Compression (`__m256i`)
// ============================================================================
#define AVX2_ROTR32(x, n) \
    _mm256_or_si256(_mm256_srli_epi32((x), (n)), _mm256_slli_epi32((x), 32 - (n)))

#define AVX2_BIG_SIGMA0(a) \
    _mm256_xor_si256(_mm256_xor_si256(AVX2_ROTR32((a), 2), AVX2_ROTR32((a), 13)), AVX2_ROTR32((a), 22))

#define AVX2_BIG_SIGMA1(e) \
    _mm256_xor_si256(_mm256_xor_si256(AVX2_ROTR32((e), 6), AVX2_ROTR32((e), 11)), AVX2_ROTR32((e), 25))

#define AVX2_SMALL_SIGMA0(x) \
    _mm256_xor_si256(_mm256_xor_si256(AVX2_ROTR32((x), 7), AVX2_ROTR32((x), 18)), _mm256_srli_epi32((x), 3))

#define AVX2_SMALL_SIGMA1(x) \
    _mm256_xor_si256(_mm256_xor_si256(AVX2_ROTR32((x), 17), AVX2_ROTR32((x), 19)), _mm256_srli_epi32((x), 10))

#define AVX2_CH(e, f, g) \
    _mm256_xor_si256(_mm256_and_si256((e), (f)), _mm256_andnot_si256((e), (g)))

#define AVX2_MAJ(a, b, c) \
    _mm256_or_si256(_mm256_and_si256((a), _mm256_or_si256((b), (c))), _mm256_and_si256((b), (c)))

#define AVX2_ROUND(a, b, c, d, e, f, g, h, k_const, w_vec) \
    do { \
        const __m256i s1_ = AVX2_BIG_SIGMA1(e); \
        const __m256i ch_ = AVX2_CH((e), (f), (g)); \
        const __m256i kw_ = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(k_const)), (w_vec)); \
        const __m256i t1_ = _mm256_add_epi32(_mm256_add_epi32((h), s1_), _mm256_add_epi32(ch_, kw_)); \
        const __m256i s0_ = AVX2_BIG_SIGMA0(a); \
        const __m256i mj_ = AVX2_MAJ((a), (b), (c)); \
        const __m256i t2_ = _mm256_add_epi32(s0_, mj_); \
        (d) = _mm256_add_epi32((d), t1_); \
        (h) = _mm256_add_epi32(t1_, t2_); \
    } while (0)

#define AVX2_EXPAND_AND_ROUND(a, b, c, d, e, f, g, h, idx) \
    do { \
        const __m256i s0w_ = AVX2_SMALL_SIGMA0(w[((idx) + 1) & 15]); \
        const __m256i s1w_ = AVX2_SMALL_SIGMA1(w[((idx) + 14) & 15]); \
        w[(idx) & 15] = _mm256_add_epi32( \
            _mm256_add_epi32(w[(idx) & 15], s0w_), \
            _mm256_add_epi32(w[((idx) + 9) & 15], s1w_)); \
        AVX2_ROUND((a), (b), (c), (d), (e), (f), (g), (h), K256_SIMD[idx], w[(idx) & 15]); \
    } while (0)

inline void avx2_compress_8way(__m256i state[8], __m256i w[16]) noexcept {
    __m256i a = state[0];
    __m256i b = state[1];
    __m256i c = state[2];
    __m256i d = state[3];
    __m256i e = state[4];
    __m256i f = state[5];
    __m256i g = state[6];
    __m256i h = state[7];

    // Rounds 0..15 (fully unrolled in 8-round register-rotated groups)
    AVX2_ROUND(a, b, c, d, e, f, g, h, K256_SIMD[ 0], w[ 0]);
    AVX2_ROUND(h, a, b, c, d, e, f, g, K256_SIMD[ 1], w[ 1]);
    AVX2_ROUND(g, h, a, b, c, d, e, f, K256_SIMD[ 2], w[ 2]);
    AVX2_ROUND(f, g, h, a, b, c, d, e, K256_SIMD[ 3], w[ 3]);
    AVX2_ROUND(e, f, g, h, a, b, c, d, K256_SIMD[ 4], w[ 4]);
    AVX2_ROUND(d, e, f, g, h, a, b, c, K256_SIMD[ 5], w[ 5]);
    AVX2_ROUND(c, d, e, f, g, h, a, b, K256_SIMD[ 6], w[ 6]);
    AVX2_ROUND(b, c, d, e, f, g, h, a, K256_SIMD[ 7], w[ 7]);

    AVX2_ROUND(a, b, c, d, e, f, g, h, K256_SIMD[ 8], w[ 8]);
    AVX2_ROUND(h, a, b, c, d, e, f, g, K256_SIMD[ 9], w[ 9]);
    AVX2_ROUND(g, h, a, b, c, d, e, f, K256_SIMD[10], w[10]);
    AVX2_ROUND(f, g, h, a, b, c, d, e, K256_SIMD[11], w[11]);
    AVX2_ROUND(e, f, g, h, a, b, c, d, K256_SIMD[12], w[12]);
    AVX2_ROUND(d, e, f, g, h, a, b, c, K256_SIMD[13], w[13]);
    AVX2_ROUND(c, d, e, f, g, h, a, b, K256_SIMD[14], w[14]);
    AVX2_ROUND(b, c, d, e, f, g, h, a, K256_SIMD[15], w[15]);

    // Rounds 16..63
    for (int base = 16; base < 64; base += 8) {
        AVX2_EXPAND_AND_ROUND(a, b, c, d, e, f, g, h, base + 0);
        AVX2_EXPAND_AND_ROUND(h, a, b, c, d, e, f, g, base + 1);
        AVX2_EXPAND_AND_ROUND(g, h, a, b, c, d, e, f, base + 2);
        AVX2_EXPAND_AND_ROUND(f, g, h, a, b, c, d, e, base + 3);
        AVX2_EXPAND_AND_ROUND(e, f, g, h, a, b, c, d, base + 4);
        AVX2_EXPAND_AND_ROUND(d, e, f, g, h, a, b, c, base + 5);
        AVX2_EXPAND_AND_ROUND(c, d, e, f, g, h, a, b, base + 6);
        AVX2_EXPAND_AND_ROUND(b, c, d, e, f, g, h, a, base + 7);
    }

    state[0] = _mm256_add_epi32(state[0], a);
    state[1] = _mm256_add_epi32(state[1], b);
    state[2] = _mm256_add_epi32(state[2], c);
    state[3] = _mm256_add_epi32(state[3], d);
    state[4] = _mm256_add_epi32(state[4], e);
    state[5] = _mm256_add_epi32(state[5], f);
    state[6] = _mm256_add_epi32(state[6], g);
    state[7] = _mm256_add_epi32(state[7], h);
}

inline std::uint32_t avx2_execute_and_check(
    const Sha256Midstate& midstate,
    __m256i w2_nonce_hi,
    __m256i w3_nonce_lo,
    const Target256& target,
    bool double_sha256,
    int* out_first_winning_lane,
    Hash256* out_winning_hash,
    Hash256 out_all_digests[8]) noexcept
{
    const __m256i zero = _mm256_setzero_si256();
    __m256i state[8];
    for (int i = 0; i < 8; ++i) {
        state[i] = _mm256_set1_epi32(static_cast<int>(midstate.state[i]));
    }

    __m256i w[16] = {
        _mm256_set1_epi32(static_cast<int>(midstate.block1_w0)),
        _mm256_set1_epi32(static_cast<int>(midstate.block1_w1)),
        w2_nonce_hi,
        w3_nonce_lo,
        _mm256_set1_epi32(static_cast<int>(0x80000000u)),
        zero, zero, zero,
        zero, zero, zero, zero,
        zero, zero, zero,
        _mm256_set1_epi32(640) // 80 bytes * 8 = 640 bits
    };

    avx2_compress_8way(state, w);

    if (double_sha256) {
        __m256i w2[16] = {
            state[0], state[1], state[2], state[3],
            state[4], state[5], state[6], state[7],
            _mm256_set1_epi32(static_cast<int>(0x80000000u)),
            zero, zero, zero,
            zero, zero, zero,
            _mm256_set1_epi32(256) // 32 bytes * 8 = 256 bits
        };
        for (int i = 0; i < 8; ++i) {
            state[i] = _mm256_set1_epi32(static_cast<int>(SHA256_IV[i]));
        }
        avx2_compress_8way(state, w2);
    }

    // 3-instruction unsigned 32-bit vector pre-filter:
    //   unsigned(H0 <= max_h0)  <==>  max_epu32(H0, max_h0) == max_h0
    const __m256i v_max_h0 = _mm256_set1_epi32(static_cast<int>(target.words[0]));
    const __m256i v_clamped = _mm256_max_epu32(state[0], v_max_h0);
    const __m256i v_cmp = _mm256_cmpeq_epi32(v_clamped, v_max_h0);
    const int byte_mask = _mm256_movemask_epi8(v_cmp);

    if (byte_mask == 0 && out_all_digests == nullptr) {
        return 0u;
    }

    // Extract 8x8 state matrix only on candidate hit (or when unit tests request all digests)
    alignas(32) std::uint32_t lanes[8][8];
    for (int word = 0; word < 8; ++word) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes[word]), state[word]);
    }

    std::uint32_t hit_mask = 0u;
    int first_lane = -1;

    for (int lane = 0; lane < 8; ++lane) {
        const std::uint32_t lane_words[8] = {
            lanes[0][lane], lanes[1][lane], lanes[2][lane], lanes[3][lane],
            lanes[4][lane], lanes[5][lane], lanes[6][lane], lanes[7][lane]
        };

        if (out_all_digests != nullptr) {
            out_all_digests[lane] = words_to_hash(lane_words);
        }

        if (target.is_met_by_words(lane_words)) {
            hit_mask |= (1u << lane);
            if (first_lane < 0) {
                first_lane = lane;
                if (out_winning_hash != nullptr) {
                    *out_winning_hash = words_to_hash(lane_words);
                }
            }
        }
    }

    if (first_lane >= 0 && out_first_winning_lane != nullptr) {
        *out_first_winning_lane = first_lane;
    }
    return hit_mask;
}

} // namespace

// ============================================================================
// Public OpenMP SIMD 8-Way Implementation
// ============================================================================
std::uint32_t sha256_midstate_omp_simd_8way(
    const Sha256Midstate& midstate,
    const std::uint64_t nonces[8],
    const Target256& target,
    bool double_sha256,
    int* out_first_winning_lane,
    Hash256* out_winning_hash,
    Hash256 out_all_digests[8]) noexcept
{
    alignas(32) std::uint32_t state[8][8];
    alignas(32) std::uint32_t w[16][8]{};

    for (int word = 0; word < 8; ++word) {
        const std::uint32_t ms_word = midstate.state[word];
        #pragma omp simd
        for (int lane = 0; lane < 8; ++lane) {
            state[word][lane] = ms_word;
        }
    }

    #pragma omp simd
    for (int lane = 0; lane < 8; ++lane) {
        w[0][lane]  = midstate.block1_w0;
        w[1][lane]  = midstate.block1_w1;
        w[2][lane]  = static_cast<std::uint32_t>(nonces[lane] >> 32);
        w[3][lane]  = static_cast<std::uint32_t>(nonces[lane] & 0xFFFFFFFFULL);
        w[4][lane]  = 0x80000000u;
        w[15][lane] = 640u;
    }

    omp_simd_compress_8way(state, w);

    if (double_sha256) {
        alignas(32) std::uint32_t w2[16][8]{};
        for (int word = 0; word < 8; ++word) {
            for (int lane = 0; lane < 8; ++lane) {
                w2[word][lane] = state[word][lane];
                state[word][lane] = SHA256_IV[word];
            }
        }
        for (int lane = 0; lane < 8; ++lane) {
            w2[8][lane]  = 0x80000000u;
            w2[15][lane] = 256u;
        }
        omp_simd_compress_8way(state, w2);
    }

    std::uint32_t hit_mask = 0u;
    int first_lane = -1;

    // Fast scalar check on H0 first before extracting full 8 words
    const std::uint32_t max_h0 = target.words[0];
    for (int lane = 0; lane < 8; ++lane) {
        if (out_all_digests == nullptr && state[0][lane] > max_h0) {
            continue;
        }
        const std::uint32_t lane_words[8] = {
            state[0][lane], state[1][lane], state[2][lane], state[3][lane],
            state[4][lane], state[5][lane], state[6][lane], state[7][lane]
        };
        if (out_all_digests != nullptr) {
            out_all_digests[lane] = words_to_hash(lane_words);
        }
        if (target.is_met_by_words(lane_words)) {
            hit_mask |= (1u << lane);
            if (first_lane < 0) {
                first_lane = lane;
                if (out_winning_hash != nullptr) {
                    *out_winning_hash = words_to_hash(lane_words);
                }
            }
        }
    }

    if (first_lane >= 0 && out_first_winning_lane != nullptr) {
        *out_first_winning_lane = first_lane;
    }
    return hit_mask;
}

// ============================================================================
// Public Explicit AVX2 8-Way Implementations
// ============================================================================
std::uint32_t sha256_midstate_avx2_8way_contiguous(
    const Sha256Midstate& midstate,
    std::uint64_t base_nonce,
    const Target256& target,
    bool double_sha256,
    int* out_first_winning_lane,
    Hash256* out_winning_hash,
    Hash256 out_all_digests[8]) noexcept
{
    // When (base_nonce & 7) == 0 (or low32 <= 0xFFFFFFF8), adding {0..7} never carries into high32!
    const std::uint32_t lo = static_cast<std::uint32_t>(base_nonce & 0xFFFFFFFFULL);
    if (lo <= 0xFFFFFFF8u) {
        const __m256i w2_hi = _mm256_set1_epi32(static_cast<int>(base_nonce >> 32));
        const __m256i offsets = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i w3_lo = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(lo)), offsets);
        return avx2_execute_and_check(
            midstate, w2_hi, w3_lo, target, double_sha256,
            out_first_winning_lane, out_winning_hash, out_all_digests);
    }

    const std::uint64_t nonces[8] = {
        base_nonce + 0, base_nonce + 1, base_nonce + 2, base_nonce + 3,
        base_nonce + 4, base_nonce + 5, base_nonce + 6, base_nonce + 7
    };
    return sha256_midstate_avx2_8way_arbitrary(
        midstate, nonces, target, double_sha256,
        out_first_winning_lane, out_winning_hash, out_all_digests);
}

std::uint32_t sha256_midstate_avx2_8way_arbitrary(
    const Sha256Midstate& midstate,
    const std::uint64_t nonces[8],
    const Target256& target,
    bool double_sha256,
    int* out_first_winning_lane,
    Hash256* out_winning_hash,
    Hash256 out_all_digests[8]) noexcept
{
    const __m256i w2_hi = _mm256_setr_epi32(
        static_cast<int>(nonces[0] >> 32), static_cast<int>(nonces[1] >> 32),
        static_cast<int>(nonces[2] >> 32), static_cast<int>(nonces[3] >> 32),
        static_cast<int>(nonces[4] >> 32), static_cast<int>(nonces[5] >> 32),
        static_cast<int>(nonces[6] >> 32), static_cast<int>(nonces[7] >> 32));

    const __m256i w3_lo = _mm256_setr_epi32(
        static_cast<int>(nonces[0] & 0xFFFFFFFFULL), static_cast<int>(nonces[1] & 0xFFFFFFFFULL),
        static_cast<int>(nonces[2] & 0xFFFFFFFFULL), static_cast<int>(nonces[3] & 0xFFFFFFFFULL),
        static_cast<int>(nonces[4] & 0xFFFFFFFFULL), static_cast<int>(nonces[5] & 0xFFFFFFFFULL),
        static_cast<int>(nonces[6] & 0xFFFFFFFFULL), static_cast<int>(nonces[7] & 0xFFFFFFFFULL));

    return avx2_execute_and_check(
        midstate, w2_hi, w3_lo, target, double_sha256,
        out_first_winning_lane, out_winning_hash, out_all_digests);
}

} // namespace pow_miner
