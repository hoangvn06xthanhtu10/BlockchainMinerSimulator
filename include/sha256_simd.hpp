#pragma once

#include "block_header.hpp"
#include "sha256.hpp"
#include <cstdint>

namespace pow_miner {

inline constexpr std::uint32_t SIMD_WIDTH_8 = 8;

// ============================================================================
// Level 2a: OpenMP 4.0+ `#pragma omp simd` 8-Way Multi-Buffer Midstate SHA-256
// ----------------------------------------------------------------------------
// Computes 8 SHA-256 hashes simultaneously using Structure-of-Arrays (SoA)
// layout vectorized via `#pragma omp simd`.
// - Returns bitmask (bits 0..7) of lanes whose 256-bit digest satisfies `<= target`.
// - If `out_all_digests != nullptr`, writes all 8 256-bit digests (for unit tests).
// - If bitmask != 0 and `out_first_winning_lane != nullptr`, records lowest winning
//   lane index [0..7] and its `Hash256` in `out_winning_hash`.
// ============================================================================
std::uint32_t sha256_midstate_omp_simd_8way(
    const Sha256Midstate& midstate,
    const std::uint64_t nonces[8],
    const Target256& target,
    bool double_sha256,
    int* out_first_winning_lane = nullptr,
    Hash256* out_winning_hash = nullptr,
    Hash256 out_all_digests[8] = nullptr) noexcept;

// ============================================================================
// Level 2b: Explicit AVX2 Intrinsics (`__m256i`) 8-Way Parallel Midstate SHA-256
// ----------------------------------------------------------------------------
// Computes 8 SHA-256 hashes simultaneously in 256-bit YMM registers using a
// register-rotated rolling 16-word message schedule and 3-instruction unsigned
// vector pre-filtering (`vpmaxud` + `vpcmpeqd` + `vpmovmskb`).
// ============================================================================

// Contiguous aligned fast-path: hashes `{base_nonce + 0, ..., base_nonce + 7}`
std::uint32_t sha256_midstate_avx2_8way_contiguous(
    const Sha256Midstate& midstate,
    std::uint64_t base_nonce,
    const Target256& target,
    bool double_sha256,
    int* out_first_winning_lane = nullptr,
    Hash256* out_winning_hash = nullptr,
    Hash256 out_all_digests[8] = nullptr) noexcept;

// Arbitrary 8-nonce gather path (supports strided nonces across threads)
std::uint32_t sha256_midstate_avx2_8way_arbitrary(
    const Sha256Midstate& midstate,
    const std::uint64_t nonces[8],
    const Target256& target,
    bool double_sha256,
    int* out_first_winning_lane = nullptr,
    Hash256* out_winning_hash = nullptr,
    Hash256 out_all_digests[8] = nullptr) noexcept;

} // namespace pow_miner
