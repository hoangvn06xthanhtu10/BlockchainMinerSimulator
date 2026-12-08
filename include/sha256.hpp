#pragma once

#include "block_header.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace pow_miner {

inline constexpr std::array<std::uint32_t, 8> SHA256_IV = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

// Precomputed SHA-256 Midstate after compressing the first 64 invariant bytes
// of an 80-byte BlockHeader80, plus the two constant words W[0], W[1] of Block 1.
struct Sha256Midstate {
    std::array<std::uint32_t, 8> state{};
    std::uint32_t block1_w0 = 0; // merkle_root[28..31]
    std::uint32_t block1_w1 = 0; // timestamp
};

// General arbitrary-length FIPS 180-4 SHA-256 (used for transactions, Merkle trees, tests)
Hash256 sha256_bytes(const std::uint8_t* data, std::size_t len) noexcept;
Hash256 sha256_string(const std::string& s) noexcept;
Hash256 sha256d_bytes(const std::uint8_t* data, std::size_t len) noexcept;

// Compress a single 64-byte block into `state[8]`
void sha256_compress_block(std::uint32_t state[8], const std::uint8_t block[64]) noexcept;

// Full 80-byte Block Header hashing WITHOUT Midstate (computes both 64B blocks every nonce)
void sha256_header_full_words(
    const BlockHeader80& header,
    std::uint64_t nonce,
    bool double_sha256,
    std::uint32_t out_words[8]) noexcept;

Hash256 sha256_header_full(
    const BlockHeader80& header,
    std::uint64_t nonce,
    bool double_sha256 = false) noexcept;

// Precompute Midstate from the first 64 invariant bytes of BlockHeader80
Sha256Midstate sha256_prepare_midstate(const BlockHeader80& header) noexcept;

// Fast Scalar Midstate hashing: compresses ONLY Block 1 starting from `midstate`
void sha256_header_midstate_words(
    const Sha256Midstate& midstate,
    std::uint64_t nonce,
    bool double_sha256,
    std::uint32_t out_words[8]) noexcept;

Hash256 sha256_header_midstate(
    const Sha256Midstate& midstate,
    std::uint64_t nonce,
    bool double_sha256 = false) noexcept;

inline Hash256 words_to_hash(const std::uint32_t words[8]) noexcept {
    Hash256 h{};
    for (std::size_t i = 0; i < 8; ++i) {
        store_be32(h.data() + i * 4, words[i]);
    }
    return h;
}

} // namespace pow_miner
