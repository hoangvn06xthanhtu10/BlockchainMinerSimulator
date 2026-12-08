#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace pow_miner {

using Hash256 = std::array<std::uint8_t, 32>;
using RawHeader80 = std::array<std::uint8_t, 80>;

// ============================================================================
// Big-Endian Serialization Helpers (FIPS 180-4 SHA-256 Native Byte Order)
// ============================================================================
inline constexpr void store_be16(std::uint8_t* dst, std::uint16_t v) noexcept {
    dst[0] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    dst[1] = static_cast<std::uint8_t>(v & 0xFFu);
}

inline constexpr void store_be32(std::uint8_t* dst, std::uint32_t v) noexcept {
    dst[0] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
    dst[1] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
    dst[2] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    dst[3] = static_cast<std::uint8_t>(v & 0xFFu);
}

inline constexpr void store_be64(std::uint8_t* dst, std::uint64_t v) noexcept {
    store_be32(dst, static_cast<std::uint32_t>(v >> 32));
    store_be32(dst + 4, static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
}

inline constexpr std::uint32_t load_be32(const std::uint8_t* src) noexcept {
    return (static_cast<std::uint32_t>(src[0]) << 24) |
           (static_cast<std::uint32_t>(src[1]) << 16) |
           (static_cast<std::uint32_t>(src[2]) << 8)  |
            static_cast<std::uint32_t>(src[3]);
}

// ============================================================================
// Hex Formatting & Parsing Utilities
// ============================================================================
inline std::string bytes_to_hex(const std::uint8_t* data, std::size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (std::size_t i = 0; i < len; ++i) {
        out[2 * i]     = kHex[(data[i] >> 4) & 0x0Fu];
        out[2 * i + 1] = kHex[data[i] & 0x0Fu];
    }
    return out;
}

inline std::string hash_to_hex(const Hash256& h) {
    return bytes_to_hex(h.data(), h.size());
}

inline Hash256 hex_to_hash(const std::string& hex) {
    if (hex.size() != 64) {
        throw std::invalid_argument("SHA-256 hex string must be exactly 64 characters");
    }
    auto nibble = [](char c) -> std::uint8_t {
        if (c >= '0' && c <= '9') return static_cast<std::uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<std::uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<std::uint8_t>(c - 'A' + 10);
        throw std::invalid_argument("Invalid hex character");
    };
    Hash256 out{};
    for (std::size_t i = 0; i < 32; ++i) {
        out[i] = static_cast<std::uint8_t>((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
    }
    return out;
}

// ============================================================================
// 256-bit Target Threshold Representation
// ----------------------------------------------------------------------------
// Target for `difficulty_bits` leading zero bits (`0 <= d <= 255`):
//   target = 2^(256 - d) - 1   (or strict `< 2^(256 - d)`)
// Using inclusive `hash <= max_valid_hash` where `max_valid_hash = 2^(256 - d) - 1`:
//   - All top `d` bits of `max_valid_hash` are 0, and all remaining `(256 - d)` bits are 1!
//   - Thus `hash <= target` holds IF AND ONLY IF the first `d` bits of `hash` are ALL ZERO!
//   - Supports BOTH bit-count difficulty `d` AND arbitrary 256-bit fine-grained targets!
// ============================================================================
struct Target256 {
    std::array<std::uint32_t, 8> words{}; // Big-endian 32-bit words: words[0] is MSB (H0)

    static Target256 from_difficulty_bits(std::uint16_t difficulty_bits) noexcept {
        Target256 t{};
        if (difficulty_bits >= 256) {
            // Impossible target (all zeros), only hash == 0 passes
            return t;
        }
        for (std::size_t i = 0; i < 8; ++i) {
            const std::uint32_t word_bit_start = static_cast<std::uint32_t>(i * 32);
            if (difficulty_bits <= word_bit_start) {
                t.words[i] = 0xFFFFFFFFu;
            } else if (difficulty_bits >= word_bit_start + 32) {
                t.words[i] = 0x00000000u;
            } else {
                const std::uint32_t zeros_in_word = difficulty_bits - word_bit_start;
                t.words[i] = (0xFFFFFFFFu >> zeros_in_word);
            }
        }
        return t;
    }

    Hash256 to_bytes() const noexcept {
        Hash256 out{};
        for (std::size_t i = 0; i < 8; ++i) {
            store_be32(out.data() + i * 4, words[i]);
        }
        return out;
    }

    // Fast 256-bit big-endian comparison: returns true iff state_words <= target.words
    bool is_met_by_words(const std::uint32_t h[8]) const noexcept {
        for (std::size_t i = 0; i < 8; ++i) {
            if (h[i] < words[i]) return true;
            if (h[i] > words[i]) return false;
        }
        return true;
    }

    bool is_met_by_hash(const Hash256& digest) const noexcept {
        for (std::size_t i = 0; i < 8; ++i) {
            const std::uint32_t hw = load_be32(digest.data() + i * 4);
            if (hw < words[i]) return true;
            if (hw > words[i]) return false;
        }
        return true;
    }
};

// Count leading zero bits in a 256-bit SHA-256 digest
inline std::uint32_t count_leading_zero_bits(const Hash256& digest) noexcept {
    std::uint32_t count = 0;
    for (std::size_t i = 0; i < 32; ++i) {
        std::uint8_t b = digest[i];
        if (b == 0) {
            count += 8;
        } else {
            for (int bit = 7; bit >= 0; --bit) {
                if ((b & (1u << bit)) == 0) {
                    ++count;
                } else {
                    return count;
                }
            }
        }
    }
    return count;
}

// ============================================================================
// Bitcoin-Aligned 80-Byte Block Header with 64-Bit Extended Nonce Space
// ----------------------------------------------------------------------------
// Byte Layout (80 bytes total = Block 0 [64 bytes] + Block 1 payload [16 bytes]):
//   [0..1]   : uint16_t version          (2 bytes)  \
//   [2..3]   : uint16_t difficulty_bits  (2 bytes)   |--> Block 0 (64 bytes, 100% invariant
//   [4..35]  : Hash256  prev_hash        (32 bytes)  |    across all 2^64 nonces -> Midstate!)
//   [36..63] : merkle_root[0..27]        (28 bytes) /
//   ------------------------------------------------- 64-byte SHA-256 Block Boundary
//   [64..67] : merkle_root[28..31]       (4 bytes)  --> W[0] of Block 1 (constant)
//   [68..71] : uint32_t timestamp        (4 bytes)  --> W[1] of Block 1 (constant)
//   [72..79] : uint64_t nonce            (8 bytes)  --> W[2..3] of Block 1 (varied per hash)
// ============================================================================
struct BlockHeader80 {
    std::uint16_t version = 1;
    std::uint16_t difficulty_bits = 20;
    Hash256       prev_hash{};
    Hash256       merkle_root{};
    std::uint32_t timestamp = 0;
    std::uint64_t nonce = 0;

    RawHeader80 serialize(std::uint64_t override_nonce) const noexcept {
        RawHeader80 buf{};
        store_be16(buf.data() + 0, version);
        store_be16(buf.data() + 2, difficulty_bits);
        std::memcpy(buf.data() + 4, prev_hash.data(), 32);
        std::memcpy(buf.data() + 36, merkle_root.data(), 32);
        store_be32(buf.data() + 68, timestamp);
        store_be64(buf.data() + 72, override_nonce);
        return buf;
    }

    RawHeader80 serialize() const noexcept {
        return serialize(nonce);
    }

    // Constant 32-bit words W[0] and W[1] of the second 64-byte SHA-256 block
    std::uint32_t block1_w0() const noexcept {
        return load_be32(merkle_root.data() + 28);
    }

    std::uint32_t block1_w1() const noexcept {
        return timestamp;
    }
};

} // namespace pow_miner
