#include "sha256.hpp"
#include <cstring>

namespace pow_miner {

namespace {

inline constexpr std::uint32_t K256[64] = {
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

inline constexpr std::uint32_t rotr32(std::uint32_t x, unsigned int n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline constexpr std::uint32_t ch32(std::uint32_t e, std::uint32_t f, std::uint32_t g) noexcept {
    return (e & f) ^ (~e & g);
}

inline constexpr std::uint32_t maj32(std::uint32_t a, std::uint32_t b, std::uint32_t c) noexcept {
    return (a & b) ^ (a & c) ^ (b & c);
}

inline constexpr std::uint32_t big_sigma0(std::uint32_t a) noexcept {
    return rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
}

inline constexpr std::uint32_t big_sigma1(std::uint32_t e) noexcept {
    return rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
}

inline constexpr std::uint32_t small_sigma0(std::uint32_t x) noexcept {
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
}

inline constexpr std::uint32_t small_sigma1(std::uint32_t x) noexcept {
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10);
}

#define SHA256_ROUND_SCALAR(a, b, c, d, e, f, g, h, k, w) \
    do { \
        const std::uint32_t t1_ = (h) + big_sigma1(e) + ch32((e), (f), (g)) + (k) + (w); \
        const std::uint32_t t2_ = big_sigma0(a) + maj32((a), (b), (c)); \
        (d) += t1_; \
        (h) = t1_ + t2_; \
    } while (0)

inline void sha256_compress_words(std::uint32_t state[8], std::uint32_t w[16]) noexcept {
    std::uint32_t a = state[0];
    std::uint32_t b = state[1];
    std::uint32_t c = state[2];
    std::uint32_t d = state[3];
    std::uint32_t e = state[4];
    std::uint32_t f = state[5];
    std::uint32_t g = state[6];
    std::uint32_t h = state[7];

    // Rounds 0..15
    for (int i = 0; i < 16; i += 8) {
        SHA256_ROUND_SCALAR(a, b, c, d, e, f, g, h, K256[i + 0], w[i + 0]);
        SHA256_ROUND_SCALAR(h, a, b, c, d, e, f, g, K256[i + 1], w[i + 1]);
        SHA256_ROUND_SCALAR(g, h, a, b, c, d, e, f, K256[i + 2], w[i + 2]);
        SHA256_ROUND_SCALAR(f, g, h, a, b, c, d, e, K256[i + 3], w[i + 3]);
        SHA256_ROUND_SCALAR(e, f, g, h, a, b, c, d, K256[i + 4], w[i + 4]);
        SHA256_ROUND_SCALAR(d, e, f, g, h, a, b, c, K256[i + 5], w[i + 5]);
        SHA256_ROUND_SCALAR(c, d, e, f, g, h, a, b, K256[i + 6], w[i + 6]);
        SHA256_ROUND_SCALAR(b, c, d, e, f, g, h, a, K256[i + 7], w[i + 7]);
    }

    // Rounds 16..63 using rolling 16-word message schedule
    for (int i = 16; i < 64; i += 8) {
        #define EXPAND_W(idx) (w[(idx) & 15] += small_sigma0(w[((idx) + 1) & 15]) + w[((idx) + 9) & 15] + small_sigma1(w[((idx) + 14) & 15]))
        SHA256_ROUND_SCALAR(a, b, c, d, e, f, g, h, K256[i + 0], EXPAND_W(i + 0));
        SHA256_ROUND_SCALAR(h, a, b, c, d, e, f, g, K256[i + 1], EXPAND_W(i + 1));
        SHA256_ROUND_SCALAR(g, h, a, b, c, d, e, f, K256[i + 2], EXPAND_W(i + 2));
        SHA256_ROUND_SCALAR(f, g, h, a, b, c, d, e, K256[i + 3], EXPAND_W(i + 3));
        SHA256_ROUND_SCALAR(e, f, g, h, a, b, c, d, K256[i + 4], EXPAND_W(i + 4));
        SHA256_ROUND_SCALAR(d, e, f, g, h, a, b, c, K256[i + 5], EXPAND_W(i + 5));
        SHA256_ROUND_SCALAR(c, d, e, f, g, h, a, b, K256[i + 6], EXPAND_W(i + 6));
        SHA256_ROUND_SCALAR(b, c, d, e, f, g, h, a, K256[i + 7], EXPAND_W(i + 7));
        #undef EXPAND_W
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

// Hash a 32-byte (8-word) intermediate digest directly into a second SHA-256 (for SHA-256d)
inline void sha256_second_round_32bytes(const std::uint32_t in_words[8], std::uint32_t out_words[8]) noexcept {
    std::uint32_t w[16] = {
        in_words[0], in_words[1], in_words[2], in_words[3],
        in_words[4], in_words[5], in_words[6], in_words[7],
        0x80000000u, 0u, 0u, 0u,
        0u,          0u, 0u, 256u // 32 bytes * 8 = 256 bits
    };
    std::memcpy(out_words, SHA256_IV.data(), sizeof(std::uint32_t) * 8);
    sha256_compress_words(out_words, w);
}

} // namespace

void sha256_compress_block(std::uint32_t state[8], const std::uint8_t block[64]) noexcept {
    std::uint32_t w[16];
    for (int i = 0; i < 16; ++i) {
        w[i] = load_be32(block + i * 4);
    }
    sha256_compress_words(state, w);
}

Hash256 sha256_bytes(const std::uint8_t* data, std::size_t len) noexcept {
    std::uint32_t state[8];
    std::memcpy(state, SHA256_IV.data(), sizeof(state));

    std::size_t offset = 0;
    while (len - offset >= 64) {
        sha256_compress_block(state, data + offset);
        offset += 64;
    }

    std::uint8_t tail[128]{};
    const std::size_t rem = len - offset;
    if (rem > 0) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;

    const std::uint64_t bit_len = static_cast<std::uint64_t>(len) * 8ULL;
    if (rem < 56) {
        store_be64(tail + 56, bit_len);
        sha256_compress_block(state, tail);
    } else {
        store_be64(tail + 120, bit_len);
        sha256_compress_block(state, tail);
        sha256_compress_block(state, tail + 64);
    }

    return words_to_hash(state);
}

Hash256 sha256_string(const std::string& s) noexcept {
    return sha256_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
}

Hash256 sha256d_bytes(const std::uint8_t* data, std::size_t len) noexcept {
    Hash256 first = sha256_bytes(data, len);
    return sha256_bytes(first.data(), first.size());
}

void sha256_header_full_words(
    const BlockHeader80& header,
    std::uint64_t nonce,
    bool double_sha256,
    std::uint32_t out_words[8]) noexcept
{
    const RawHeader80 raw = header.serialize(nonce);
    std::uint32_t state[8];
    std::memcpy(state, SHA256_IV.data(), sizeof(state));

    // Block 0: bytes 0..63
    sha256_compress_block(state, raw.data());

    // Block 1: bytes 64..79 + FIPS 180-4 padding (80 * 8 = 640 bits = 0x280)
    std::uint32_t w1[16] = {
        load_be32(raw.data() + 64),
        load_be32(raw.data() + 68),
        load_be32(raw.data() + 72),
        load_be32(raw.data() + 76),
        0x80000000u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u,
        0u, 0u, 0u, 640u
    };
    sha256_compress_words(state, w1);

    if (double_sha256) {
        sha256_second_round_32bytes(state, out_words);
    } else {
        std::memcpy(out_words, state, sizeof(state));
    }
}

Hash256 sha256_header_full(
    const BlockHeader80& header,
    std::uint64_t nonce,
    bool double_sha256) noexcept
{
    std::uint32_t words[8];
    sha256_header_full_words(header, nonce, double_sha256, words);
    return words_to_hash(words);
}

Sha256Midstate sha256_prepare_midstate(const BlockHeader80& header) noexcept {
    const RawHeader80 raw = header.serialize(0);
    Sha256Midstate ms{};
    ms.state = SHA256_IV;
    sha256_compress_block(ms.state.data(), raw.data()); // Compress invariant first 64 bytes once!
    ms.block1_w0 = header.block1_w0();
    ms.block1_w1 = header.block1_w1();
    return ms;
}

void sha256_header_midstate_words(
    const Sha256Midstate& midstate,
    std::uint64_t nonce,
    bool double_sha256,
    std::uint32_t out_words[8]) noexcept
{
    std::uint32_t state[8];
    std::memcpy(state, midstate.state.data(), sizeof(state));

    std::uint32_t w1[16] = {
        midstate.block1_w0,
        midstate.block1_w1,
        static_cast<std::uint32_t>(nonce >> 32),
        static_cast<std::uint32_t>(nonce & 0xFFFFFFFFULL),
        0x80000000u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u,
        0u, 0u, 0u, 640u
    };
    sha256_compress_words(state, w1);

    if (double_sha256) {
        sha256_second_round_32bytes(state, out_words);
    } else {
        std::memcpy(out_words, state, sizeof(state));
    }
}

Hash256 sha256_header_midstate(
    const Sha256Midstate& midstate,
    std::uint64_t nonce,
    bool double_sha256) noexcept
{
    std::uint32_t words[8];
    sha256_header_midstate_words(midstate, nonce, double_sha256, words);
    return words_to_hash(words);
}

} // namespace pow_miner
