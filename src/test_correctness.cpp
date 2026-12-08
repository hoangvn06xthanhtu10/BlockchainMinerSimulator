#include "block_header.hpp"
#include "blockchain.hpp"
#include "miner.hpp"
#include "sha256.hpp"
#include "sha256_simd.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

using namespace pow_miner;

namespace {

int g_passed = 0;
int g_failed = 0;

void check_cond(bool cond, const char* expr, const char* file, int line, const std::string& msg = "") {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s:%d: %s %s\n", file, line, expr, msg.c_str());
    }
}

#define TEST_ASSERT(cond) check_cond((cond), #cond, __FILE__, __LINE__)
#define TEST_ASSERT_MSG(cond, msg) check_cond((cond), #cond, __FILE__, __LINE__, (msg))

// 1. Official NIST FIPS 180-4 & Bitcoin Genesis Block Test Vectors
void test_nist_and_bitcoin_vectors() {
    std::printf("[TEST 1] NIST FIPS 180-4 & Bitcoin Genesis SHA-256 Test Vectors...\n");

    TEST_ASSERT(hash_to_hex(sha256_string("")) ==
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    TEST_ASSERT(hash_to_hex(sha256_string("abc")) ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    TEST_ASSERT(hash_to_hex(sha256_string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    TEST_ASSERT(hash_to_hex(sha256_string(
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu")) ==
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");

    // Bitcoin Block #0 (Satoshi's 80-byte Genesis Block Header)
    const std::string btc_genesis_hex =
        "01000000"
        "0000000000000000000000000000000000000000000000000000000000000000"
        "3ba3edfd7a7b12b27ac72c3e67768f617fc81bc3888a51323a9fb8aa4b1e5e4a"
        "29ab5f49"
        "ffff001d"
        "1dac2b7c";
    std::uint8_t btc_raw[80]{};
    for (std::size_t i = 0; i < 80; ++i) {
        btc_raw[i] = static_cast<std::uint8_t>(std::stoul(btc_genesis_hex.substr(i * 2, 2), nullptr, 16));
    }
    const Hash256 btc_hash = sha256d_bytes(btc_raw, 80);
    // Raw internal byte order of 000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f:
    TEST_ASSERT(hash_to_hex(btc_hash) ==
                "6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000");
}

// 2. Cross-Check All 4 Kernels (FullScalar, Midstate, OMP SIMD, AVX2) Bit-for-Bit
void test_kernel_equivalence() {
    std::printf("[TEST 2] Bit-Exact Cross-Verification of FullScalar, Midstate, OMP SIMD, and AVX2...\n");

    BlockHeader80 hdr{};
    hdr.version = 2;
    hdr.difficulty_bits = 12;
    hdr.prev_hash = sha256_string("prev_block_test_seed");
    hdr.merkle_root = sha256_string("merkle_root_test_seed");
    hdr.timestamp = 1765201234u;

    const Sha256Midstate ms = sha256_prepare_midstate(hdr);
    const Target256 target = Target256::from_difficulty_bits(8); // ~1/256 hit rate to exercise hit masks too!

    const std::uint64_t base_starts[] = {
        0ULL,
        8ULL,
        1337ULL,                    // unaligned start
        0x00000000FFFFFFF8ULL,      // aligned right before 32-bit boundary
        0x00000000FFFFFFFCULL,      // unaligned crossing 32-bit carry boundary!
        0x0123456789ABCDEFULL,      // full 64-bit high+low nonce
        0xFFFFFFFFFFFFFFF0ULL       // near 64-bit max
    };

    for (bool dbl : {false, true}) {
        for (std::uint64_t start : base_starts) {
            std::uint64_t nonces[8];
            for (int l = 0; l < 8; ++l) nonces[l] = start + static_cast<std::uint64_t>(l);

            Hash256 omp_digests[8]{};
            Hash256 avx_contig_digests[8]{};
            Hash256 avx_arb_digests[8]{};

            const std::uint32_t mask_omp = sha256_midstate_omp_simd_8way(
                ms, nonces, target, dbl, nullptr, nullptr, omp_digests);
            const std::uint32_t mask_avx_c = sha256_midstate_avx2_8way_contiguous(
                ms, start, target, dbl, nullptr, nullptr, avx_contig_digests);
            const std::uint32_t mask_avx_a = sha256_midstate_avx2_8way_arbitrary(
                ms, nonces, target, dbl, nullptr, nullptr, avx_arb_digests);

            std::uint32_t expected_mask = 0u;
            for (int l = 0; l < 8; ++l) {
                const RawHeader80 raw = hdr.serialize(nonces[l]);
                const Hash256 ref_bytes = dbl
                    ? sha256d_bytes(raw.data(), raw.size())
                    : sha256_bytes(raw.data(), raw.size());
                const Hash256 ref_full = sha256_header_full(hdr, nonces[l], dbl);
                const Hash256 ref_ms   = sha256_header_midstate(ms, nonces[l], dbl);

                TEST_ASSERT(ref_bytes == ref_full);
                TEST_ASSERT(ref_bytes == ref_ms);
                TEST_ASSERT(ref_bytes == omp_digests[l]);
                TEST_ASSERT(ref_bytes == avx_contig_digests[l]);
                TEST_ASSERT(ref_bytes == avx_arb_digests[l]);

                if (target.is_met_by_hash(ref_bytes)) {
                    expected_mask |= (1u << l);
                }
            }

            TEST_ASSERT(mask_omp == expected_mask);
            TEST_ASSERT(mask_avx_c == expected_mask);
            TEST_ASSERT(mask_avx_a == expected_mask);
        }
    }
}

// 3. Unsigned 32-bit Target Comparison & Cache-Line Alignment Checks
void test_target_and_alignment() {
    std::printf("[TEST 3] 256-Bit Target Thresholds (Unsigned Edge Cases) & alignas(64) Verification...\n");

    // Verify 64-byte hardware cache-line alignment on heap allocations
    std::vector<AlignedThreadStats> stats(32);
    const auto addr = reinterpret_cast<std::uintptr_t>(stats.data());
    TEST_ASSERT(sizeof(AlignedThreadStats) == 64);
    TEST_ASSERT(alignof(AlignedThreadStats) == 64);
    TEST_ASSERT((addr % 64ULL) == 0ULL);

    // Unsigned MSB edge case: H0 = 0x80000000 has MSB = 1 (0 leading zeros)
    // A buggy signed int32 comparison would treat 0x80000000 (-2147483648) as < 0x0000FFFF!
    const Target256 t16 = Target256::from_difficulty_bits(16);
    const std::uint32_t high_bit_words[8] = {0x80000000u, 0, 0, 0, 0, 0, 0, 0};
    const std::uint32_t valid_16_words[8] = {0x0000FFFFu, 0xFFFFFFFFu, 0, 0, 0, 0, 0, 0};
    const std::uint32_t fail_16_words[8]  = {0x00010000u, 0, 0, 0, 0, 0, 0, 0};

    TEST_ASSERT(!t16.is_met_by_words(high_bit_words));
    TEST_ASSERT(t16.is_met_by_words(valid_16_words));
    TEST_ASSERT(!t16.is_met_by_words(fail_16_words));

    // Difficulty > 32 bits (tests multi-word comparison into H1)
    const Target256 t36 = Target256::from_difficulty_bits(36);
    const std::uint32_t valid_36[8] = {0x00000000u, 0x0FFFFFFFu, 0xFFFFFFFFu, 0, 0, 0, 0, 0};
    const std::uint32_t fail_36[8]  = {0x00000000u, 0x10000000u, 0, 0, 0, 0, 0, 0};
    TEST_ASSERT(t36.is_met_by_words(valid_36));
    TEST_ASSERT(!t36.is_met_by_words(fail_36));
}

// 4. End-to-End OpenMP Mining Verification Across All Kernel, Partition, Stop & Schedule Modes
void test_all_miner_configurations() {
    std::printf("[TEST 4] Multi-Thread OpenMP Mining Across All Kernels, Schedules & Early-Stop Modes...\n");

    BlockHeader80 hdr{};
    hdr.version = 1;
    hdr.difficulty_bits = 17; // ~131,072 expected hashes -> instant yet tests multi-batch concurrency
    hdr.prev_hash = sha256_string("openmp_test_prev");
    hdr.merkle_root = sha256_string("openmp_test_merkle");
    hdr.timestamp = 1765300000u;

    const Target256 target = Target256::from_difficulty_bits(hdr.difficulty_bits);

    const KernelMode kernels[] = {
        KernelMode::FullScalar,
        KernelMode::MidstateScalar,
        KernelMode::MidstateOmpSimd,
        KernelMode::MidstateAvx2
    };
    const PartitionMode partitions[] = {
        PartitionMode::Strided,
        PartitionMode::ChunkedOmpFor
    };
    const EarlyStopMode stops[] = {
        EarlyStopMode::OmpCancel,
        EarlyStopMode::AtomicSeqCst,
        EarlyStopMode::AtomicRelaxed
    };
    const SchedulePolicy schedules[] = {
        SchedulePolicy::Static,
        SchedulePolicy::Dynamic,
        SchedulePolicy::Guided
    };

    for (KernelMode km : kernels) {
        for (PartitionMode pm : partitions) {
            for (EarlyStopMode em : stops) {
                if (pm == PartitionMode::Strided && em == EarlyStopMode::OmpCancel) {
                    continue; // `#pragma omp cancel for` applies to `#pragma omp for` loops
                }
                for (SchedulePolicy sp : schedules) {
                    if (pm == PartitionMode::Strided && sp != SchedulePolicy::Static) {
                        continue;
                    }
                    MinerConfig cfg{};
                    cfg.kernel = km;
                    cfg.partition = pm;
                    cfg.early_stop = em;
                    cfg.schedule = sp;
                    cfg.num_threads = 8;
                    cfg.window_nonces = (1ULL << 21);
                    cfg.chunk_nonces = 2048;
                    cfg.check_interval = 512;

                    const MiningResult res = mine_block(hdr, target, cfg);
                    TEST_ASSERT(res.found);
                    if (res.found) {
                        const Hash256 verify_h = sha256_header_full(hdr, res.winning_nonce, false);
                        TEST_ASSERT(verify_h == res.winning_hash);
                        TEST_ASSERT(target.is_met_by_hash(verify_h));
                        TEST_ASSERT(count_leading_zero_bits(verify_h) >= hdr.difficulty_bits);
                    }
                }
            }
        }
    }
}

// 5. Merkle Tree, Merkle Inclusion Proofs & Mini-Blockchain Integrity + Auto-Difficulty
void test_merkle_and_blockchain() {
    std::printf("[TEST 5] Merkle Proofs (Odd/Even Leaves), Chain Tamper Detection & Auto-Difficulty...\n");

    for (std::size_t count : {1ULL, 2ULL, 3ULL, 5ULL, 7ULL, 8ULL}) {
        std::vector<Transaction> txs;
        for (std::size_t i = 0; i < count; ++i) {
            txs.push_back(Transaction{
                "user_" + std::to_string(i),
                "dest_" + std::to_string(i + 1),
                1.5 * static_cast<double>(i + 1),
                0.01,
                1765400000u + static_cast<std::uint32_t>(i),
                "memo_" + std::to_string(i)
            });
        }
        const Hash256 root = compute_merkle_root(txs);
        for (std::size_t i = 0; i < count; ++i) {
            const auto proof = build_merkle_proof(txs, i);
            TEST_ASSERT(verify_merkle_proof(txs[i], proof, root));

            Transaction forged = txs[i];
            forged.amount += 0.0001;
            TEST_ASSERT(!verify_merkle_proof(forged, proof, root));
        }
    }

    // Test MiniBlockchain fast difficulty upward adjustment (start very easy -> target 0.5s -> must increase!)
    ChainConfig ccfg{};
    ccfg.initial_difficulty = 16; // Very fast on AVX2 (< 0.001s)
    ccfg.adjustment_interval = 5;
    ccfg.target_block_time_sec = 0.5;
    ccfg.miner_config.kernel = KernelMode::MidstateAvx2;
    ccfg.miner_config.num_threads = 4;

    MiniBlockchain bc(ccfg);
    bc.initialize_genesis(1765500000u);
    for (std::uint32_t b = 1; b <= 5; ++b) {
        bc.mine_next_block(
            {Transaction{"alice", "bob", 2.5, 0.01, 1765500000u + b, "pay"}},
            "miner_test",
            1765500000u + b);
    }

    std::string err;
    TEST_ASSERT(bc.verify_chain(&err));
    TEST_ASSERT(bc.adjustments().size() == 1);
    TEST_ASSERT(bc.current_difficulty() > ccfg.initial_difficulty);

    // Tamper with Block #2 transaction -> verify_chain() must reject!
    bc.mutable_blocks_for_tamper_test()[2].transactions[1].amount = 999999.0;
    TEST_ASSERT(!bc.verify_chain(&err));
}

} // namespace

int main() {
    std::printf("==========================================================================\n");
    std::printf("  RUNNING COMPREHENSIVE CORRECTNESS TEST SUITE (OMP_CANCELLATION = %d)\n",
                omp_get_cancellation());
    std::printf("==========================================================================\n");

    test_nist_and_bitcoin_vectors();
    test_kernel_equivalence();
    test_target_and_alignment();
    test_all_miner_configurations();
    test_merkle_and_blockchain();

    std::printf("--------------------------------------------------------------------------\n");
    std::printf("  SUMMARY: %d assertions PASSED, %d FAILED\n", g_passed, g_failed);
    std::printf("==========================================================================\n");
    return (g_failed == 0) ? 0 : 1;
}
