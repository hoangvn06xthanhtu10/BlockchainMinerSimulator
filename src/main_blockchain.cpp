#include "blockchain.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

using namespace pow_miner;

namespace {

KernelMode parse_kernel(const std::string& s) {
    if (s == "full")     return KernelMode::FullScalar;
    if (s == "midstate") return KernelMode::MidstateScalar;
    if (s == "ompsimd")  return KernelMode::MidstateOmpSimd;
    return KernelMode::MidstateAvx2;
}

std::vector<Transaction> make_sample_transactions(std::uint32_t block_idx, std::uint32_t ts) {
    static const char* kUsers[] = {
        "alice_wallet", "bob_merchant", "charlie_dex", "diana_pool",
        "evan_node", "fiona_vault", "george_lab", "hana_pay"
    };
    const std::size_t tx_count = 4 + (block_idx % 5); // 4..8 user transactions + 1 coinbase = 5..9 txs
    std::vector<Transaction> txs;
    txs.reserve(tx_count);

    for (std::size_t i = 0; i < tx_count; ++i) {
        const char* sender = kUsers[(block_idx * 3 + i) % 8];
        const char* receiver = kUsers[(block_idx * 5 + i + 1) % 8];
        const double amount = 0.25 + static_cast<double>((block_idx * 7 + i * 13) % 40) * 0.35;
        const double fee = 0.0015 * static_cast<double>(1 + (i % 4));
        txs.push_back(Transaction{
            sender,
            receiver,
            amount,
            fee,
            ts,
            "tx_b" + std::to_string(block_idx) + "_" + std::to_string(i)
        });
    }
    return txs;
}

} // namespace

int main(int argc, char** argv) {
    std::uint32_t num_blocks = 20;
    ChainConfig cfg{};
    cfg.initial_difficulty = 24;
    cfg.adjustment_interval = 5;
    cfg.target_block_time_sec = 2.0;
    cfg.max_step_bits = 3;
    cfg.miner_config.kernel = KernelMode::MidstateAvx2;
    cfg.miner_config.partition = PartitionMode::ChunkedOmpFor;
    cfg.miner_config.early_stop = EarlyStopMode::AtomicRelaxed;
    cfg.miner_config.schedule = SchedulePolicy::Dynamic;
    cfg.miner_config.chunk_nonces = 16384;
    cfg.miner_config.check_interval = 4096;
    cfg.miner_config.num_threads = omp_get_max_threads();

    bool simulate_hashdrop = false;
    std::string csv_path = "results/blockchain_simulation.csv";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--blocks" && i + 1 < argc) {
            num_blocks = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--initial-diff" && i + 1 < argc) {
            cfg.initial_difficulty = static_cast<std::uint16_t>(std::stoul(argv[++i]));
        } else if (arg == "--target-time" && i + 1 < argc) {
            cfg.target_block_time_sec = std::stod(argv[++i]);
        } else if (arg == "--interval" && i + 1 < argc) {
            cfg.adjustment_interval = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.miner_config.num_threads = std::stoi(argv[++i]);
        } else if (arg == "--kernel" && i + 1 < argc) {
            cfg.miner_config.kernel = parse_kernel(argv[++i]);
        } else if (arg == "--sha256d") {
            cfg.miner_config.double_sha256 = true;
        } else if (arg == "--simulate-hashdrop") {
            simulate_hashdrop = true;
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        }
    }

    const int initial_threads = cfg.miner_config.num_threads;
    const int drop_after_block = static_cast<int>((num_blocks * 3) / 5); // e.g., after block 15 of 25

    std::printf("====================================================================================================\n");
    std::printf("  OPENMP + AVX2 PROOF-OF-WORK MINI-BLOCKCHAIN (AUTO-DIFFICULTY & MERKLE TREE)\n");
    std::printf("====================================================================================================\n");
    std::printf("  Kernel Mode        : %s (%s)\n",
                kernel_mode_name(cfg.miner_config.kernel),
                cfg.miner_config.double_sha256 ? "Double SHA-256d" : "Single SHA-256");
    std::printf("  OpenMP Threads     : %d (Schedule: %s, Chunk: %llu, CheckInterval: %llu)\n",
                initial_threads,
                schedule_policy_name(cfg.miner_config.schedule),
                static_cast<unsigned long long>(cfg.miner_config.chunk_nonces),
                static_cast<unsigned long long>(cfg.miner_config.check_interval));
    std::printf("  Initial Difficulty : %u leading zero bits\n", cfg.initial_difficulty);
    std::printf("  Retarget Policy    : Every %u blocks -> Target %.2f sec/block\n",
                cfg.adjustment_interval, cfg.target_block_time_sec);
    if (simulate_hashdrop) {
        std::printf("  Hashpower Scenario : Drop from %d threads -> 4 threads after Block #%d\n",
                    initial_threads, drop_after_block);
    }
    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("  %-5s | %-4s | %-4s | %-12s | %-12s | %-8s | %-10s | %-4s | %-22s\n",
                "Blk#", "Diff", "Zero", "Nonce", "Hashes", "Time(s)", "MH/s", "Thrd", "Block Hash Prefix");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    MiniBlockchain chain(cfg);
    const std::uint32_t base_ts = 1765200000u;

    const Block& genesis = chain.initialize_genesis(base_ts);
    std::printf("  #%-4u | %4u | %4u | %12llu | %12llu | %8.4f | %10.2f | %4d | %s...\n",
                genesis.index,
                genesis.header.difficulty_bits,
                count_leading_zero_bits(genesis.block_hash),
                static_cast<unsigned long long>(genesis.header.nonce),
                static_cast<unsigned long long>(genesis.hashes_tried),
                genesis.mining_time_sec,
                genesis.hashrate_mhs,
                genesis.threads_used,
                hash_to_hex(genesis.block_hash).substr(0, 20).c_str());

    std::size_t printed_adjustments = 0;

    for (std::uint32_t b = 1; b <= num_blocks; ++b) {
        if (simulate_hashdrop && static_cast<int>(b) == drop_after_block + 1) {
            const int reduced_threads = (initial_threads > 4) ? 4 : 1;
            chain.mutable_config().miner_config.num_threads = reduced_threads;
            std::printf("  >>> [NETWORK EVENT] Miner exodus simulated: active threads dropped %d -> %d! <<<\n",
                        initial_threads, reduced_threads);
        }

        const std::uint32_t ts = base_ts + b * 2u;
        auto txs = make_sample_transactions(b, ts);
        const Block& mined = chain.mine_next_block(std::move(txs), "omp_avx2_miner_pool", ts);

        std::printf("  #%-4u | %4u | %4u | %12llu | %12llu | %8.4f | %10.2f | %4d | %s...\n",
                    mined.index,
                    mined.header.difficulty_bits,
                    count_leading_zero_bits(mined.block_hash),
                    static_cast<unsigned long long>(mined.header.nonce),
                    static_cast<unsigned long long>(mined.hashes_tried),
                    mined.mining_time_sec,
                    mined.hashrate_mhs,
                    mined.threads_used,
                    hash_to_hex(mined.block_hash).substr(0, 20).c_str());

        if (chain.adjustments().size() > printed_adjustments) {
            const auto& adj = chain.adjustments().back();
            printed_adjustments = chain.adjustments().size();
            std::printf("  --> [EPOCH RETARGET @ Block #%u] AvgTime = %.4fs (Target = %.2fs) | Difficulty: %u -> %u [%s]\n",
                        adj.after_block_index,
                        adj.epoch_avg_time_sec,
                        adj.target_time_sec,
                        adj.old_difficulty,
                        adj.new_difficulty,
                        adj.action.c_str());
        }
    }

    std::printf("----------------------------------------------------------------------------------------------------\n");

    // 1. Verify full blockchain integrity
    std::string err;
    const bool valid_initial = chain.verify_chain(&err);
    std::printf("  [VERIFY 1] Full Chain Cryptographic Audit (%zu blocks): %s\n",
                chain.blocks().size(), valid_initial ? "PASSED (100% VALID)" : err.c_str());
    if (!valid_initial) {
        return 1;
    }

    // 2. Verify O(log N) Merkle Inclusion Proof on Block #1, Transaction #2
    if (chain.blocks().size() > 1 && chain.blocks()[1].transactions.size() > 2) {
        const Block& blk1 = chain.blocks()[1];
        const std::size_t tx_idx = 2;
        const auto proof = build_merkle_proof(blk1.transactions, tx_idx);
        const bool merkle_ok = verify_merkle_proof(blk1.transactions[tx_idx], proof, blk1.header.merkle_root);
        std::printf("  [VERIFY 2] Merkle Inclusion Proof (Block #1, Tx #%zu, %zu proof hashes): %s\n",
                    tx_idx, proof.size(), merkle_ok ? "VERIFIED" : "FAILED");
        if (!merkle_ok) return 1;
    }

    // 3. Simulate Tampering Attack & Detection
    if (chain.blocks().size() > 1 && chain.blocks()[1].transactions.size() > 1) {
        auto& mutable_blocks = chain.mutable_blocks_for_tamper_test();
        const double original_amt = mutable_blocks[1].transactions[1].amount;
        mutable_blocks[1].transactions[1].amount += 999.0; // Malicious ledger edit!

        std::string tamper_err;
        const bool valid_after_tamper = chain.verify_chain(&tamper_err);
        std::printf("  [VERIFY 3] Tamper Attack Simulation (Block #1 Tx #1 +999 coins): %s (%s)\n",
                    (!valid_after_tamper) ? "ATTACK DETECTED & REJECTED" : "UNEXPECTED PASS",
                    tamper_err.c_str());

        // Restore original ledger state and re-verify
        mutable_blocks[1].transactions[1].amount = original_amt;
        if (!chain.verify_chain(&err)) {
            std::printf("  [ERROR] Failed to re-verify after restoring ledger: %s\n", err.c_str());
            return 1;
        }
    }

    if (!csv_path.empty()) {
        const auto parent = std::filesystem::path(csv_path).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        if (chain.export_csv(csv_path)) {
            std::printf("  [EXPORT]   Saved block-by-block telemetry CSV to: %s\n", csv_path.c_str());
        }
    }
    std::printf("====================================================================================================\n");
    return 0;
}
