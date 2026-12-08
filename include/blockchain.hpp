#pragma once

#include "block_header.hpp"
#include "miner.hpp"
#include "sha256.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace pow_miner {

struct Transaction {
    std::string   sender;
    std::string   receiver;
    double        amount = 0.0;
    double        fee = 0.0;
    std::uint32_t timestamp = 0;
    std::string   memo;

    Hash256 compute_hash() const noexcept;
    std::string serialize_canonical() const;
};

struct MerkleProofStep {
    Hash256 sibling_hash{};
    bool    sibling_is_left = false; // true if sibling is concatenated on the left: H(sibling || cur)
};

// Compute Bitcoin-style binary Merkle root (odd leaf duplicated at each level)
Hash256 compute_merkle_root(const std::vector<Transaction>& transactions);

// Build and verify O(log N) Merkle inclusion proof for `tx_index`
std::vector<MerkleProofStep> build_merkle_proof(
    const std::vector<Transaction>& transactions,
    std::size_t tx_index);

bool verify_merkle_proof(
    const Transaction& tx,
    const std::vector<MerkleProofStep>& proof,
    const Hash256& expected_merkle_root) noexcept;

struct Block {
    std::uint32_t            index = 0;
    BlockHeader80            header{};
    std::vector<Transaction> transactions;
    Hash256                  block_hash{};

    // Mining telemetry recorded when block was mined
    double        mining_time_sec = 0.0;
    double        hashrate_mhs    = 0.0;
    std::uint64_t hashes_tried    = 0;
    int           winning_thread  = -1;
    int           threads_used    = 1;
};

struct DifficultyAdjustmentEvent {
    std::uint32_t after_block_index = 0;
    double        epoch_avg_time_sec = 0.0;
    double        target_time_sec = 0.0;
    std::uint16_t old_difficulty = 0;
    std::uint16_t new_difficulty = 0;
    std::string   action;
};

struct ChainConfig {
    std::uint16_t initial_difficulty     = 23;
    std::uint16_t min_difficulty         = 8;
    std::uint16_t max_difficulty         = 36;
    std::uint16_t max_step_bits          = 3;    // Maximum +/- bit jump per adjustment epoch
    std::uint32_t adjustment_interval    = 5;    // Adjust every 5 mined blocks
    double        target_block_time_sec  = 2.0;  // Target average mining duration (seconds/block)
    double        block_reward           = 50.0; // Coinbase reward
    MinerConfig   miner_config{};
};

class MiniBlockchain {
public:
    explicit MiniBlockchain(const ChainConfig& config);

    // Create and mine Genesis block (Block #0)
    const Block& initialize_genesis(std::uint32_t genesis_timestamp = 1735689600u);

    // Mine and append next block containing `transactions` (+ automatic Coinbase tx)
    const Block& mine_next_block(
        std::vector<Transaction> transactions,
        const std::string& miner_address,
        std::uint32_t timestamp_override = 0);

    // Validate entire chain (Genesis, prev_hash links, Merkle roots, PoW hashes & targets)
    bool verify_chain(std::string* out_error_reason = nullptr) const;

    // Accessors
    const std::vector<Block>& blocks() const noexcept { return chain_; }
    std::vector<Block>& mutable_blocks_for_tamper_test() noexcept { return chain_; }
    const std::vector<DifficultyAdjustmentEvent>& adjustments() const noexcept { return adjustments_; }
    std::uint16_t current_difficulty() const noexcept { return current_difficulty_; }
    ChainConfig& mutable_config() noexcept { return config_; }
    const ChainConfig& config() const noexcept { return config_; }

    // Export full block-by-block telemetry to CSV for visualization
    bool export_csv(const std::string& csv_path) const;

private:
    void maybe_adjust_difficulty();

    ChainConfig                            config_;
    std::uint16_t                          current_difficulty_;
    std::vector<Block>                     chain_;
    std::vector<DifficultyAdjustmentEvent> adjustments_;
};

} // namespace pow_miner
