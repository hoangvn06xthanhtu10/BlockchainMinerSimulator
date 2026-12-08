#include "blockchain.hpp"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace pow_miner {

namespace {

Hash256 hash_merkle_pair(const Hash256& left, const Hash256& right) noexcept {
    std::uint8_t buf[64];
    std::memcpy(buf, left.data(), 32);
    std::memcpy(buf + 32, right.data(), 32);
    return sha256_bytes(buf, 64);
}

} // namespace

std::string Transaction::serialize_canonical() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(8)
        << sender << "->" << receiver
        << "|amt=" << amount
        << "|fee=" << fee
        << "|ts=" << timestamp
        << "|memo=" << memo;
    return oss.str();
}

Hash256 Transaction::compute_hash() const noexcept {
    const std::string s = serialize_canonical();
    return sha256_string(s);
}

Hash256 compute_merkle_root(const std::vector<Transaction>& transactions) {
    if (transactions.empty()) {
        return sha256_string("");
    }

    std::vector<Hash256> level;
    level.reserve(transactions.size());
    for (const auto& tx : transactions) {
        level.push_back(tx.compute_hash());
    }

    while (level.size() > 1) {
        if ((level.size() & 1ULL) != 0ULL) {
            level.push_back(level.back()); // Duplicate trailing odd hash (Bitcoin rule)
        }
        std::vector<Hash256> next_level;
        next_level.reserve(level.size() / 2);
        for (std::size_t i = 0; i < level.size(); i += 2) {
            next_level.push_back(hash_merkle_pair(level[i], level[i + 1]));
        }
        level = std::move(next_level);
    }

    return level.front();
}

std::vector<MerkleProofStep> build_merkle_proof(
    const std::vector<Transaction>& transactions,
    std::size_t tx_index)
{
    if (tx_index >= transactions.size()) {
        throw std::out_of_range("tx_index out of range for Merkle proof");
    }

    std::vector<MerkleProofStep> proof;
    if (transactions.size() <= 1) {
        return proof;
    }

    std::vector<Hash256> level;
    level.reserve(transactions.size());
    for (const auto& tx : transactions) {
        level.push_back(tx.compute_hash());
    }

    std::size_t idx = tx_index;
    while (level.size() > 1) {
        if ((level.size() & 1ULL) != 0ULL) {
            level.push_back(level.back());
        }
        const bool is_right_node = ((idx & 1ULL) != 0ULL);
        const std::size_t sibling_idx = is_right_node ? (idx - 1) : (idx + 1);
        proof.push_back(MerkleProofStep{level[sibling_idx], is_right_node});

        std::vector<Hash256> next_level;
        next_level.reserve(level.size() / 2);
        for (std::size_t i = 0; i < level.size(); i += 2) {
            next_level.push_back(hash_merkle_pair(level[i], level[i + 1]));
        }
        level = std::move(next_level);
        idx /= 2;
    }

    return proof;
}

bool verify_merkle_proof(
    const Transaction& tx,
    const std::vector<MerkleProofStep>& proof,
    const Hash256& expected_merkle_root) noexcept
{
    Hash256 cur = tx.compute_hash();
    for (const auto& step : proof) {
        if (step.sibling_is_left) {
            cur = hash_merkle_pair(step.sibling_hash, cur);
        } else {
            cur = hash_merkle_pair(cur, step.sibling_hash);
        }
    }
    return cur == expected_merkle_root;
}

MiniBlockchain::MiniBlockchain(const ChainConfig& config)
    : config_(config), current_difficulty_(config.initial_difficulty) {}

const Block& MiniBlockchain::initialize_genesis(std::uint32_t genesis_timestamp) {
    chain_.clear();
    adjustments_.clear();
    current_difficulty_ = config_.initial_difficulty;

    Block genesis{};
    genesis.index = 0;
    genesis.transactions.push_back(Transaction{
        "COINBASE",
        "genesis_vault",
        config_.block_reward,
        0.0,
        genesis_timestamp,
        "Genesis Block - OpenMP + AVX2 PoW Mini-Blockchain"
    });

    genesis.header.version = 1;
    genesis.header.difficulty_bits = current_difficulty_;
    genesis.header.prev_hash.fill(0);
    genesis.header.merkle_root = compute_merkle_root(genesis.transactions);
    genesis.header.timestamp = genesis_timestamp;
    genesis.header.nonce = 0;

    const MiningResult res = mine_block(genesis.header, config_.miner_config);
    if (!res.found) {
        throw std::runtime_error("Failed to mine Genesis block within nonce search space");
    }

    genesis.header.nonce = res.winning_nonce;
    genesis.block_hash = res.winning_hash;
    genesis.mining_time_sec = res.elapsed_sec;
    genesis.hashrate_mhs = res.hashrate_mhs;
    genesis.hashes_tried = res.total_hashes;
    genesis.winning_thread = res.winning_thread;
    genesis.threads_used = static_cast<int>(res.per_thread.size());

    chain_.push_back(std::move(genesis));
    return chain_.back();
}

const Block& MiniBlockchain::mine_next_block(
    std::vector<Transaction> transactions,
    const std::string& miner_address,
    std::uint32_t timestamp_override)
{
    if (chain_.empty()) {
        initialize_genesis();
    }

    const Block& prev = chain_.back();
    const std::uint32_t ts = (timestamp_override != 0)
        ? timestamp_override
        : static_cast<std::uint32_t>(std::max<std::uint64_t>(
              prev.header.timestamp + 1ULL,
              static_cast<std::uint64_t>(std::time(nullptr))));

    double total_fees = 0.0;
    for (const auto& tx : transactions) {
        total_fees += tx.fee;
    }

    // Prepend Coinbase reward transaction
    Transaction coinbase{
        "COINBASE",
        miner_address,
        config_.block_reward + total_fees,
        0.0,
        ts,
        "Block #" + std::to_string(prev.index + 1) + " PoW Reward"
    };
    transactions.insert(transactions.begin(), std::move(coinbase));

    Block blk{};
    blk.index = prev.index + 1;
    blk.transactions = std::move(transactions);
    blk.header.version = 1;
    blk.header.difficulty_bits = current_difficulty_;
    blk.header.prev_hash = prev.block_hash;
    blk.header.merkle_root = compute_merkle_root(blk.transactions);
    blk.header.timestamp = ts;
    blk.header.nonce = 0;

    const MiningResult res = mine_block(blk.header, config_.miner_config);
    if (!res.found) {
        throw std::runtime_error("Failed to mine block #" + std::to_string(blk.index));
    }

    blk.header.nonce = res.winning_nonce;
    blk.block_hash = res.winning_hash;
    blk.mining_time_sec = res.elapsed_sec;
    blk.hashrate_mhs = res.hashrate_mhs;
    blk.hashes_tried = res.total_hashes;
    blk.winning_thread = res.winning_thread;
    blk.threads_used = static_cast<int>(res.per_thread.size());

    chain_.push_back(std::move(blk));
    maybe_adjust_difficulty();
    return chain_.back();
}

void MiniBlockchain::maybe_adjust_difficulty() {
    if (config_.adjustment_interval == 0 || chain_.size() <= 1) {
        return;
    }
    // Count non-genesis mined blocks: adjust after blocks 5, 10, 15, 20...
    const std::uint32_t latest_index = chain_.back().index;
    if (latest_index % config_.adjustment_interval != 0) {
        return;
    }

    const std::size_t interval = static_cast<std::size_t>(config_.adjustment_interval);
    if (chain_.size() < interval + 1) {
        return;
    }

    double sum_sec = 0.0;
    for (std::size_t i = chain_.size() - interval; i < chain_.size(); ++i) {
        sum_sec += chain_[i].mining_time_sec;
    }
    const double avg_sec = sum_sec / static_cast<double>(interval);
    const double target_sec = config_.target_block_time_sec;

    const std::uint16_t old_diff = current_difficulty_;
    std::uint16_t new_diff = old_diff;
    std::string action = "HOLD";

    // Logarithmic feedback controller: each +1 bit doubles expected PoW time (2^delta_d)
    const double safe_avg = (std::max)(avg_sec, 1.0e-5);
    if (safe_avg < 0.72 * target_sec) {
        const double raw_delta = std::log2(target_sec / safe_avg);
        const int step = std::clamp(
            static_cast<int>(std::llround(raw_delta)),
            1,
            static_cast<int>(config_.max_step_bits));
        new_diff = static_cast<std::uint16_t>(
            (std::min)(static_cast<int>(config_.max_difficulty), static_cast<int>(old_diff) + step));
        action = "INCREASE (+" + std::to_string(new_diff - old_diff) + " bits)";
    } else if (safe_avg > 1.38 * target_sec) {
        const double raw_delta = std::log2(safe_avg / target_sec);
        const int step = std::clamp(
            static_cast<int>(std::llround(raw_delta)),
            1,
            static_cast<int>(config_.max_step_bits));
        new_diff = static_cast<std::uint16_t>(
            (std::max)(static_cast<int>(config_.min_difficulty), static_cast<int>(old_diff) - step));
        action = "DECREASE (-" + std::to_string(old_diff - new_diff) + " bits)";
    }

    current_difficulty_ = new_diff;
    adjustments_.push_back(DifficultyAdjustmentEvent{
        latest_index,
        avg_sec,
        target_sec,
        old_diff,
        new_diff,
        action
    });
}

bool MiniBlockchain::verify_chain(std::string* out_error_reason) const {
    if (chain_.empty()) {
        if (out_error_reason) *out_error_reason = "Blockchain is empty";
        return false;
    }

    Hash256 zero_hash{};
    zero_hash.fill(0);

    for (std::size_t i = 0; i < chain_.size(); ++i) {
        const Block& blk = chain_[i];

        if (blk.index != static_cast<std::uint32_t>(i)) {
            if (out_error_reason) *out_error_reason = "Invalid block index at height " + std::to_string(i);
            return false;
        }

        // 1. Verify Previous Hash Link
        if (i == 0) {
            if (blk.header.prev_hash != zero_hash) {
                if (out_error_reason) *out_error_reason = "Genesis block prev_hash is non-zero";
                return false;
            }
        } else {
            if (blk.header.prev_hash != chain_[i - 1].block_hash) {
                if (out_error_reason) {
                    *out_error_reason = "Broken prev_hash link at Block #" + std::to_string(i);
                }
                return false;
            }
        }

        // 2. Verify Merkle Root matches transactions
        const Hash256 expected_merkle = compute_merkle_root(blk.transactions);
        if (blk.header.merkle_root != expected_merkle) {
            if (out_error_reason) {
                *out_error_reason = "Merkle root mismatch (tampered transactions!) at Block #" + std::to_string(i);
            }
            return false;
        }

        // 3. Recompute 80-byte Block Header PoW SHA-256 hash
        const Hash256 recomputed_hash = sha256_header_full(
            blk.header, blk.header.nonce, config_.miner_config.double_sha256);
        if (recomputed_hash != blk.block_hash) {
            if (out_error_reason) {
                *out_error_reason = "Stored block_hash does not match 80B header SHA-256 at Block #" + std::to_string(i);
            }
            return false;
        }

        // 4. Verify PoW Target (`hash <= target`)
        const Target256 target = Target256::from_difficulty_bits(blk.header.difficulty_bits);
        if (!target.is_met_by_hash(recomputed_hash)) {
            if (out_error_reason) {
                *out_error_reason = "Proof-of-Work target not satisfied at Block #" + std::to_string(i);
            }
            return false;
        }
    }

    return true;
}

bool MiniBlockchain::export_csv(const std::string& csv_path) const {
    std::ofstream ofs(csv_path);
    if (!ofs) {
        return false;
    }

    ofs << "block_index,timestamp,tx_count,difficulty_bits,leading_zeros,nonce,hashes_tried,"
           "mining_time_sec,hashrate_mhs,threads_used,winning_thread,prev_hash,merkle_root,block_hash\n";

    for (const auto& blk : chain_) {
        ofs << blk.index << ","
            << blk.header.timestamp << ","
            << blk.transactions.size() << ","
            << blk.header.difficulty_bits << ","
            << count_leading_zero_bits(blk.block_hash) << ","
            << blk.header.nonce << ","
            << blk.hashes_tried << ","
            << std::fixed << std::setprecision(6) << blk.mining_time_sec << ","
            << std::fixed << std::setprecision(3) << blk.hashrate_mhs << ","
            << blk.threads_used << ","
            << blk.winning_thread << ","
            << hash_to_hex(blk.header.prev_hash) << ","
            << hash_to_hex(blk.header.merkle_root) << ","
            << hash_to_hex(blk.block_hash) << "\n";
    }
    return true;
}

} // namespace pow_miner
