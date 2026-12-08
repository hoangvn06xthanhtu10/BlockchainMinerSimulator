#pragma once

#include "block_header.hpp"
#include "sha256.hpp"
#include "sha256_simd.hpp"
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace pow_miner {

enum class KernelMode {
    FullScalar,       // 2-block full 80B SHA-256 scalar (Baseline)
    MidstateScalar,   // 1-block Midstate SHA-256 scalar
    MidstateOmpSimd,  // 1-block Midstate + `#pragma omp simd` 8-way SoA
    MidstateAvx2      // 1-block Midstate + Explicit AVX2 (`__m256i`) 8-way
};

enum class PartitionMode {
    Strided,          // Cyclic striding across threads (`tid, tid + P, ...`)
    ChunkedOmpFor     // Contiguous chunking via `#pragma omp for schedule(...)`
};

enum class EarlyStopMode {
    NoEarlyStop,      // Exhaust fixed search space (for sustained throughput/imbalance tests)
    OmpCancel,        // OpenMP 4.0+ `#pragma omp cancel for` (`OMP_CANCELLATION=true`)
    AtomicSeqCst,     // `std::atomic<bool>` with `memory_order_seq_cst`
    AtomicRelaxed     // `std::atomic<bool>` with `memory_order_relaxed`
};

enum class SchedulePolicy {
    Static,           // `schedule(static)` or `schedule(static, chunk)`
    Dynamic,          // `schedule(dynamic, chunk)`
    Guided            // `schedule(guided, chunk)`
};

enum class CounterMode {
    FalseSharingPacked,    // 8-byte adjacent `std::atomic<uint64_t>` counters (8 threads/cache-line!), updated every step
    Aligned64PerStepStore, // `alignas(64)` cache-line isolated counters, updated every step (isolates pure MESI effect)
    Aligned64Batched       // `alignas(64)` cache-line isolated struct + local register batching (production optimal)
};

// ============================================================================
// Cache-Line Aligned Per-Thread Stats (`alignas(64)` = 1 L1/L2 Cache Line)
// ============================================================================
struct alignas(64) AlignedThreadStats {
    std::atomic<std::uint64_t> atomic_hashes{0}; // 8 bytes
    std::uint64_t hashes = 0;                    // 8 bytes
    double        active_sec = 0.0;              // 8 bytes
    std::uint32_t logical_cpu = 0;               // 4 bytes
    std::uint32_t thread_id = 0;                 // 4 bytes
    std::uint8_t  padding[32]{};                 // Pad to exact 64 bytes
};
static_assert(sizeof(AlignedThreadStats) == 64, "AlignedThreadStats must be exactly 64 bytes (1 cache line)");

// Intentionally unaligned 8-byte counter to demonstrate MESI False Sharing
struct PackedCounter8 {
    std::atomic<std::uint64_t> count{0};
};
static_assert(sizeof(PackedCounter8) == 8, "PackedCounter8 must be 8 bytes (8 counters per 64B cache line)");

struct MinerConfig {
    KernelMode     kernel          = KernelMode::MidstateAvx2;
    PartitionMode  partition       = PartitionMode::ChunkedOmpFor;
    EarlyStopMode  early_stop      = EarlyStopMode::AtomicRelaxed;
    SchedulePolicy schedule        = SchedulePolicy::Dynamic;
    CounterMode    counter_mode    = CounterMode::Aligned64Batched;

    int            num_threads     = 0;      // 0 = omp_get_max_threads()
    std::uint64_t  start_nonce     = 0;
    std::uint64_t  max_nonces      = std::numeric_limits<std::uint64_t>::max(); // unbounded PoW by default
    std::uint64_t  window_nonces   = (1ULL << 26); // 64M nonces per OpenMP epoch window when max_nonces is large
    std::uint64_t  chunk_nonces    = 16384;  // Nonces per OpenMP dynamic/guided/static chunk (0 = default static N/P)
    std::uint64_t  check_interval  = 4096;   // Nonces between early-stop flag / cancellation point checks
    bool           double_sha256   = false;  // false = SHA-256(header), true = SHA-256(SHA-256(header))
};

struct ThreadTelemetry {
    int           thread_id   = 0;
    std::uint32_t logical_cpu = 0;
    std::uint64_t hashes      = 0;
    double        active_sec  = 0.0;
};

struct MiningResult {
    bool          found              = false;
    std::uint64_t winning_nonce      = 0;
    Hash256       winning_hash{};
    int           winning_thread     = -1;

    std::uint64_t total_hashes       = 0;
    double        elapsed_sec        = 0.0;
    double        discovery_sec      = 0.0; // Timestamp of first valid PoW discovery
    double        stop_latency_us    = 0.0; // (elapsed_sec - discovery_sec) * 1e6
    std::uint64_t overshoot_hashes   = 0;   // Extra hashes computed after discovery across threads
    double        hashrate_mhs       = 0.0; // (total_hashes / elapsed_sec) / 1e6
    double        load_imbalance     = 1.0; // max(thread_active_sec) / mean(thread_active_sec)

    std::vector<ThreadTelemetry> per_thread;
};

// Execute Proof-of-Work mining with full OpenMP & SIMD configuration
MiningResult mine_block(
    const BlockHeader80& header,
    const Target256& target,
    const MinerConfig& config);

// Convenience overload deriving Target256 from `header.difficulty_bits`
MiningResult mine_block(
    const BlockHeader80& header,
    const MinerConfig& config);

// Human-readable enum names for CSV reports and CLI output
const char* kernel_mode_name(KernelMode m) noexcept;
const char* partition_mode_name(PartitionMode m) noexcept;
const char* early_stop_mode_name(EarlyStopMode m) noexcept;
const char* schedule_policy_name(SchedulePolicy s) noexcept;
const char* counter_mode_name(CounterMode c) noexcept;

} // namespace pow_miner
