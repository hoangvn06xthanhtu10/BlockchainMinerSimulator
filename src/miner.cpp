#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

#include "miner.hpp"
#include "omp_cancel_compat.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <omp.h>

namespace pow_miner {

namespace {

inline std::uint32_t current_logical_cpu() noexcept {
#ifdef _WIN32
    return static_cast<std::uint32_t>(GetCurrentProcessorNumber());
#elif defined(__linux__)
    int cpu = sched_getcpu();
    return cpu >= 0 ? static_cast<std::uint32_t>(cpu) : 0u;
#else
    return 0u;
#endif
}

template <KernelMode K>
constexpr std::uint64_t kernel_step_width() noexcept {
    if constexpr (K == KernelMode::MidstateOmpSimd || K == KernelMode::MidstateAvx2) {
        return 8ULL;
    } else {
        return 1ULL;
    }
}

// Execute a single step (1 nonce for Scalar, 8 nonces for SIMD)
template <KernelMode K, bool ContiguousLanes>
inline bool execute_single_step(
    const BlockHeader80& header,
    const Sha256Midstate& midstate,
    const Target256& target,
    bool double_sha256,
    std::uint64_t base_nonce,
    std::uint64_t lane_stride,
    std::uint64_t& out_winning_nonce,
    Hash256& out_winning_hash) noexcept
{
    if constexpr (K == KernelMode::FullScalar) {
        std::uint32_t words[8];
        sha256_header_full_words(header, base_nonce, double_sha256, words);
        if (target.is_met_by_words(words)) {
            out_winning_nonce = base_nonce;
            out_winning_hash = words_to_hash(words);
            return true;
        }
        return false;
    } else if constexpr (K == KernelMode::MidstateScalar) {
        std::uint32_t words[8];
        sha256_header_midstate_words(midstate, base_nonce, double_sha256, words);
        if (target.is_met_by_words(words)) {
            out_winning_nonce = base_nonce;
            out_winning_hash = words_to_hash(words);
            return true;
        }
        return false;
    } else if constexpr (K == KernelMode::MidstateOmpSimd) {
        std::uint64_t nonces[8];
        if constexpr (ContiguousLanes) {
            for (int l = 0; l < 8; ++l) nonces[l] = base_nonce + static_cast<std::uint64_t>(l);
        } else {
            for (int l = 0; l < 8; ++l) nonces[l] = base_nonce + static_cast<std::uint64_t>(l) * lane_stride;
        }
        int win_lane = -1;
        Hash256 win_hash{};
        const std::uint32_t mask = sha256_midstate_omp_simd_8way(
            midstate, nonces, target, double_sha256, &win_lane, &win_hash, nullptr);
        if (mask != 0u && win_lane >= 0) {
            out_winning_nonce = nonces[win_lane];
            out_winning_hash = win_hash;
            return true;
        }
        return false;
    } else { // KernelMode::MidstateAvx2
        int win_lane = -1;
        Hash256 win_hash{};
        std::uint32_t mask = 0u;
        if constexpr (ContiguousLanes) {
            mask = sha256_midstate_avx2_8way_contiguous(
                midstate, base_nonce, target, double_sha256, &win_lane, &win_hash, nullptr);
            if (mask != 0u && win_lane >= 0) {
                out_winning_nonce = base_nonce + static_cast<std::uint64_t>(win_lane);
                out_winning_hash = win_hash;
                return true;
            }
        } else {
            std::uint64_t nonces[8];
            for (int l = 0; l < 8; ++l) nonces[l] = base_nonce + static_cast<std::uint64_t>(l) * lane_stride;
            mask = sha256_midstate_avx2_8way_arbitrary(
                midstate, nonces, target, double_sha256, &win_lane, &win_hash, nullptr);
            if (mask != 0u && win_lane >= 0) {
                out_winning_nonce = nonces[win_lane];
                out_winning_hash = win_hash;
                return true;
            }
        }
        return false;
    }
}

template <CounterMode CM>
inline void update_step_counter(
    int tid,
    std::uint64_t step_hashes,
    std::uint64_t& local_accum,
    PackedCounter8* packed_counters,
    AlignedThreadStats* aligned_stats) noexcept
{
    local_accum += step_hashes;
    if constexpr (CM == CounterMode::FalseSharingPacked) {
        // Store to 8-byte adjacent counters -> 8 threads share a single 64B cache line!
        packed_counters[tid].count.store(local_accum, std::memory_order_relaxed);
    } else if constexpr (CM == CounterMode::Aligned64PerStepStore) {
        // Identical x86-64 MOV store instruction, but isolated on 64B-aligned cache line!
        aligned_stats[tid].atomic_hashes.store(local_accum, std::memory_order_relaxed);
    } else {
        // Aligned64Batched: accumulate purely in CPU register during inner loop
        (void)tid;
        (void)packed_counters;
        (void)aligned_stats;
    }
}

struct SharedSearchContext {
    std::atomic<bool>          found_flag{false};
    std::atomic<std::int64_t>  first_discovery_ns{-1};
    bool                       winner_recorded = false;
    std::uint64_t              best_nonce = std::numeric_limits<std::uint64_t>::max();
    Hash256                    best_hash{};
    int                        best_thread = -1;
    std::chrono::steady_clock::time_point t_start;
};

inline void record_candidate_solution(
    SharedSearchContext& ctx,
    EarlyStopMode stop_mode,
    int tid,
    std::uint64_t cand_nonce,
    const Hash256& cand_hash) noexcept
{
    const auto now = std::chrono::steady_clock::now();
    const std::int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - ctx.t_start).count();
    std::int64_t expected = -1;
    ctx.first_discovery_ns.compare_exchange_strong(expected, ns, std::memory_order_relaxed);

    #pragma omp critical(pow_winner_update)
    {
        if (!ctx.winner_recorded || cand_nonce < ctx.best_nonce) {
            ctx.winner_recorded = true;
            ctx.best_nonce = cand_nonce;
            ctx.best_hash = cand_hash;
            ctx.best_thread = tid;
        }
    }

    if (stop_mode == EarlyStopMode::AtomicSeqCst) {
        ctx.found_flag.store(true, std::memory_order_seq_cst);
    } else if (stop_mode != EarlyStopMode::NoEarlyStop) {
        ctx.found_flag.store(true, std::memory_order_relaxed);
    }
}

// ============================================================================
// Templated Inner Mining Engine (Eliminates Runtime Branching in Hot Loop)
// ============================================================================
template <KernelMode K, CounterMode CM>
void run_mining_engine(
    const BlockHeader80& header,
    const Sha256Midstate& midstate,
    const Target256& target,
    const MinerConfig& cfg,
    int num_threads,
    SharedSearchContext& ctx,
    std::vector<PackedCounter8>& packed_counters,
    std::vector<AlignedThreadStats>& aligned_stats)
{
    constexpr std::uint64_t STEP = kernel_step_width<K>();
    const bool double_sha = cfg.double_sha256;
    const std::uint64_t check_nonces = std::max<std::uint64_t>(STEP, cfg.check_interval);

    // ------------------------------------------------------------------------
    // Mode 1: Cyclic Striding (`tid` processes blocks separated by `P * STEP`)
    // ------------------------------------------------------------------------
    if (cfg.partition == PartitionMode::Strided) {
        const std::uint64_t batch_steps = std::max<std::uint64_t>(1ULL, check_nonces / STEP);
        const std::uint64_t thread_stride = static_cast<std::uint64_t>(num_threads) * STEP;

        #pragma omp parallel num_threads(num_threads)
        {
            const int tid = omp_get_thread_num();
            const auto t_thread_begin = std::chrono::steady_clock::now();
            aligned_stats[tid].thread_id = static_cast<std::uint32_t>(tid);
            aligned_stats[tid].logical_cpu = current_logical_cpu();

            std::uint64_t local_hashes = 0;
            std::uint64_t offset = static_cast<std::uint64_t>(tid) * STEP;

            while (offset < cfg.max_nonces) {
                if (cfg.early_stop == EarlyStopMode::AtomicSeqCst) {
                    if (ctx.found_flag.load(std::memory_order_seq_cst)) break;
                } else if (cfg.early_stop == EarlyStopMode::AtomicRelaxed ||
                           cfg.early_stop == EarlyStopMode::OmpCancel) {
                    if (ctx.found_flag.load(std::memory_order_relaxed)) break;
                }

                // Run one uninterrupted batch of `batch_steps` before polling flag again
                bool hit_in_batch = false;
                for (std::uint64_t s = 0; s < batch_steps && offset < cfg.max_nonces; ++s, offset += thread_stride) {
                    if (cfg.max_nonces - offset < STEP) {
                        break;
                    }
                    const std::uint64_t nonce = cfg.start_nonce + offset;
                    std::uint64_t cand_nonce = 0;
                    Hash256 cand_hash{};

                    if (execute_single_step<K, true>(
                            header, midstate, target, double_sha,
                            nonce, 1ULL, cand_nonce, cand_hash))
                    {
                        record_candidate_solution(ctx, cfg.early_stop, tid, cand_nonce, cand_hash);
                        hit_in_batch = true;
                    }

                    update_step_counter<CM>(tid, STEP, local_hashes, packed_counters.data(), aligned_stats.data());
                    if (hit_in_batch && cfg.early_stop != EarlyStopMode::NoEarlyStop) {
                        offset += thread_stride;
                        break;
                    }
                }

                if constexpr (CM == CounterMode::Aligned64Batched) {
                    aligned_stats[tid].hashes = local_hashes;
                }
                if (hit_in_batch && cfg.early_stop != EarlyStopMode::NoEarlyStop) {
                    break;
                }
            }

            aligned_stats[tid].hashes = local_hashes;
            const auto t_thread_end = std::chrono::steady_clock::now();
            aligned_stats[tid].active_sec =
                std::chrono::duration<double>(t_thread_end - t_thread_begin).count();
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Mode 2: Chunked `#pragma omp for` (Static / Dynamic / Guided + Cancel/Atomic)
    // ------------------------------------------------------------------------
    const std::uint64_t effective_window = std::min<std::uint64_t>(
        cfg.max_nonces,
        cfg.window_nonces > 0 ? cfg.window_nonces : (1ULL << 26));

    // Determine unit size per OpenMP loop iteration so BOTH `chunk_nonces` AND
    // `check_interval` are respected accurately.
    std::uint64_t unit_nonces = STEP * 64ULL;
    if (cfg.early_stop != EarlyStopMode::NoEarlyStop) {
        unit_nonces = check_nonces;
    }
    if (cfg.chunk_nonces > 0 && cfg.chunk_nonces < unit_nonces) {
        unit_nonces = std::max<std::uint64_t>(STEP, (cfg.chunk_nonces / STEP) * STEP);
    }
    unit_nonces = std::max<std::uint64_t>(STEP, (unit_nonces / STEP) * STEP);

    const std::uint64_t steps_per_unit = unit_nonces / STEP;
    const std::uint64_t units_per_check = std::max<std::uint64_t>(1ULL, check_nonces / unit_nonces);

    // Configure OpenMP runtime schedule when needed
    const bool use_pure_static =
        (cfg.early_stop != EarlyStopMode::OmpCancel) &&
        (cfg.schedule == SchedulePolicy::Static) &&
        (cfg.chunk_nonces == 0);

    if (!use_pure_static) {
        omp_sched_t kind = omp_sched_dynamic;
        if (cfg.schedule == SchedulePolicy::Static) kind = omp_sched_static;
        else if (cfg.schedule == SchedulePolicy::Dynamic) kind = omp_sched_dynamic;
        else if (cfg.schedule == SchedulePolicy::Guided) kind = omp_sched_guided;

        int omp_chunk = 0;
        if (cfg.chunk_nonces > 0) {
            omp_chunk = static_cast<int>(std::max<std::uint64_t>(1ULL, cfg.chunk_nonces / unit_nonces));
        } else if (cfg.schedule != SchedulePolicy::Static) {
            omp_chunk = 1;
        }
        omp_set_schedule(kind, omp_chunk);
    }

    std::uint64_t consumed_nonces = 0;
    while (consumed_nonces < cfg.max_nonces) {
        const std::uint64_t rem = cfg.max_nonces - consumed_nonces;
        const std::uint64_t cur_win = ( std::min )(rem, effective_window);
        const std::int64_t num_units = static_cast<std::int64_t>(cur_win / unit_nonces);
        if (num_units <= 0) {
            break;
        }
        const std::uint64_t win_base_nonce = cfg.start_nonce + consumed_nonces;

        if (cfg.early_stop == EarlyStopMode::OmpCancel) {
            // ----------------------------------------------------------------
            // OpenMP 4.0+ Loop Cancellation (`#pragma omp cancel for`)
            // ----------------------------------------------------------------
            #pragma omp parallel num_threads(num_threads)
            {
                OMP_INIT_CANCEL_CTX();
                const int tid = omp_get_thread_num();
                const auto t_thread_begin = std::chrono::steady_clock::now();
                aligned_stats[tid].thread_id = static_cast<std::uint32_t>(tid);
                aligned_stats[tid].logical_cpu = current_logical_cpu();

                std::uint64_t local_hashes = aligned_stats[tid].hashes;
                std::uint64_t units_since_check = 0;

                #pragma omp for schedule(runtime)
                for (std::int64_t u = 0; u < num_units; ++u) {
                    if (++units_since_check >= units_per_check) {
                        units_since_check = 0;
                        OMP_CHECK_CANCEL_POINT_FOR();
                    }

                    const std::uint64_t unit_start = win_base_nonce + static_cast<std::uint64_t>(u) * unit_nonces;
                    bool local_hit = false;

                    for (std::uint64_t s = 0; s < steps_per_unit; ++s) {
                        const std::uint64_t nonce = unit_start + s * STEP;
                        std::uint64_t cand_nonce = 0;
                        Hash256 cand_hash{};
                        if (execute_single_step<K, true>(
                                header, midstate, target, double_sha,
                                nonce, 1ULL, cand_nonce, cand_hash))
                        {
                            record_candidate_solution(ctx, cfg.early_stop, tid, cand_nonce, cand_hash);
                            local_hit = true;
                        }
                        update_step_counter<CM>(tid, STEP, local_hashes, packed_counters.data(), aligned_stats.data());
                        if (local_hit) break;
                    }

                    if constexpr (CM == CounterMode::Aligned64Batched) {
                        aligned_stats[tid].hashes = local_hashes;
                    }

                    if (local_hit) {
                        OMP_TRIGGER_CANCEL_FOR();
                    }
                }

                aligned_stats[tid].hashes = local_hashes;
                const auto t_thread_end = std::chrono::steady_clock::now();
                aligned_stats[tid].active_sec +=
                    std::chrono::duration<double>(t_thread_end - t_thread_begin).count();
            }
        } else if (use_pure_static) {
            // ----------------------------------------------------------------
            // Compile-time `schedule(static)` (zero dynamic dispatch locks)
            // ----------------------------------------------------------------
            #pragma omp parallel num_threads(num_threads)
            {
                const int tid = omp_get_thread_num();
                const auto t_thread_begin = std::chrono::steady_clock::now();
                aligned_stats[tid].thread_id = static_cast<std::uint32_t>(tid);
                aligned_stats[tid].logical_cpu = current_logical_cpu();

                std::uint64_t local_hashes = aligned_stats[tid].hashes;
                std::uint64_t units_since_check = 0;
                bool stopped = false;

                #pragma omp for schedule(static)
                for (std::int64_t u = 0; u < num_units; ++u) {
                    if (stopped) continue;
                    if (cfg.early_stop != EarlyStopMode::NoEarlyStop && ++units_since_check >= units_per_check) {
                        units_since_check = 0;
                        const bool is_found = (cfg.early_stop == EarlyStopMode::AtomicSeqCst)
                            ? ctx.found_flag.load(std::memory_order_seq_cst)
                            : ctx.found_flag.load(std::memory_order_relaxed);
                        if (is_found) {
                            stopped = true;
                            continue;
                        }
                    }

                    const std::uint64_t unit_start = win_base_nonce + static_cast<std::uint64_t>(u) * unit_nonces;
                    for (std::uint64_t s = 0; s < steps_per_unit; ++s) {
                        const std::uint64_t nonce = unit_start + s * STEP;
                        std::uint64_t cand_nonce = 0;
                        Hash256 cand_hash{};
                        if (execute_single_step<K, true>(
                                header, midstate, target, double_sha,
                                nonce, 1ULL, cand_nonce, cand_hash))
                        {
                            record_candidate_solution(ctx, cfg.early_stop, tid, cand_nonce, cand_hash);
                            if (cfg.early_stop != EarlyStopMode::NoEarlyStop) {
                                update_step_counter<CM>(tid, STEP, local_hashes, packed_counters.data(), aligned_stats.data());
                                stopped = true;
                                break;
                            }
                        }
                        update_step_counter<CM>(tid, STEP, local_hashes, packed_counters.data(), aligned_stats.data());
                    }

                    if constexpr (CM == CounterMode::Aligned64Batched) {
                        aligned_stats[tid].hashes = local_hashes;
                    }
                }

                aligned_stats[tid].hashes = local_hashes;
                const auto t_thread_end = std::chrono::steady_clock::now();
                aligned_stats[tid].active_sec +=
                    std::chrono::duration<double>(t_thread_end - t_thread_begin).count();
            }
        } else {
            // ----------------------------------------------------------------
            // `schedule(runtime)` (Dynamic / Guided / Static-Chunked) + Atomic
            // ----------------------------------------------------------------
            #pragma omp parallel num_threads(num_threads)
            {
                const int tid = omp_get_thread_num();
                const auto t_thread_begin = std::chrono::steady_clock::now();
                aligned_stats[tid].thread_id = static_cast<std::uint32_t>(tid);
                aligned_stats[tid].logical_cpu = current_logical_cpu();

                std::uint64_t local_hashes = aligned_stats[tid].hashes;
                std::uint64_t units_since_check = 0;
                bool stopped = false;

                #pragma omp for schedule(runtime)
                for (std::int64_t u = 0; u < num_units; ++u) {
                    if (stopped) continue;
                    if (cfg.early_stop != EarlyStopMode::NoEarlyStop && ++units_since_check >= units_per_check) {
                        units_since_check = 0;
                        const bool is_found = (cfg.early_stop == EarlyStopMode::AtomicSeqCst)
                            ? ctx.found_flag.load(std::memory_order_seq_cst)
                            : ctx.found_flag.load(std::memory_order_relaxed);
                        if (is_found) {
                            stopped = true;
                            continue;
                        }
                    }

                    const std::uint64_t unit_start = win_base_nonce + static_cast<std::uint64_t>(u) * unit_nonces;
                    for (std::uint64_t s = 0; s < steps_per_unit; ++s) {
                        const std::uint64_t nonce = unit_start + s * STEP;
                        std::uint64_t cand_nonce = 0;
                        Hash256 cand_hash{};
                        if (execute_single_step<K, true>(
                                header, midstate, target, double_sha,
                                nonce, 1ULL, cand_nonce, cand_hash))
                        {
                            record_candidate_solution(ctx, cfg.early_stop, tid, cand_nonce, cand_hash);
                            if (cfg.early_stop != EarlyStopMode::NoEarlyStop) {
                                update_step_counter<CM>(tid, STEP, local_hashes, packed_counters.data(), aligned_stats.data());
                                stopped = true;
                                break;
                            }
                        }
                        update_step_counter<CM>(tid, STEP, local_hashes, packed_counters.data(), aligned_stats.data());
                    }

                    if constexpr (CM == CounterMode::Aligned64Batched) {
                        aligned_stats[tid].hashes = local_hashes;
                    }
                }

                aligned_stats[tid].hashes = local_hashes;
                const auto t_thread_end = std::chrono::steady_clock::now();
                aligned_stats[tid].active_sec +=
                    std::chrono::duration<double>(t_thread_end - t_thread_begin).count();
            }
        }

        consumed_nonces += static_cast<std::uint64_t>(num_units) * unit_nonces;
        if (cfg.early_stop != EarlyStopMode::NoEarlyStop && ctx.winner_recorded) {
            break;
        }
    }
}

template <KernelMode K>
void dispatch_counter_mode(
    const BlockHeader80& header,
    const Sha256Midstate& midstate,
    const Target256& target,
    const MinerConfig& cfg,
    int num_threads,
    SharedSearchContext& ctx,
    std::vector<PackedCounter8>& packed_counters,
    std::vector<AlignedThreadStats>& aligned_stats)
{
    switch (cfg.counter_mode) {
        case CounterMode::FalseSharingPacked:
            run_mining_engine<K, CounterMode::FalseSharingPacked>(
                header, midstate, target, cfg, num_threads, ctx, packed_counters, aligned_stats);
            break;
        case CounterMode::Aligned64PerStepStore:
            run_mining_engine<K, CounterMode::Aligned64PerStepStore>(
                header, midstate, target, cfg, num_threads, ctx, packed_counters, aligned_stats);
            break;
        case CounterMode::Aligned64Batched:
        default:
            run_mining_engine<K, CounterMode::Aligned64Batched>(
                header, midstate, target, cfg, num_threads, ctx, packed_counters, aligned_stats);
            break;
    }
}

} // namespace

MiningResult mine_block(
    const BlockHeader80& header,
    const Target256& target,
    const MinerConfig& config)
{
    const int num_threads = (config.num_threads > 0) ? config.num_threads : omp_get_max_threads();
    std::vector<PackedCounter8> packed_counters(static_cast<std::size_t>(num_threads) + 8);
    std::vector<AlignedThreadStats> aligned_stats(static_cast<std::size_t>(num_threads));

    SharedSearchContext ctx{};
    ctx.t_start = std::chrono::steady_clock::now();

    // Precompute 64-byte Block 0 Midstate ONCE before spawning OpenMP threads!
    const Sha256Midstate midstate = sha256_prepare_midstate(header);

    switch (config.kernel) {
        case KernelMode::FullScalar:
            dispatch_counter_mode<KernelMode::FullScalar>(
                header, midstate, target, config, num_threads, ctx, packed_counters, aligned_stats);
            break;
        case KernelMode::MidstateScalar:
            dispatch_counter_mode<KernelMode::MidstateScalar>(
                header, midstate, target, config, num_threads, ctx, packed_counters, aligned_stats);
            break;
        case KernelMode::MidstateOmpSimd:
            dispatch_counter_mode<KernelMode::MidstateOmpSimd>(
                header, midstate, target, config, num_threads, ctx, packed_counters, aligned_stats);
            break;
        case KernelMode::MidstateAvx2:
        default:
            dispatch_counter_mode<KernelMode::MidstateAvx2>(
                header, midstate, target, config, num_threads, ctx, packed_counters, aligned_stats);
            break;
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(t_end - ctx.t_start).count();

    MiningResult res{};
    res.found = ctx.winner_recorded;
    res.winning_nonce = ctx.winner_recorded ? ctx.best_nonce : 0ULL;
    res.winning_hash = ctx.best_hash;
    res.winning_thread = ctx.best_thread;
    res.elapsed_sec = elapsed_sec;

    res.per_thread.resize(static_cast<std::size_t>(num_threads));
    double sum_active = 0.0;
    double max_active = 0.0;

    for (int t = 0; t < num_threads; ++t) {
        const std::uint64_t th_hashes = aligned_stats[t].hashes;
        res.total_hashes += th_hashes;
        res.per_thread[t] = ThreadTelemetry{
            t,
            aligned_stats[t].logical_cpu,
            th_hashes,
            aligned_stats[t].active_sec
        };
        sum_active += aligned_stats[t].active_sec;
        max_active = (std::max)(max_active, aligned_stats[t].active_sec);
    }

    if (elapsed_sec > 0.0) {
        res.hashrate_mhs = (static_cast<double>(res.total_hashes) / elapsed_sec) / 1.0e6;
    }

    if (num_threads > 0 && sum_active > 0.0) {
        const double mean_active = sum_active / static_cast<double>(num_threads);
        res.load_imbalance = max_active / mean_active;
    }

    const std::int64_t disc_ns = ctx.first_discovery_ns.load(std::memory_order_relaxed);
    if (res.found && disc_ns >= 0) {
        res.discovery_sec = static_cast<double>(disc_ns) * 1.0e-9;
        res.stop_latency_us = (std::max)(0.0, (res.elapsed_sec - res.discovery_sec) * 1.0e6);
        if (res.winning_nonce >= config.start_nonce) {
            const std::uint64_t min_needed = (res.winning_nonce - config.start_nonce) + 1ULL;
            res.overshoot_hashes = (res.total_hashes > min_needed) ? (res.total_hashes - min_needed) : 0ULL;
        }
    }

    return res;
}

MiningResult mine_block(
    const BlockHeader80& header,
    const MinerConfig& config)
{
    return mine_block(header, Target256::from_difficulty_bits(header.difficulty_bits), config);
}

const char* kernel_mode_name(KernelMode m) noexcept {
    switch (m) {
        case KernelMode::FullScalar:      return "FullScalar";
        case KernelMode::MidstateScalar:  return "MidstateScalar";
        case KernelMode::MidstateOmpSimd: return "MidstateOmpSimd";
        case KernelMode::MidstateAvx2:    return "MidstateAvx2";
    }
    return "Unknown";
}

const char* partition_mode_name(PartitionMode m) noexcept {
    switch (m) {
        case PartitionMode::Strided:       return "Strided";
        case PartitionMode::ChunkedOmpFor: return "ChunkedOmpFor";
    }
    return "Unknown";
}

const char* early_stop_mode_name(EarlyStopMode m) noexcept {
    switch (m) {
        case EarlyStopMode::NoEarlyStop:   return "NoEarlyStop";
        case EarlyStopMode::OmpCancel:     return "OmpCancel";
        case EarlyStopMode::AtomicSeqCst:  return "AtomicSeqCst";
        case EarlyStopMode::AtomicRelaxed: return "AtomicRelaxed";
    }
    return "Unknown";
}

const char* schedule_policy_name(SchedulePolicy s) noexcept {
    switch (s) {
        case SchedulePolicy::Static:  return "static";
        case SchedulePolicy::Dynamic: return "dynamic";
        case SchedulePolicy::Guided:  return "guided";
    }
    return "unknown";
}

const char* counter_mode_name(CounterMode c) noexcept {
    switch (c) {
        case CounterMode::FalseSharingPacked:    return "FalseSharingPacked";
        case CounterMode::Aligned64PerStepStore: return "Aligned64PerStepStore";
        case CounterMode::Aligned64Batched:      return "Aligned64Batched";
    }
    return "Unknown";
}

} // namespace pow_miner
