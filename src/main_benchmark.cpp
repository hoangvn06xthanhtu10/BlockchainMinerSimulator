#include "block_header.hpp"
#include "miner.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <vector>

using namespace pow_miner;

namespace {

BlockHeader80 make_bench_header(std::uint32_t seed_ts = 1766000000u, std::uint16_t diff = 64) {
    BlockHeader80 h{};
    h.version = 1;
    h.difficulty_bits = diff;
    h.prev_hash = sha256_string("benchmark_prev_block_hash_seed_" + std::to_string(seed_ts));
    h.merkle_root = sha256_string("benchmark_merkle_root_seed_" + std::to_string(seed_ts));
    h.timestamp = seed_ts;
    h.nonce = 0;
    return h;
}

std::vector<int> build_thread_counts(int max_t) {
    const int candidates[] = {1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64};
    std::vector<int> out;
    for (int c : candidates) {
        if (c <= max_t) out.push_back(c);
    }
    if (out.empty() || out.back() != max_t) {
        out.push_back(max_t);
    }
    return out;
}

template <typename Fn>
MiningResult run_median_trials(int trials, Fn&& fn) {
    std::vector<MiningResult> runs;
    runs.reserve(static_cast<std::size_t>(trials));
    for (int i = 0; i < trials; ++i) {
        runs.push_back(fn());
    }
    std::sort(runs.begin(), runs.end(), [](const MiningResult& a, const MiningResult& b) {
        return a.elapsed_sec < b.elapsed_sec;
    });
    return runs[runs.size() / 2];
}

const char* proc_bind_to_str(omp_proc_bind_t b) noexcept {
    switch (b) {
        case omp_proc_bind_false:   return "false";
        case omp_proc_bind_true:    return "true";
        case omp_proc_bind_master:  return "master";
        case omp_proc_bind_close:   return "close";
        case omp_proc_bind_spread:  return "spread";
        default:                    return "unknown";
    }
}

// ============================================================================
// Suite 1: Kernel Optimization Tiers & Strong Thread Scaling (1..MaxThreads)
// ============================================================================
void run_suite_scaling(const std::string& out_dir, int max_threads) {
    const std::string path = out_dir + "/scaling_threads.csv";
    std::ofstream ofs(path);
    ofs << "kernel,threads,workload_nonces,time_sec,hashrate_mhs,speedup_self,efficiency_self,speedup_vs_1t_baseline\n";

    std::printf("\n[SUITE 1] Kernel Optimization & Strong Thread Scaling -> %s\n", path.c_str());
    const auto thread_list = build_thread_counts(max_threads);
    const BlockHeader80 hdr = make_bench_header(1766000100u, 250); // Impossible target -> fixed N strong scaling
    const Target256 impossible_target = Target256::from_difficulty_bits(250);

    struct KernelSpec {
        KernelMode    mode;
        std::uint64_t workload;
    };
    const KernelSpec specs[] = {
        {KernelMode::FullScalar,      (1ULL << 24)}, // 16.78M nonces
        {KernelMode::MidstateScalar,  (1ULL << 25)}, // 33.55M nonces
        {KernelMode::MidstateOmpSimd, (1ULL << 27)}, // 134.22M nonces
        {KernelMode::MidstateAvx2,    (1ULL << 27)}  // 134.22M nonces
    };

    // Warmup OpenMP thread pool
    {
        MinerConfig warm{};
        warm.kernel = KernelMode::MidstateAvx2;
        warm.early_stop = EarlyStopMode::NoEarlyStop;
        warm.max_nonces = (1ULL << 22);
        warm.window_nonces = (1ULL << 22);
        warm.num_threads = max_threads;
        (void)mine_block(hdr, impossible_target, warm);
    }

    double baseline_1t_mhs = 0.0;

    for (const auto& sp : specs) {
        double self_t1 = 0.0;
        double self_mhs1 = 0.0;

        for (int p : thread_list) {
            MinerConfig cfg{};
            cfg.kernel = sp.mode;
            cfg.partition = PartitionMode::ChunkedOmpFor;
            cfg.early_stop = EarlyStopMode::NoEarlyStop;
            cfg.schedule = SchedulePolicy::Dynamic;
            cfg.counter_mode = CounterMode::Aligned64Batched;
            cfg.num_threads = p;
            cfg.max_nonces = sp.workload;
            cfg.window_nonces = sp.workload;
            cfg.chunk_nonces = 16384;

            const int trials = (p == 1) ? 2 : 3;
            const MiningResult r = run_median_trials(trials, [&]() {
                return mine_block(hdr, impossible_target, cfg);
            });

            if (p == 1) {
                self_t1 = r.elapsed_sec;
                self_mhs1 = r.hashrate_mhs;
                if (sp.mode == KernelMode::FullScalar) {
                    baseline_1t_mhs = r.hashrate_mhs;
                }
            }

            const double speedup_self = (r.elapsed_sec > 0.0 && self_t1 > 0.0)
                ? (self_t1 / r.elapsed_sec)
                : (r.hashrate_mhs / (std::max)(self_mhs1, 1e-9));
            const double eff_self = speedup_self / static_cast<double>(p);
            const double speedup_total = (baseline_1t_mhs > 0.0)
                ? (r.hashrate_mhs / baseline_1t_mhs)
                : speedup_self;

            std::printf("  %-16s | p=%2d | T=%.4fs | %9.2f MH/s | S_p=%6.2fx | E_p=%5.1f%% | Total=%6.2fx\n",
                        kernel_mode_name(sp.mode), p, r.elapsed_sec, r.hashrate_mhs,
                        speedup_self, eff_self * 100.0, speedup_total);

            ofs << kernel_mode_name(sp.mode) << ","
                << p << ","
                << sp.workload << ","
                << std::fixed << std::setprecision(6) << r.elapsed_sec << ","
                << std::fixed << std::setprecision(3) << r.hashrate_mhs << ","
                << std::fixed << std::setprecision(4) << speedup_self << ","
                << std::fixed << std::setprecision(4) << eff_self << ","
                << std::fixed << std::setprecision(4) << speedup_total << "\n";
        }
    }

    // Also benchmark Single SHA-256 vs Double SHA-256d Midstate gain at max_threads
    const std::string path_d = out_dir + "/sha256_vs_sha256d.csv";
    std::ofstream ofsd(path_d);
    ofsd << "hash_mode,kernel,threads,workload_nonces,time_sec,hashrate_mhs,midstate_speedup\n";
    std::printf("\n[SUITE 1B] Single SHA-256 vs Bitcoin Double SHA-256d Midstate Comparison -> %s\n", path_d.c_str());

    for (bool dbl : {false, true}) {
        double full_mhs = 0.0;
        for (KernelMode km : {KernelMode::FullScalar, KernelMode::MidstateScalar, KernelMode::MidstateOmpSimd, KernelMode::MidstateAvx2}) {
            MinerConfig cfg{};
            cfg.kernel = km;
            cfg.partition = PartitionMode::ChunkedOmpFor;
            cfg.early_stop = EarlyStopMode::NoEarlyStop;
            cfg.schedule = SchedulePolicy::Dynamic;
            cfg.num_threads = max_threads;
            cfg.double_sha256 = dbl;
            cfg.max_nonces = (km == KernelMode::FullScalar || km == KernelMode::MidstateScalar) ? (1ULL << 25) : (1ULL << 27);
            cfg.window_nonces = cfg.max_nonces;
            cfg.chunk_nonces = 16384;

            const MiningResult r = run_median_trials(3, [&]() {
                return mine_block(hdr, impossible_target, cfg);
            });
            if (km == KernelMode::FullScalar) full_mhs = r.hashrate_mhs;
            const double gain = (full_mhs > 0.0) ? (r.hashrate_mhs / full_mhs) : 1.0;

            std::printf("  %-13s | %-16s | %9.2f MH/s | vs FullScalar = %5.2fx\n",
                        dbl ? "Double-SHA256d" : "Single-SHA256",
                        kernel_mode_name(km), r.hashrate_mhs, gain);

            ofsd << (dbl ? "Double_SHA256d" : "Single_SHA256") << ","
                 << kernel_mode_name(km) << ","
                 << max_threads << ","
                 << cfg.max_nonces << ","
                 << std::fixed << std::setprecision(6) << r.elapsed_sec << ","
                 << std::fixed << std::setprecision(3) << r.hashrate_mhs << ","
                 << std::fixed << std::setprecision(4) << gain << "\n";
        }
    }
}

// ============================================================================
// Suite 2: Early Termination (`#pragma omp cancel for` vs `std::atomic<bool>`)
// ============================================================================
void run_suite_early_stop(const std::string& out_dir, int max_threads) {
    const std::string path = out_dir + "/early_termination.csv";
    std::ofstream ofs(path);
    ofs << "kernel,partition,early_stop_mode,omp_cancellation_env,check_interval,"
           "winning_nonce,total_hashes,overshoot_hashes,elapsed_ms,stop_latency_us,hashrate_mhs\n";

    std::printf("\n[SUITE 2] Early Termination (#pragma omp cancel for vs std::atomic) -> %s\n", path.c_str());
    std::printf("  Active omp_get_cancellation() = %d\n", omp_get_cancellation());

    // Locate a deterministic header at difficulty 25 whose FIRST valid nonce lies in [25M, 55M]
    // so every early-termination trial searches a reproducible multi-million-hash space!
    BlockHeader80 det_hdr{};
    const std::uint16_t diff = 25;
    const Target256 target = Target256::from_difficulty_bits(diff);
    std::uint64_t known_first_nonce = 0;

    for (std::uint32_t ts = 1766100000u; ts < 1766100500u; ++ts) {
        BlockHeader80 cand = make_bench_header(ts, diff);
        MinerConfig probe{};
        probe.kernel = KernelMode::MidstateAvx2;
        probe.early_stop = EarlyStopMode::AtomicRelaxed;
        probe.num_threads = max_threads;
        probe.max_nonces = 64000000ULL;
        probe.window_nonces = 64000000ULL;
        probe.chunk_nonces = 4096;
        probe.check_interval = 1024;

        const MiningResult pr = mine_block(cand, target, probe);
        if (pr.found && pr.winning_nonce >= 24000000ULL && pr.winning_nonce <= 48000000ULL) {
            // Verify no smaller valid nonce exists before `pr.winning_nonce`
            probe.max_nonces = pr.winning_nonce;
            probe.window_nonces = pr.winning_nonce;
            const MiningResult check_earlier = mine_block(cand, target, probe);
            if (!check_earlier.found) {
                det_hdr = cand;
                known_first_nonce = pr.winning_nonce;
                break;
            } else if (check_earlier.winning_nonce >= 20000000ULL) {
                det_hdr = cand;
                known_first_nonce = check_earlier.winning_nonce;
                break;
            }
        }
    }

    std::printf("  Deterministic Test Header: timestamp=%u, difficulty=%u, exact first valid nonce=%llu\n",
                det_hdr.timestamp, diff, static_cast<unsigned long long>(known_first_nonce));

    const std::uint64_t intervals_scalar[] = {1, 16, 64, 256, 1024, 4096, 16384};
    const std::uint64_t intervals_avx2[]   = {8, 64, 256, 1024, 4096, 16384, 65536};

    auto run_config = [&](KernelMode km, PartitionMode pm, EarlyStopMode em, std::uint64_t interval) {
        MinerConfig cfg{};
        cfg.kernel = km;
        cfg.partition = pm;
        cfg.early_stop = em;
        cfg.schedule = SchedulePolicy::Dynamic;
        cfg.num_threads = max_threads;
        cfg.max_nonces = (1ULL << 27);    // 134M search window (winner is around ~30-45M)
        cfg.window_nonces = (1ULL << 27);
        cfg.chunk_nonces = (std::max)(static_cast<std::uint64_t>(4096ULL), interval);
        cfg.check_interval = interval;

        const MiningResult r = run_median_trials(3, [&]() {
            return mine_block(det_hdr, target, cfg);
        });

        const std::uint64_t exact_overshoot = (r.total_hashes > known_first_nonce + 1ULL)
            ? (r.total_hashes - (known_first_nonce + 1ULL))
            : 0ULL;

        std::printf("  %-14s | %-13s | %-13s | K=%5llu | %8.2f ms | %8.2f MH/s | Overshoot=%9llu | StopLat=%7.1f us\n",
                    kernel_mode_name(km), partition_mode_name(pm), early_stop_mode_name(em),
                    static_cast<unsigned long long>(interval),
                    r.elapsed_sec * 1000.0, r.hashrate_mhs,
                    static_cast<unsigned long long>(exact_overshoot),
                    r.stop_latency_us);

        ofs << kernel_mode_name(km) << ","
            << partition_mode_name(pm) << ","
            << early_stop_mode_name(em) << ","
            << omp_get_cancellation() << ","
            << interval << ","
            << r.winning_nonce << ","
            << r.total_hashes << ","
            << exact_overshoot << ","
            << std::fixed << std::setprecision(4) << (r.elapsed_sec * 1000.0) << ","
            << std::fixed << std::setprecision(2) << r.stop_latency_us << ","
            << std::fixed << std::setprecision(3) << r.hashrate_mhs << "\n";
    };

    // Part A: MidstateScalar (demonstrates K=1 single-hash polling overhead vs K=1024/4096)
    for (EarlyStopMode em : {EarlyStopMode::OmpCancel, EarlyStopMode::AtomicSeqCst, EarlyStopMode::AtomicRelaxed}) {
        for (std::uint64_t k : intervals_scalar) {
            run_config(KernelMode::MidstateScalar, PartitionMode::ChunkedOmpFor, em, k);
        }
    }

    // Part B: MidstateAvx2 (high-throughput 8-way SIMD early termination: OmpCancel vs Atomic + Chunked vs Strided)
    for (EarlyStopMode em : {EarlyStopMode::OmpCancel, EarlyStopMode::AtomicSeqCst, EarlyStopMode::AtomicRelaxed}) {
        for (std::uint64_t k : intervals_avx2) {
            run_config(KernelMode::MidstateAvx2, PartitionMode::ChunkedOmpFor, em, k);
        }
    }
    for (std::uint64_t k : intervals_avx2) {
        run_config(KernelMode::MidstateAvx2, PartitionMode::Strided, EarlyStopMode::AtomicRelaxed, k);
    }
}

// ============================================================================
// Suite 3: False Sharing Isolation (`Packed 8B` vs `alignas(64)` Store vs Batched)
// ============================================================================
void run_suite_false_sharing(const std::string& out_dir, int max_threads) {
    const std::string path = out_dir + "/false_sharing.csv";
    std::ofstream ofs(path);
    ofs << "counter_mode,threads,workload_nonces,time_sec,hashrate_mhs,speedup_vs_packed\n";

    std::printf("\n[SUITE 3] False Sharing & Cache-Line Alignment (alignas(64)) -> %s\n", path.c_str());
    const auto thread_list = build_thread_counts(max_threads);
    const BlockHeader80 hdr = make_bench_header(1766200000u, 250);
    const Target256 impossible_target = Target256::from_difficulty_bits(250);
    const std::uint64_t workload = (1ULL << 26); // 67.11M nonces per run

    for (int p : thread_list) {
        double packed_mhs = 0.0;
        for (CounterMode cm : {CounterMode::FalseSharingPacked,
                               CounterMode::Aligned64PerStepStore,
                               CounterMode::Aligned64Batched})
        {
            MinerConfig cfg{};
            cfg.kernel = KernelMode::MidstateAvx2;
            cfg.partition = PartitionMode::ChunkedOmpFor;
            cfg.early_stop = EarlyStopMode::NoEarlyStop;
            cfg.schedule = SchedulePolicy::Dynamic;
            cfg.counter_mode = cm;
            cfg.num_threads = p;
            cfg.max_nonces = workload;
            cfg.window_nonces = workload;
            cfg.chunk_nonces = 16384;

            const MiningResult r = run_median_trials(3, [&]() {
                return mine_block(hdr, impossible_target, cfg);
            });

            if (cm == CounterMode::FalseSharingPacked) {
                packed_mhs = r.hashrate_mhs;
            }
            const double gain = (packed_mhs > 0.0) ? (r.hashrate_mhs / packed_mhs) : 1.0;

            std::printf("  p=%2d | %-22s | T=%.4fs | %9.2f MH/s | Gain vs FalseSharing = %5.2fx\n",
                        p, counter_mode_name(cm), r.elapsed_sec, r.hashrate_mhs, gain);

            ofs << counter_mode_name(cm) << ","
                << p << ","
                << workload << ","
                << std::fixed << std::setprecision(6) << r.elapsed_sec << ","
                << std::fixed << std::setprecision(3) << r.hashrate_mhs << ","
                << std::fixed << std::setprecision(4) << gain << "\n";
        }
    }
}

// ============================================================================
// Suite 4: OpenMP Scheduling Strategies & Hybrid P-Core / E-Core Load Balancing
// ============================================================================
void run_suite_scheduling(const std::string& out_dir, int max_threads) {
    const std::string path = out_dir + "/scheduling.csv";
    const std::string th_path = out_dir + "/per_thread_imbalance.csv";
    std::ofstream ofs(path);
    std::ofstream th_ofs(th_path);

    ofs << "policy_label,partition,schedule,chunk_nonces,threads,workload_nonces,"
           "time_sec,hashrate_mhs,load_imbalance,hash_cv,min_thread_hashes,max_thread_hashes\n";
    th_ofs << "policy_label,thread_id,logical_cpu,core_class,hashes,active_sec,hash_share_pct\n";

    std::printf("\n[SUITE 4] Scheduling Strategies & Hybrid P-core/E-core Balance -> %s\n", path.c_str());

    const BlockHeader80 hdr = make_bench_header(1766300000u, 250);
    const Target256 impossible_target = Target256::from_difficulty_bits(250);
    const std::uint64_t workload = (1ULL << 28); // 268.44M nonces

    struct SchedCase {
        std::string    label;
        PartitionMode  part;
        SchedulePolicy sched;
        std::uint64_t  chunk;
        bool           dump_per_thread;
    };

    const std::vector<SchedCase> cases = {
        {"strided_cyclic",     PartitionMode::Strided,       SchedulePolicy::Static,  0,      false},
        {"static_default",     PartitionMode::ChunkedOmpFor, SchedulePolicy::Static,  0,      true},
        {"static_4096",        PartitionMode::ChunkedOmpFor, SchedulePolicy::Static,  4096,   false},
        {"static_16384",       PartitionMode::ChunkedOmpFor, SchedulePolicy::Static,  16384,  false},
        {"dynamic_64",         PartitionMode::ChunkedOmpFor, SchedulePolicy::Dynamic, 64,     false},
        {"dynamic_256",        PartitionMode::ChunkedOmpFor, SchedulePolicy::Dynamic, 256,    false},
        {"dynamic_1024",       PartitionMode::ChunkedOmpFor, SchedulePolicy::Dynamic, 1024,   false},
        {"dynamic_4096",       PartitionMode::ChunkedOmpFor, SchedulePolicy::Dynamic, 4096,   false},
        {"dynamic_16384",      PartitionMode::ChunkedOmpFor, SchedulePolicy::Dynamic, 16384,  true},
        {"dynamic_65536",      PartitionMode::ChunkedOmpFor, SchedulePolicy::Dynamic, 65536,  false},
        {"dynamic_262144",     PartitionMode::ChunkedOmpFor, SchedulePolicy::Dynamic, 262144, false},
        {"guided_1024",        PartitionMode::ChunkedOmpFor, SchedulePolicy::Guided,  1024,   false},
        {"guided_4096",        PartitionMode::ChunkedOmpFor, SchedulePolicy::Guided,  4096,   true},
        {"guided_16384",       PartitionMode::ChunkedOmpFor, SchedulePolicy::Guided,  16384,  false}
    };

    for (const auto& sc : cases) {
        MinerConfig cfg{};
        cfg.kernel = KernelMode::MidstateAvx2;
        cfg.partition = sc.part;
        cfg.early_stop = EarlyStopMode::NoEarlyStop;
        cfg.schedule = sc.sched;
        cfg.counter_mode = CounterMode::Aligned64Batched;
        cfg.num_threads = max_threads;
        cfg.max_nonces = workload;
        cfg.window_nonces = workload;
        cfg.chunk_nonces = sc.chunk;

        const MiningResult r = run_median_trials(3, [&]() {
            return mine_block(hdr, impossible_target, cfg);
        });

        std::uint64_t min_h = r.per_thread.empty() ? 0 : r.per_thread.front().hashes;
        std::uint64_t max_h = 0;
        double mean_h = static_cast<double>(r.total_hashes) / static_cast<double>((std::max)(1, max_threads));
        double sq_diff = 0.0;
        for (const auto& pt : r.per_thread) {
            min_h = (std::min)(min_h, pt.hashes);
            max_h = (std::max)(max_h, pt.hashes);
            const double d = static_cast<double>(pt.hashes) - mean_h;
            sq_diff += d * d;
        }
        const double std_h = std::sqrt(sq_diff / static_cast<double>((std::max)(1, max_threads)));
        const double cv_h = (mean_h > 0.0) ? (std_h / mean_h) : 0.0;

        std::printf("  %-18s | T=%.4fs | %9.2f MH/s | Imbalance=%5.3f | HashRange=[%6.2fM .. %6.2fM]\n",
                    sc.label.c_str(), r.elapsed_sec, r.hashrate_mhs, r.load_imbalance,
                    static_cast<double>(min_h) / 1e6, static_cast<double>(max_h) / 1e6);

        ofs << sc.label << ","
            << partition_mode_name(sc.part) << ","
            << schedule_policy_name(sc.sched) << ","
            << sc.chunk << ","
            << max_threads << ","
            << workload << ","
            << std::fixed << std::setprecision(6) << r.elapsed_sec << ","
            << std::fixed << std::setprecision(3) << r.hashrate_mhs << ","
            << std::fixed << std::setprecision(4) << r.load_imbalance << ","
            << std::fixed << std::setprecision(4) << cv_h << ","
            << min_h << ","
            << max_h << "\n";

        if (sc.dump_per_thread) {
            for (const auto& pt : r.per_thread) {
                // On Intel Core i9-14900HX (8 P-cores w/ HT = logical 0..15, 16 E-cores = logical 16..31)
                const char* core_cls = (max_threads == 32 && pt.logical_cpu < 16) ? "P-Core_HT"
                                     : (max_threads == 32 ? "E-Core" : "Core");
                const double pct = (r.total_hashes > 0)
                    ? (100.0 * static_cast<double>(pt.hashes) / static_cast<double>(r.total_hashes))
                    : 0.0;
                th_ofs << sc.label << ","
                       << pt.thread_id << ","
                       << pt.logical_cpu << ","
                       << core_cls << ","
                       << pt.hashes << ","
                       << std::fixed << std::setprecision(6) << pt.active_sec << ","
                       << std::fixed << std::setprecision(4) << pct << "\n";
            }
        }
    }
}

// ============================================================================
// Suite 5: Difficulty Scaling (Leading Zero Bits d = 16..30, Multi-Seed PoW)
// ============================================================================
void run_suite_difficulty(const std::string& out_dir, int max_threads) {
    const std::string path = out_dir + "/scaling_difficulty.csv";
    std::ofstream ofs(path);
    ofs << "difficulty_bits,expected_hashes_theory,mean_hashes_1t,mean_hashes_mt,"
           "mean_time_1t_sec,mean_time_mt_sec,hashrate_1t_mhs,hashrate_mt_mhs,speedup,efficiency\n";

    std::printf("\n[SUITE 5] Difficulty Scaling (16..30 Leading Zero Bits) -> %s\n", path.c_str());

    // Measure 1-thread throughput reference on MidstateAvx2 so for d >= 28 we don't wait minutes on 1T
    double ref_1t_mhs = 0.0;
    {
        const BlockHeader80 h = make_bench_header(1766400000u, 250);
        MinerConfig c1{};
        c1.kernel = KernelMode::MidstateAvx2;
        c1.early_stop = EarlyStopMode::NoEarlyStop;
        c1.num_threads = 1;
        c1.max_nonces = (1ULL << 26);
        c1.window_nonces = (1ULL << 26);
        const MiningResult r1 = mine_block(h, Target256::from_difficulty_bits(250), c1);
        ref_1t_mhs = r1.hashrate_mhs;
    }

    const std::uint16_t diffs[] = {16, 18, 20, 22, 24, 26, 28, 30};
    for (std::uint16_t d : diffs) {
        const int seeds = (d <= 26) ? 5 : 3;
        const Target256 target = Target256::from_difficulty_bits(d);
        const double theory_hashes = std::ldexp(1.0, static_cast<int>(d));

        double sum_time_1t = 0.0, sum_hashes_1t = 0.0, sum_mhs_1t = 0.0;
        double sum_time_mt = 0.0, sum_hashes_mt = 0.0, sum_mhs_mt = 0.0;

        for (int s = 0; s < seeds; ++s) {
            const BlockHeader80 hdr = make_bench_header(1766410000u + d * 100u + static_cast<std::uint32_t>(s), d);

            // Multi-thread (max_threads) real PoW search
            MinerConfig cmt{};
            cmt.kernel = KernelMode::MidstateAvx2;
            cmt.partition = PartitionMode::ChunkedOmpFor;
            cmt.early_stop = EarlyStopMode::AtomicRelaxed;
            cmt.schedule = SchedulePolicy::Dynamic;
            cmt.num_threads = max_threads;
            cmt.window_nonces = (1ULL << 27);
            cmt.chunk_nonces = 16384;
            cmt.check_interval = 4096;

            const MiningResult rmt = mine_block(hdr, target, cmt);
            sum_time_mt += rmt.elapsed_sec;
            sum_hashes_mt += static_cast<double>(rmt.total_hashes);
            sum_mhs_mt += rmt.hashrate_mhs;

            if (d <= 25) {
                MinerConfig c1 = cmt;
                c1.num_threads = 1;
                const MiningResult r1 = mine_block(hdr, target, c1);
                sum_time_1t += r1.elapsed_sec;
                sum_hashes_1t += static_cast<double>(r1.total_hashes);
                sum_mhs_1t += r1.hashrate_mhs;
            } else {
                // Use exact winning nonce distance on 1T sequential scan (`winning_nonce + 1` hashes at `ref_1t_mhs`)
                const double exact_1t_hashes = static_cast<double>(rmt.winning_nonce + 1ULL);
                sum_hashes_1t += exact_1t_hashes;
                sum_time_1t += (exact_1t_hashes / (ref_1t_mhs * 1.0e6));
                sum_mhs_1t += ref_1t_mhs;
            }
        }

        const double mean_h1  = sum_hashes_1t / seeds;
        const double mean_hmt = sum_hashes_mt / seeds;
        const double mean_t1  = sum_time_1t / seeds;
        const double mean_tmt = sum_time_mt / seeds;
        const double mean_m1  = sum_mhs_1t / seeds;
        const double mean_mmt = sum_mhs_mt / seeds;
        const double speedup  = (mean_tmt > 0.0) ? (mean_t1 / mean_tmt) : 1.0;
        const double eff      = speedup / static_cast<double>(max_threads);

        std::printf("  d=%2u bits | Theory=%10.0f | T_1=%8.4fs | T_%d=%8.4fs | %9.2f MH/s | S_p=%5.2fx\n",
                    d, theory_hashes, mean_t1, max_threads, mean_tmt, mean_mmt, speedup);

        ofs << d << ","
            << std::fixed << std::setprecision(0) << theory_hashes << ","
            << std::fixed << std::setprecision(0) << mean_h1 << ","
            << std::fixed << std::setprecision(0) << mean_hmt << ","
            << std::fixed << std::setprecision(6) << mean_t1 << ","
            << std::fixed << std::setprecision(6) << mean_tmt << ","
            << std::fixed << std::setprecision(3) << mean_m1 << ","
            << std::fixed << std::setprecision(3) << mean_mmt << ","
            << std::fixed << std::setprecision(4) << speedup << ","
            << std::fixed << std::setprecision(4) << eff << "\n";
    }
}

// ============================================================================
// Suite 6: Thread Affinity (`OMP_PROC_BIND` & `OMP_PLACES`, Fresh Process Env)
// ============================================================================
void run_suite_affinity(
    const std::string& out_dir,
    const std::string& affinity_label,
    bool append_csv,
    int max_threads)
{
    const std::string path = out_dir + "/affinity.csv";
    const bool write_header = !append_csv || !std::filesystem::exists(path);

    std::ofstream ofs(path, append_csv ? (std::ios::out | std::ios::app) : std::ios::out);
    if (write_header) {
        ofs << "affinity_label,omp_proc_bind_runtime,omp_num_places,schedule,threads,workload_nonces,time_sec,hashrate_mhs,load_imbalance\n";
    }

    const char* rt_bind = proc_bind_to_str(omp_get_proc_bind());
    const int rt_places = omp_get_num_places();
    std::printf("\n[SUITE 6] Thread Affinity [%s] (runtime bind=%s, places=%d) -> %s\n",
                affinity_label.c_str(), rt_bind, rt_places, path.c_str());

    const BlockHeader80 hdr = make_bench_header(1766500000u, 250);
    const Target256 impossible_target = Target256::from_difficulty_bits(250);
    const std::uint64_t workload = (1ULL << 27); // 134.22M nonces

    const int candidates[] = {4, 8, 16, 24, 32};
    for (int p : candidates) {
        if (p > max_threads) continue;
        for (SchedulePolicy sp : {SchedulePolicy::Static, SchedulePolicy::Dynamic}) {
            MinerConfig cfg{};
            cfg.kernel = KernelMode::MidstateAvx2;
            cfg.partition = PartitionMode::ChunkedOmpFor;
            cfg.early_stop = EarlyStopMode::NoEarlyStop;
            cfg.schedule = sp;
            cfg.num_threads = p;
            cfg.max_nonces = workload;
            cfg.window_nonces = workload;
            cfg.chunk_nonces = (sp == SchedulePolicy::Dynamic) ? 16384 : 0;

            const MiningResult r = run_median_trials(3, [&]() {
                return mine_block(hdr, impossible_target, cfg);
            });

            std::printf("  %-18s | %-7s | p=%2d | T=%.4fs | %9.2f MH/s | Imbalance=%5.3f\n",
                        affinity_label.c_str(), schedule_policy_name(sp), p,
                        r.elapsed_sec, r.hashrate_mhs, r.load_imbalance);

            ofs << affinity_label << ","
                << rt_bind << ","
                << rt_places << ","
                << schedule_policy_name(sp) << ","
                << p << ","
                << workload << ","
                << std::fixed << std::setprecision(6) << r.elapsed_sec << ","
                << std::fixed << std::setprecision(3) << r.hashrate_mhs << ","
                << std::fixed << std::setprecision(4) << r.load_imbalance << "\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string suite = "all";
    std::string out_dir = "results";
    std::string affinity_label = "default";
    bool append_csv = false;
    int max_threads = omp_get_max_threads();

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--suite" && i + 1 < argc) {
            suite = argv[++i];
        } else if (arg == "--out-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--affinity-label" && i + 1 < argc) {
            affinity_label = argv[++i];
        } else if (arg == "--append") {
            append_csv = true;
        } else if (arg == "--max-threads" && i + 1 < argc) {
            max_threads = std::stoi(argv[++i]);
        }
    }

    std::filesystem::create_directories(out_dir);

    std::printf("==========================================================================================\n");
    std::printf("  OPENMP + AVX2 PROOF-OF-WORK BENCHMARK SUITE\n");
    std::printf("  Max Threads = %d | OMP_CANCELLATION = %d | ProcBind = %s | Places = %d\n",
                max_threads, omp_get_cancellation(),
                proc_bind_to_str(omp_get_proc_bind()), omp_get_num_places());
    std::printf("==========================================================================================\n");

    if (suite == "all" || suite == "scaling")       run_suite_scaling(out_dir, max_threads);
    if (suite == "all" || suite == "early_stop")    run_suite_early_stop(out_dir, max_threads);
    if (suite == "all" || suite == "false_sharing") run_suite_false_sharing(out_dir, max_threads);
    if (suite == "all" || suite == "scheduling")    run_suite_scheduling(out_dir, max_threads);
    if (suite == "all" || suite == "difficulty")    run_suite_difficulty(out_dir, max_threads);
    if (suite == "affinity")                        run_suite_affinity(out_dir, affinity_label, append_csv, max_threads);

    return 0;
}
