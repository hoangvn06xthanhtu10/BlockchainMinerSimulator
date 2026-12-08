#pragma once

#include <cstdint>
#include <omp.h>

// ============================================================================
// Cross-Compiler OpenMP 4.0+ Loop Cancellation Abstraction
// ----------------------------------------------------------------------------
// - On GCC (libgomp) and Clang (libomp): expands directly to standard OpenMP 4.0+
//   directives `#pragma omp cancel for` and `#pragma omp cancellation point for`.
// - On MSVC with `/openmp:llvm`: MSVC's C++ front-end links against LLVM's
//   `libomp` (`libomp140.x86_64.dll`), which fully implements OpenMP 4.5/5.0
//   cancellation (`omp_get_cancellation()`, `__kmpc_cancel`,
//   `__kmpc_cancellationpoint`), even though MSVC's parser rejects the `cancel`
//   pragma keyword. Bridging directly to the LLVM `libomp` KMP ABI (`cncl_kind=2`
//   = `cancel_loop`) executes the exact same runtime cancellation machinery as
//   Clang's `-fopenmp` codegen and honors `OMP_CANCELLATION=true`.
// ============================================================================

#if !defined(_MSC_VER) || defined(__clang__)

#define OMP_CANCEL_NATIVE_PRAGMA 1

#define OMP_INIT_CANCEL_CTX() ((void)0)

#define OMP_TRIGGER_CANCEL_FOR() \
    do { _Pragma("omp cancel for") } while (0)

#define OMP_CHECK_CANCEL_POINT_FOR() \
    do { _Pragma("omp cancellation point for") } while (0)

#else // MSVC targeting LLVM libomp (/openmp:llvm)

#define OMP_CANCEL_NATIVE_PRAGMA 0

extern "C" {
    struct kmpc_ident_t {
        std::int32_t reserved_1;
        std::int32_t flags;
        std::int32_t reserved_2;
        std::int32_t reserved_3;
        const char*  psource;
    };

    std::int32_t __kmpc_global_thread_num(kmpc_ident_t* loc);
    std::int32_t __kmpc_cancel(kmpc_ident_t* loc, std::int32_t gtid, std::int32_t cncl_kind);
    std::int32_t __kmpc_cancellationpoint(kmpc_ident_t* loc, std::int32_t gtid, std::int32_t cncl_kind);
}

namespace pow_omp_detail {
    inline constexpr std::int32_t KMP_CANCEL_LOOP = 2;
    inline kmpc_ident_t g_kmpc_cancel_loc = {
        0, 2, 0, 0, ";miner.cpp;omp_for_cancel;0;0;;"
    };
}

#define OMP_INIT_CANCEL_CTX() \
    const std::int32_t omp_gtid_ = __kmpc_global_thread_num(&::pow_omp_detail::g_kmpc_cancel_loc)

// Note: Must be invoked directly at top-level of the `#pragma omp for` loop body
// so `continue` advances out of the current loop iteration; `libomp`'s dynamic/guided
// dispatcher (`__kmpc_dispatch_next_8`) checks `t_cancel_request == cancel_loop`
// and halts further chunk dispatch across the entire thread team.
#define OMP_TRIGGER_CANCEL_FOR() \
    if (__kmpc_cancel(&::pow_omp_detail::g_kmpc_cancel_loc, omp_gtid_, ::pow_omp_detail::KMP_CANCEL_LOOP) != 0) continue

#define OMP_CHECK_CANCEL_POINT_FOR() \
    if (__kmpc_cancellationpoint(&::pow_omp_detail::g_kmpc_cancel_loc, omp_gtid_, ::pow_omp_detail::KMP_CANCEL_LOOP) != 0) continue

#endif
