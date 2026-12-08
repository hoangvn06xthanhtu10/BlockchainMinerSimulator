cmake_minimum_required(VERSION 3.20)
project(OpenMP_PoW_Miner VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include_directories(${PROJECT_SOURCE_DIR}/include)

# Compiler-specific optimization, OpenMP, and AVX2 flags
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(
        /O2
        /Oi
        /Ot
        /EHsc
        /arch:AVX2
        /openmp:llvm
        /openmp:experimental
        /W4
        /wd4324 # structure was padded due to alignment specifier (expected for alignas(64))
        /DNOMINMAX
        /D_CRT_SECURE_NO_WARNINGS
        /utf-8
    )
else()
    find_package(OpenMP REQUIRED)
    add_compile_options(
        -O3
        -mavx2
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
endif()

set(CORE_SOURCES
    src/sha256.cpp
    src/sha256_simd.cpp
    src/miner.cpp
    src/blockchain.cpp
)

add_library(pow_core STATIC ${CORE_SOURCES})

if(NOT (MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
    target_link_libraries(pow_core PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(miner_tests src/test_correctness.cpp)
target_link_libraries(miner_tests PRIVATE pow_core)

add_executable(miner_bench src/main_benchmark.cpp)
target_link_libraries(miner_bench PRIVATE pow_core)

add_executable(miner_demo src/main_blockchain.cpp)
target_link_libraries(miner_demo PRIVATE pow_core)

# On Windows with MSVC /openmp:llvm, copy libomp140.x86_64.dll next to executables
# so they can run standalone in any terminal without requiring vcvars64.bat.
if(MSVC)
    find_file(LIBOMP_DLL
        NAMES libomp140.x86_64.dll
        PATHS ENV PATH
        NO_DEFAULT_PATH
    )
    if(LIBOMP_DLL)
        message(STATUS "Found LLVM OpenMP runtime DLL: ${LIBOMP_DLL}")
        add_custom_command(TARGET miner_demo POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${LIBOMP_DLL}"
                "$<TARGET_FILE_DIR:miner_demo>/libomp140.x86_64.dll"
            COMMENT "Copying libomp140.x86_64.dll to output directory"
        )
    endif()
endif()
