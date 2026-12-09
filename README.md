# Đồ Án OpenMP Chuyên Sâu: Tối Ưu Hóa Bộ Đào Blockchain (Proof-of-Work) Đa Tầng & Khảo Sát Thực Nghiệm

Dự án nghiên cứu và hiện thực hóa bộ đào **Proof-of-Work (SHA-256)** hiệu năng cao ở mức **Chuyên sâu**, kết hợp song song hóa đa luồng **OpenMP 4.5/5.0**, tối ưu hóa tiền xử lý trạng thái trung gian **Bitcoin Midstate (80-byte Header)**, chống xung đột đường đệm **MESI Cache-Line False Sharing (`alignas(64)`)**, song song hóa 2 tầng **OpenMP + Vector SIMD (`#pragma omp simd` & tập lệnh AVX2 256-bit 8-way)**, khảo sát cân bằng tải trên kiến trúc CPU lai (**P-core / E-core**) và ứng dụng trong một hệ thống **Mini-Blockchain hoàn chỉnh** có cây Merkle cùng thuật toán tự động điều chỉnh độ khó.

---

## 1. Kiến trúc Dự án & Cây Thư mục

```text
d:\TTSS\
├── CMakeLists.txt                  # Cấu hình CMake đa nền tảng (MSVC /openmp:llvm + AVX2, GCC/Clang -fopenmp -mavx2)
├── build.ps1                       # Script biên dịch tự động 1 lệnh trên Windows (tự nhận diện Visual Studio / GCC)
├── run_benchmarks.ps1              # Script tự động chạy kiểm thử, toàn bộ 6 bộ benchmark, mô phỏng Blockchain & vẽ biểu đồ
├── README.md                       # Tài liệu hướng dẫn cài đặt, biên dịch và sử dụng
├── REPORT.md                       # Báo cáo khoa học & phân tích thực nghiệm chuyên sâu (kèm bảng số liệu & 8 biểu đồ)
├── include/
│   ├── block_header.hpp            # Cấu trúc BlockHeader80 chuẩn 80-byte, không gian Nonce uint64_t & ngưỡng Target256
│   ├── sha256.hpp                  # Lõi SHA-256 chuẩn FIPS 180-4, SHA-256d (Bitcoin) & tiền xử lý Midstate 64-byte đầu
│   ├── sha256_simd.hpp             # Giao diện băm song song 8 làn bằng #pragma omp simd (SoA) và AVX2 (__m256i)
│   ├── omp_cancel_compat.hpp       # Tương thích đa trình biên dịch cho #pragma omp cancel for & LLVM libomp KMP ABI
│   ├── miner.hpp                   # Động cơ đào đa chế độ, bộ đếm alignas(64) chống False Sharing & đo đạc vi kiến trúc
│   └── blockchain.hpp              # Giao dịch, Cây Merkle (kèm Merkle Proof O(log N)), Khối & Mini-Blockchain tự chỉnh độ khó
├── src/
│   ├── sha256.cpp                  # Hiện thực SHA-256 tuần tự và Midstate Scalar (vòng lịch thông điệp cuộn 16 từ)
│   ├── sha256_simd.cpp             # Hiện thực #pragma omp simd 8-way và AVX2 8-way (lọc vector không dấu 3 lệnh)
│   ├── miner.cpp                   # Các nhân đào OpenMP: Strided vs Chunked, Cancel vs Atomic, Static/Dynamic/Guided
│   ├── blockchain.cpp              # Hiện thực cây Merkle, kiểm tra giả mạo chuỗi khối & điều khiển phản hồi độ khó
│   ├── test_correctness.cpp        # Bộ kiểm thử tự động 847 phép kiểm chứng (miner_tests)
│   ├── main_benchmark.cpp          # Hệ thống đo đạc thực nghiệm 6 chuyên đề xuất dữ liệu CSV (miner_bench)
│   └── main_blockchain.cpp         # Ứng dụng mô phỏng Mini-Blockchain trực quan (miner_demo)
├── scripts/
│   └── generate_charts.py          # Công cụ dựng 8 biểu đồ khoa học độ phân giải cao (2x Supersampled PNG)
└── results/
    ├── *.csv                       # Dữ liệu đo thực nghiệm gốc (CSV)
    └── charts/
        └── fig1_*.png .. fig8_*.png # Hệ thống biểu đồ phân tích hiệu năng nhúng trong REPORT.md
```

---

## 2. Điểm Nhấn Kỹ Thuật Nổi Bật

1. **Phân chia Không gian Nonce `uint64_t` & Cơ chế Dừng Sớm (Early Termination)**:
   - Hỗ trợ cả chia bước nhảy vòng (**Cyclic Striding**: `tid, tid + P, ...`) và chia khối (**Chunking** qua `#pragma omp for`).
   - Đối chiếu thực nghiệm giữa **`#pragma omp cancel for`** (`OMP_CANCELLATION=true`, kết nối trực tiếp ABI `__kmpc_cancel` của LLVM `libomp` trên MSVC và directive chuẩn trên GCC/Clang) với cờ nguyên tử **`std::atomic<bool>`** (`memory_order_seq_cst` vs `memory_order_relaxed`) theo chu kỳ kiểm tra $K \in [1, 65536]$.
2. **Tối ưu Midstate trên Header 80-byte Chuẩn Bitcoin**:
   - Tiền xử lý một lần duy nhất trạng thái SHA-256 của khối 64 byte bất biến đầu tiên (`Version`, `DifficultyBits`, `PrevHash`, 28 byte đầu của `MerkleRoot`). Các luồng OpenMP chỉ nén khối 64 byte thứ hai chứa `Nonce`, giúp **tăng tốc 2.02–2.14 lần** trên Single SHA-256 và **1.56 lần** trên Double SHA-256d.
3. **Cô lập & Triệt tiêu Hiện tượng False Sharing (`alignas(64)`)**:
   - Đặt cấu trúc thống kê của mỗi luồng (`AlignedThreadStats`) nằm trọn trên một đường cache L1/L2 riêng biệt 64 byte (`static_assert(sizeof(AlignedThreadStats) == 64)`), kết hợp cộng dồn trên thanh ghi cục bộ để triệt tiêu lưu lượng vô hiệu hóa đường cache theo giao thức MESI.
4. **Song song Hóa 2 Tầng (OpenMP Multi-Threading + Vector SIMD 8-Way)**:
   - **Tầng 1**: Phân phối không gian Nonce lên toàn bộ các luồng phần cứng bằng OpenMP.
   - **Tầng 2a (`#pragma omp simd`)**: Vector hóa cấu trúc mảng song song 8 làn (Structure-of-Arrays).
   - **Tầng 2b (AVX2 `<immintrin.h>`)**: Tính đồng thời **8 mã băm SHA-256 trên một luồng** trong thanh ghi 256-bit `YMM` với kỹ thuật xoay tên thanh ghi (zero-move round rotation) và bộ lọc ngưỡng không dấu 3 lệnh (`vpmaxud` + `vpcmpeqd` + `vpmovmskb`).
5. **Khảo sát Lập lịch trên Kiến trúc CPU Lai (P-Core / E-Core) & Thread Affinity**:
   - Phân tích chi tiết `schedule(static)`, `schedule(dynamic, chunk_size)`, `schedule(guided)` và ảnh hưởng của `OMP_PROC_BIND` (`close`/`spread`) cùng `OMP_PLACES` (`cores`/`threads`) trên vi xử lý lai 24 nhân / 32 luồng.
6. **Mini-Blockchain Hoàn chỉnh**:
   - Tích hợp giao dịch Coinbase, cây nhị phân **Merkle Tree**, bằng chứng bao hàm **Merkle Proof** $O(\log N)$, kiểm định giả mạo sổ cái và bộ điều khiển **tự động tăng/giảm số bit 0 mục tiêu sau mỗi 5 block** theo hàm logarit $\Delta d = \text{round}(\log_2(T_{\text{target}} / T_{\text{avg}}))$.

---

## 3. Hướng dẫn Biên dịch & Chạy Thực nghiệm

### Trên Windows (PowerShell - Visual Studio 2022/2026 hoặc MinGW/Clang)

```powershell
# 1. Biên dịch toàn bộ 3 chương trình thực thi (Release + OpenMP LLVM + AVX2)
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Clean

# 2. Chạy bộ 847 kiểm thử đúng đắn (NIST FIPS 180-4, Bitcoin Genesis, SIMD, Merkle, Tamper)
$env:OMP_CANCELLATION = "true"
.\build\miner_tests.exe

# 3. Chạy mô phỏng Mini-Blockchain tự động điều chỉnh độ khó (mục tiêu 2.0 giây/block)
.\build\miner_demo.exe --blocks 20 --initial-diff 24 --target-time 2.0 --interval 5 --simulate-hashdrop

# 4. Chạy tự động toàn bộ 6 chuyên đề Benchmark + xuất CSV + vẽ lại 8 biểu đồ PNG
powershell -ExecutionPolicy Bypass -File .\run_benchmarks.ps1
```

### Trên Linux / macOS / WSL (GCC hoặc Clang hỗ trợ AVX2 & OpenMP 4.5+)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

OMP_CANCELLATION=true ./build/miner_tests
OMP_CANCELLATION=true ./build/miner_demo --blocks 20 --initial-diff 24 --target-time 2.0 --simulate-hashdrop
OMP_CANCELLATION=true ./build/miner_bench --suite all --out-dir results
python3 scripts/generate_charts.py 2.0
```

---

## 4. Báo cáo Phân tích Chuyên sâu

Toàn bộ cơ sở lý thuyết, phân tích vi kiến trúc, bảng số liệu thực nghiệm và biểu đồ trực quan được trình bày chi tiết trong tệp **[REPORT.md](REPORT.md)**.
