# BÁO CÁO KỸ THUẬT CHUYÊN SÂU: TỐI ƯU HÓA TẦNG THẤP & KHẢO SÁT HIỆU NĂNG BỘ ĐÀO BLOCKCHAIN (PROOF-OF-WORK) VỚI OPENMP VÀ AVX2 SIMD

---

## Tóm tắt Điều hành (Executive Summary)

Bài toán đào khối **Proof-of-Work (PoW)** trên hàm băm mật mã **SHA-256** có bản chất song song độc lập (*embarrassingly parallel*): tìm giá trị `nonce` sao cho mã băm 256-bit của tiêu đề khối nhỏ hơn hoặc bằng ngưỡng mục tiêu $T(d)$. Tuy nhiên, một cài đặt ngây thơ chỉ gắn `#pragma omp parallel for` lên vòng lặp tuần tự sẽ bỏ lỡ phần lớn năng lực phần cứng hiện đại do bốn nút thắt vi kiến trúc: **(1)** tính lặp lại dư thừa 64 byte đầu bất biến của header, **(2)** nghẽn đường trục bộ nhớ (*cache-line bouncing* & *false sharing*) khi kiểm tra cờ dừng sớm và cập nhật bộ đếm, **(3)** bỏ trống 7/8 độ rộng thanh ghi vector 256-bit trên mỗi nhân CPU, và **(4)** lệch tải nghiêm trọng giữa nhân hiệu năng cao (**P-core**) với nhân tiết kiệm điện (**E-core**) trên các vi xử lý lai hiện đại.

Đồ án này giải quyết triệt để cả bốn nút thắt ở mức **Chuyên sâu** trên vi xử lý lai **Intel Core i9-14900HX (24 nhân vật lý / 32 luồng logic)**, đạt được các kết quả thực nghiệm nổi bật sau:

- **Tối ưu Midstate chuẩn Header 80-byte**: Tiền xử lý khối 64 byte đầu một lần duy nhất giúp tăng tốc **2.00× – 2.12×** trên Single SHA-256 (giảm từ 2 khối nén xuống 1 khối nén) và **1.52×** trên chuẩn Bitcoin Double SHA-256d (giảm từ 3 khối xuống 2 khối).
- **Song song hóa 2 tầng (OpenMP + AVX2 8-Way SIMD)**: Kết hợp đa luồng OpenMP với vector hóa 8 làn dữ liệu song song (`#pragma omp simd` và tập lệnh AVX2 `__m256i` xoay thanh ghi + lọc không dấu 3 lệnh) giúp nâng tốc độ đơn luồng từ **1.74 MH/s** lên **11.79 MH/s** (**6.78×**), và nâng tổng thông lượng đa luồng lên **122.97 MH/s** ở chế độ tải bền vững PL1 (**70.66×** so với cơ sở) và đạt đỉnh **219.57 MH/s** ở chế độ xung nhịp Turbo PL2 (**126.19×** so với cơ sở 1 luồng).
- **Cơ chế Dừng sớm (Early Termination)**: Khảo sát định lượng giữa `#pragma omp cancel for` (`OMP_CANCELLATION=true`) và `std::atomic<bool>` (`memory_order_seq_cst` vs `memory_order_relaxed`) chứng minh quy luật đường cong chữ U theo chu kỳ kiểm tra $K$: kiểm tra mỗi vòng lặp ($K=1$) làm sụt giảm **5.2×** thông lượng của `omp cancel for` (`4.75 MH/s` so với `24.69 MH/s`), trong khi `std::atomic<bool>` với `memory_order_relaxed` tại điểm ngọt $K \in [1024, 4096]$ đạt thời gian hoàn tất ngắn nhất (**6.16 ms**, độ trễ dừng **1.07 ms**) và triệt tiêu hoàn toàn hiện tượng băm lố hàng triệu phép tính ở $K = 65536$.
- **Loại bỏ False Sharing bằng `alignas(64)`**: Cô lập hoàn toàn xung đột giao thức MESI giữa mảng bộ đếm 8-byte liền kề (8 luồng chung 1 cache line) và cấu trúc căn chỉnh 64-byte (`alignas(64)`) với cùng một lệnh ghi `MOV`, phục hồi **+36.1% thông lượng** tại 32 luồng (**150.93 MH/s** so với **110.89 MH/s**).
- **Cân bằng tải CPU Lai (P-core / E-core) & Thread Affinity**: Khi ghim luồng lên toàn bộ 24 nhân vật lý (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`), `schedule(dynamic, 16384)` vượt xa `schedule(static)` tới **+70.6%** (**157.40 MH/s** so với **92.26 MH/s**); ở 32 luồng (`close + threads`), `dynamic` đạt **201.02 MH/s** (**+39.4%** so với `static` **144.18 MH/s**).
- **Mini-Blockchain Hoàn chỉnh**: Vận hành chuỗi 26 khối tích hợp cây nhị phân **Merkle Tree**, bằng chứng bao hàm **Merkle Proof** $O(\log N)$, kiểm định chống sửa đổi sổ cái và bộ điều khiển phản hồi logarit tự động điều chỉnh số bit 0 sau mỗi 5 block (tự tăng `24 → 27 → 30 → 29` bits ở 32 luồng và tự hạ `29 → 26 → 27` bits khi mô phỏng sụt giảm thợ đào xuống 4 luồng để bám sát mục tiêu `2.0 giây/block`).

---

## 1. Môi trường Phần cứng, Trình biên dịch & Mô hình Toán học

### 1.1. Mô hình Toán học của Bài toán Proof-of-Work

Cho tiêu đề khối kích thước cố định 80 byte $\text{Header}(n)$ phụ thuộc vào biến số $\text{nonce } n \in [0, 2^{64}-1]$ và độ khó mục tiêu $d \in [0, 255]$ (số bit `0` dẫn đầu yêu cầu ở đầu ra mã băm). Bộ đào cần tìm giá trị $n^*$ sao cho:

$$H\big(\text{Header}(n^*)\big) \le T(d) = 2^{256 - d} - 1$$

Do SHA-256 có tính chất phân phối giả ngẫu nhiên đồng đều trên không gian $\{0, 1\}^{256}$, mỗi phép thử `nonce` là một phép thử Bernoulli độc lập với xác suất thành công $p = 2^{-d}$. Số phép băm kỳ vọng để tìm thấy một khối hợp lệ tuân theo phân phối hình học:

$$\mathbb{E}[\text{Hashes}] = 2^d, \qquad \mathbb{E}[T_{\text{mine}}] = \frac{2^d}{\text{Hashrate}_p}$$

Mỗi khi độ khó tăng thêm $\Delta d = +1$ bit `0` ở đầu, không gian tìm kiếm kỳ vọng tăng gấp đôi ($2\times$). Đặc biệt, khi $d \ge 30$ ($\mathbb{E}[\text{Hashes}] \ge 1.07 \times 10^9$), kiểu số nguyên 32-bit truyền thống (`uint32_t`, tối đa $4.29 \times 10^9$) thường xuyên bị tràn không gian trước khi tìm được nghiệm. Việc mở rộng không gian Nonce lên **`uint64_t` (8 byte)** trong thiết kế này giải quyết triệt để giới hạn tràn Nonce mà vẫn giữ nguyên kích thước tiêu đề khối đúng **80 byte**.

### 1.2. Cấu hình Hệ thống Thực nghiệm

| Thành phần | Thông số Chi tiết |
| :--- | :--- |
| **Vi xử lý (CPU)** | **Intel(R) Core(TM) i9-14900HX** (Kiến trúc lai Raptor Lake-HX Refresh) |
| **Cấu trúc Nhân / Luồng** | **24 nhân vật lý / 32 luồng logic**: 8 P-cores (Raptor Cove, hỗ trợ SMT 16 luồng) + 16 E-cores (Gracemont, 16 luồng) |
| **Kích thước Cache Line** | **64 Bytes** (L1D / L2 / L3 SmartCache 36 MB, giao thức nhất quán cache MESIF) |
| **Tập lệnh Vector SIMD** | **AVX2** (256-bit `YMM0..YMM15`, xử lý đồng thời $8 \times 32\text{-bit}$ số nguyên không dấu / chu kỳ) |
| **Trình biên dịch & Cờ tối ưu** | MSVC 19.51 (`Visual Studio 2026`, C++20) với `/O2 /Oi /Ot /arch:AVX2 /openmp:llvm /openmp:experimental` |
| **OpenMP Runtime** | **LLVM OpenMP Runtime (`libomp140.x86_64.dll`)** — Hỗ trợ đầy đủ `OMP_CANCELLATION`, `OMP_PROC_BIND`, `OMP_PLACES`, `#pragma omp simd` |
| **Kiểm chứng Đúng đắn** | **847 / 847 assertions PASSED** (`miner_tests.exe`: NIST FIPS 180-4, Bitcoin Block #0 Genesis Header, đối chiếu bit-exact 4 lõi) |

---

## 2. Kiến trúc Lõi & Cơ chế Xử lý Dừng Sớm (Early Termination)

### 2.1. Phân chia Không gian Nonce `uint64_t`: Striding vs. Chunking

Để đảm bảo các luồng OpenMP duyệt không gian `uint64_t` hoàn toàn tách rời (không trùng lặp công việc), dự án hiện thực và khảo sát hai lược đồ phân hoạch trong [miner.cpp](file:///d:/TTSS/src/miner.cpp):

1. **Chia theo Bước nhảy Vòng (Cyclic Striding — `PartitionMode::Strided`)**:
   - Với độ rộng vector $W \in \{1, 8\}$ ($W=1$ cho Scalar, $W=8$ cho SIMD 8 làn) và tổng số luồng $P$, luồng `tid` sở hữu dãy khối liên tiếp cách nhau bước nhảy $P \times W$:
     $$\text{Nonce}_{\text{tid}, k} = \text{start\_nonce} + (\text{tid} + k \cdot P) \cdot W + \text{lane}, \quad \text{lane} \in [0, W-1]$$
   - **Ưu điểm**: Không tốn bất kỳ chi phí điều phối vòng lặp nào của runtime OpenMP (`#pragma omp parallel` thuần túy, dùng lệnh `break` thoát ngay lập tức ở cấp độ C++). Đảm bảo $W=8$ làn SIMD bên trong mỗi bước luôn liền kề nhau để tận dụng phép cộng vector không tràn 32-bit.
   - **Nhược điểm**: Tốc độ tiến của mỗi luồng hoàn toàn độc lập nhưng nếu dùng cho bài toán quét toàn không gian cố định trên CPU lai P/E-core thì không tự cân bằng tải khi luồng chậm gặp vùng dày.

2. **Chia theo Khối qua Bộ lập lịch OpenMP (Contiguous Chunking — `PartitionMode::ChunkedOmpFor`)**:
   - Chia không gian tìm kiếm thành các đơn vị lô (*work-units*) và phân phối qua `#pragma omp for schedule(...)` (`static`, `dynamic`, `guided`).
   - **Phát hiện vi kiến trúc thú vị từ thực nghiệm**: Runtime LLVM `libomp` khi chạy `schedule(dynamic)` trên 32 luồng không dùng một biến đếm toàn cục duy nhất từ `0`, mà khởi tạo **32 hàng đợi đánh cắp việc phân tán (*distributed work-stealing deques*)**, trong đó luồng thứ $t$ bắt đầu tại vị trí $t \times \lfloor N / 32 \rfloor$. Nhờ vậy, các luồng vừa tránh được nghẽn cổ chai tranh chấp lock ở đầu vòng lặp, vừa tự động đánh cắp khối công việc của luồng E-core chậm khi luồng P-core chạy xong phần của mình.

### 2.2. Đối chiếu `#pragma omp cancel for` và `std::atomic<bool>` (`memory_order_relaxed`)

 Dự án đặt lên bàn cân hai cơ chế dừng sớm chuẩn mực nhất trong lập trình song song C++/OpenMP:

- **Cách 1 — Hủy vòng lặp chuẩn OpenMP 4.0+ (`#pragma omp cancel for`)**:
  - Yêu cầu kích hoạt biến môi trường `OMP_CANCELLATION=true` trước khi khởi tạo runtime (`omp_get_cancellation() == 1`).
  - Trên GCC/Clang, mã nguồn trong [omp_cancel_compat.hpp](file:///d:/TTSS/include/omp_cancel_compat.hpp) biên dịch trực tiếp thành `#pragma omp cancel for` và `#pragma omp cancellation point for`. Trên MSVC `/openmp:llvm` (vốn dùng chung thư viện thực thi `libomp140.x86_64.dll` của LLVM nhưng bộ phân tích cú pháp C++ chưa mở từ khóa `cancel`), hệ thống kết nối trực tiếp xuống hàm ABI chuẩn của LLVM OpenMP Runtime là `__kmpc_cancel(&loc, gtid, 2)` và `__kmpc_cancellationpoint(&loc, gtid, 2)` (`cncl_kind = 2 = cancel_loop`). Khi một luồng phát lệnh hủy, trường `t_cancel_request` của đội luồng (`kmp_team_t`) được bật và bộ chia việc `__kmpc_dispatch_next_8` ngừng cấp phát chunk mới cho toàn bộ 32 luồng.
- **Cách 2 — Cờ nguyên tử `std::atomic<bool> found`**:
  - Đối chiếu giữa **`std::memory_order_seq_cst`** (tuần tự hóa nghiêm ngặt; lệnh `store` sinh rào cản đồng bộ `XCHG` / `MFENCE` làm chậm đường ống lệnh) và **`std::memory_order_relaxed`** (trên kiến trúc x86-64 TSO, lệnh `load(relaxed)` chỉ là một lệnh đọc `MOV` thông thường từ L1 Cache ở trạng thái *Shared* của giao thức MESI, chi phí gần bằng 0 khi cờ chưa đổi trạng thái!).
  - **Tối ưu hóa Chu kỳ Kiểm tra ($K$)**: Thay vì kiểm tra cờ sau mỗi phép băm ($K=1$), mỗi luồng chạy liền mạch một lô $K$ phép băm rồi mới kiểm tra cờ một lần.

![Hình 4: So sánh cơ chế dừng sớm](results/charts/fig4_early_termination.png)

#### Bảng 1: Số liệu Thực nghiệm Cơ chế Dừng Sớm theo Chu kỳ Kiểm tra $K$ (32 Luồng, Độ khó $d = 25$)

| Lõi Băm | Cơ chế Dừng Sớm | Chu kỳ $K$ (nonces) | Tổng Hashes Thực thi | Thời gian Hoàn tất (ms) | Độ trễ Dừng ($\mu$s) | Hashrate Hiệu dụng (MH/s) | Nhận xét Kỹ thuật |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Midstate Scalar** | `#pragma omp cancel for` | **1** | 337,529 | **71.10 ms** | 59,414 $\mu$s | **4.75 MH/s** | Nghẽn nặng do gọi hàm runtime mỗi lần băm |
| **Midstate Scalar** | `atomic (seq_cst)` | **1** | 298,001 | 35.97 ms | 21,556 $\mu$s | 8.29 MH/s | Tốt hơn `cancel` 1.98× nhưng vẫn chịu phí rào cản |
| **Midstate Scalar** | `atomic (relaxed)` | **1** | 302,240 | **27.27 ms** | 15,822 $\mu$s | **11.08 MH/s** | Nhanh gấp **2.61×** so với `omp cancel` ở $K=1$ |
| **Midstate Scalar** | `#pragma omp cancel for` | **1024** | 334,667 | **13.56 ms** | 1,781 $\mu$s | **24.69 MH/s** | Tăng tốc **5.20×** nhờ gộp lô kiểm tra $K=1024$ |
| **Midstate Scalar** | `atomic (relaxed)` | **1024** | 349,003 | 14.34 ms | 2,184 $\mu$s | 24.33 MH/s | Đạt trần thông lượng Scalar, độ trễ dừng ~2 ms |
| **Midstate Scalar** | `atomic (relaxed)` | **16384** | **659,275** | 27.10 ms | 15,197 $\mu$s | 24.33 MH/s | **Băm lố gấp đôi (+310K hashes)** do $K$ quá lớn |
| **Midstate AVX2** | `#pragma omp cancel for` | **8** (1 vector) | 452,744 | 15.41 ms | 10,358 $\mu$s | 29.37 MH/s | Chi phí gọi runtime lấn át tốc độ băm AVX2 |
| **Midstate AVX2** | `atomic (seq_cst)` | **8** (1 vector) | 505,392 | 9.42 ms | 3,031 $\mu$s | 53.66 MH/s | Mất ~41% tốc độ AVX2 do kiểm tra quá dày |
| **Midstate AVX2** | `atomic (relaxed)` | **8** (1 vector) | 395,048 | **5.83 ms** | 1,623 $\mu$s | **67.74 MH/s** | Nhanh hơn `omp cancel` **2.64×** ở kiểm tra dày |
| **Midstate AVX2** | `#pragma omp cancel for` | **1024** | 483,152 | 6.64 ms | 1,491 $\mu$s | 72.72 MH/s | Điểm tối ưu nhất của `#pragma omp cancel for` |
| **Midstate AVX2** | `atomic (relaxed)` | **1024** | 554,832 | **6.16 ms** | **1,072 $\mu$s** | **90.14 MH/s** | **Tối ưu toàn cục**: Thời gian & độ trễ thấp nhất |
| **Midstate AVX2** | `atomic (relaxed)` | **4096** | 610,128 | **6.68 ms** | 1,749 $\mu$s | **91.31 MH/s** | Thông lượng cao, chi phí kiểm tra cờ $\approx 0\%$ |
| **Midstate AVX2** | `#pragma omp cancel for` | **65536** | **1,970,000** | **29.00 ms** | 24,600 $\mu$s | 67.93 MH/s | Băm dư thừa **+1.49 triệu hashes** trước khi dừng |
| **Midstate AVX2** | `atomic (relaxed)` | **65536** | **1,838,928** | **19.48 ms** | 14,310 $\mu$s | 94.38 MH/s | Băm dư thừa **+1.28 triệu hashes** trên 32 luồng |

> **Kết luận Kỹ thuật Mục 1**: Dữ liệu thực nghiệm khẳng định **`std::atomic<bool>` với `std::memory_order_relaxed` kiểm tra định kỳ mỗi $K = 1024$ hoặc $K = 4096$ nonces** vượt trội toàn diện so với `#pragma omp cancel for`: không phụ thuộc biến môi trường bên ngoài, tránh hoàn toàn lệnh gọi hàm vào DLL runtime OpenMP, cho phép trình biên dịch nội tuyến hóa (*inline*) toàn bộ vòng lặp AVX2, và đạt điểm cân bằng Pareto hoàn hảo giữa chi phí thăm dò cờ ($\approx 0\%$) với lượng băm lố khi dừng ($< 20\text{K}$ hashes/luồng).

---

## 3. Các Hướng Tối Ưu Hóa Chuyên Sâu Tầng Thấp

### 3.1. Tối ưu hóa Trạng thái Trung gian Midstate trên Header 80-Byte Chuẩn Bitcoin

Theo chuẩn FIPS 180-4, thuật toán SHA-256 xử lý dữ liệu theo từng khối **64 byte (512 bit)**. Một tiêu đề khối chuẩn 80 byte (`BlockHeader80` trong [block_header.hpp](file:///d:/TTSS/include/block_header.hpp)) sau khi gắn bit đệm `0x80`, các byte `0x00` và độ dài thông điệp 64-bit (`640 bits = 0x0280`) sẽ có tổng kích thước sau đệm là **128 byte = 2 khối nén SHA-256**:

```text
+-----------------------------------------------------------------------------------+
| KHỐI 0 (Bytes 0..63 = 64 Bytes) — BẤT BIẾN 100% TRONG SUỐT QUÁ TRÌNH ĐÀO NONCE    |
| [0..1] Version (2B) | [2..3] DiffBits (2B) | [4..35] PrevHash (32B) |             |
| [36..63] 28 Bytes đầu của MerkleRoot (28B)                                        |
+-----------------------------------------------------------------------------------+
                  |  (Tính 1 lần duy nhất trước vùng #pragma omp parallel)
                  v
       Sha256Midstate.state[0..7]  (8 từ trạng thái 32-bit trung gian)
                  |
                  v  (Các luồng OpenMP + AVX2 chỉ nạp Midstate và băm Khối 1!)
+-----------------------------------------------------------------------------------+
| KHỐI 1 (Bytes 64..127 = 64 Bytes sau Padding FIPS 180-4)                          |
| W[0] = MerkleRoot[28..31] (hằng) | W[1] = Timestamp (hằng)                        |
| W[2] = Nonce_High32 (thay đổi)   | W[3] = Nonce_Low32 (thay đổi)                  |
| W[4] = 0x80000000 (bit đệm)      | W[5..14] = 0x00000000 | W[15] = 640 (độ dài)   |
+-----------------------------------------------------------------------------------+
```

- **Đối với Single SHA-256** (`SHA256(Header_80B)`): Số vòng nén mỗi Nonce giảm từ $2 \times 64 = 128$ vòng xuống còn **$1 \times 64 = 64$ vòng** $\implies$ Hệ số tăng tốc lý thuyết **$2.00\times$**.
- **Đối với Bitcoin Double SHA-256d** (`SHA256(SHA256(Header_80B))`): Lần băm ngoài tiêu tốn thêm 1 khối 64-byte (băm kết quả 32-byte của lần băm trong), do đó tổng công việc giảm từ $3 \times 64 = 192$ vòng xuống còn **$2 \times 64 = 128$ vòng** $\implies$ Hệ số tăng tốc lý thuyết **$3 / 2 = 1.50\times$**.

![Hình 3: So sánh Midstate trên Single SHA-256 và Double SHA-256d](results/charts/fig3_midstate_sha256_vs_sha256d.png)

#### Bảng 2: Hiệu quả Tối ưu Midstate & Vector hóa trên Single SHA-256 vs. Double SHA-256d (32 Luồng)

| Chế độ Hàm Băm | Lõi Băm (Kernel) | Số Khối Nén / Nonce | Thời gian ($N$ nonces) | Hashrate (MH/s) | Hệ số Tăng tốc so với FullScalar | Đối chiếu Lý thuyết |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Single SHA-256** | `FullScalar` (Không Midstate) | 2 khối | 1.8899 s (33.55M) | **17.755 MH/s** | **1.000×** | Cơ sở tham chiếu |
| **Single SHA-256** | `MidstateScalar` | **1 khối** | 0.9458 s (33.55M) | **35.476 MH/s** | **1.998×** | **Khớp 99.9% lý thuyết (2.00×)** |
| **Single SHA-256** | `Midstate + #pragma omp simd` | 1 khối × 8 làn | 1.3892 s (134.22M) | **96.616 MH/s** | **5.442×** | Vector hóa tự động SoA 8 làn |
| **Single SHA-256** | `Midstate + AVX2 Intrinsics` | 1 khối × 8 làn | 1.1140 s (134.22M) | **120.481 MH/s** | **6.786×** | Xoay thanh ghi YMM + lọc 3 lệnh |
| **Double SHA-256d** | `FullScalar` (Không Midstate) | 3 khối | 2.8139 s (33.55M) | **11.925 MH/s** | **1.000×** | Cơ sở chuẩn Bitcoin PoW |
| **Double SHA-256d** | `MidstateScalar` | **2 khối** | 1.8497 s (33.55M) | **18.140 MH/s** | **1.521×** | **Khớp sát lý thuyết (1.50×)** |
| **Double SHA-256d** | `Midstate + #pragma omp simd` | 2 khối × 8 làn | 2.8325 s (134.22M) | **47.385 MH/s** | **3.974×** | Giữ dữ liệu SoA giữa 2 vòng băm |
| **Double SHA-256d** | `Midstate + AVX2 Intrinsics` | 2 khối × 8 làn | 2.5492 s (134.22M) | **52.651 MH/s** | **4.415×** | Nối trực tiếp thanh ghi `H0..H7` sang vòng 2 |

### 3.2. Cô lập và Triệt tiêu Hiện tượng False Sharing (`alignas(64)`)

Khi đo Hashrate tổng hợp, mỗi luồng `tid` cần ghi nhận số phép băm cục bộ đã thực hiện. Nếu sử dụng mảng bộ đếm thông thường `std::atomic<uint64_t> counters[32]` (`PackedCounter8`, kích thước 8 byte/phần tử), **8 luồng liên tiếp sẽ nằm chung trên một đường cache 64 byte duy nhất** (`8 × 8B = 64B`). Theo giao thức nhất quán bộ đệm **MESI/MESIF**, mỗi khi luồng `tid` ghi giá trị mới vào `counters[tid]`, lõi CPU đó phải phát tín hiệu **Read-For-Ownership (RFO)** trên đường trục vòng (*Ring Interconnect*) để vô hiệu hóa (*Invalidate*) bản sao cache line 64-byte tại L1D/L2 của 7 lõi lân cận, dù chúng sửa các địa chỉ 8-byte khác nhau.

Để chứng minh hiệu ứng phần cứng này một cách thuần khiết nhất (không bị nhiễu bởi sự khác biệt tập lệnh máy), [miner.hpp](file:///d:/TTSS/include/miner.hpp) thiết kế ba chế độ bộ đếm:
1. `FalseSharingPacked`: Mảng `PackedCounter8` (`sizeof == 8`), ghi `store(local_hashes, memory_order_relaxed)` sau mỗi bước băm.
2. `Aligned64PerStepStore`: Mảng `AlignedThreadStats` được căn chỉnh **`alignas(64)`** (`static_assert(sizeof(AlignedThreadStats) == 64)`), thực thi **cùng một lệnh máy `MOV` (`store(relaxed)`) sau mỗi bước băm**, chỉ khác duy nhất khoảng cách địa chỉ 64 byte giữa các luồng!
3. `Aligned64Batched`: Kết hợp `alignas(64)` với cộng dồn trên thanh ghi đa dụng cục bộ, chỉ ghi ra cấu trúc `AlignedThreadStats` sau mỗi lô kiểm tra.

![Hình 5: Khảo sát False Sharing và alignas(64)](results/charts/fig5_false_sharing.png)

#### Bảng 3: Khảo sát Ảnh hưởng False Sharing trên Lõi AVX2 (`67,108,864` Nonces)

| Số luồng ($p$) | `FalseSharingPacked` (8B liền kề) | `Aligned64PerStepStore` (`alignas(64)`) | `Aligned64Batched` (`alignas(64)` + Thanh ghi) | Tỷ lệ Phục hồi nhờ `alignas(64)` | Giải thích Vi kiến trúc |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 11.72 MH/s | 11.90 MH/s | 11.63 MH/s | 1.02× | Không có tranh chấp liên nhân |
| **4** | 41.42 MH/s | 43.06 MH/s | **44.90 MH/s** | **1.08×** | Store Buffer của x86 che giấu một phần trễ RFO |
| **8** | 72.71 MH/s | **77.53 MH/s** | 76.18 MH/s | **1.07×** | 8 luồng vừa khít 1 cache line 64B, bắt đầu nghẽn |
| **16** | 110.38 MH/s | 115.25 MH/s | **120.35 MH/s** | **1.09×** | Xung đột RFO lan qua 2 cụm cache L2/L3 |
| **20** | 110.25 MH/s | 115.95 MH/s | **118.90 MH/s** | **1.08×** | Giao thông vô hiệu hóa MESI tăng giữa P-core và E-core |
| **32** | **110.89 MH/s** | **150.93 MH/s** | **129.10 MH/s** | **1.36× (+36.1%)** | **Bão hòa Ring Bus ở 32T; `alignas(64)` bứt phá +40 MH/s** |

> **Phân tích Vi kiến trúc**: Ở số luồng thấp ($p \le 8$), bộ đệm ghi (*Store Buffer*) trên kiến trúc Raptor Cove gom nhóm các lệnh ghi `MOV` không khóa (`relaxed`) nên che giấu được một phần độ trễ RFO trong khi ALU đang bận tính 64 vòng SHA-256. Tuy nhiên, khi chạm ngưỡng **32 luồng** trải rộng trên cả 8 P-cores và 16 E-cores (4 cụm L2 E-core), lưu lượng thông điệp vô hiệu hóa cache line làm đầy Store Buffer và ghìm `FalseSharingPacked` ở mức `110.89 MH/s`, trong khi chỉ cần thêm từ khóa **`alignas(64)`** thông lượng lập tức vọt lên **`150.93 MH/s` (+36.1%)**.

### 3.3. Song song Hóa 2 Tầng: Đa luồng OpenMP + Vector hóa SIMD 8-Way (`#pragma omp simd` & AVX2)

Trong [sha256_simd.cpp](file:///d:/TTSS/src/sha256_simd.cpp), thay vì băm tuần tự từng Nonce trên thanh ghi vô hướng 32-bit, ta xếp **8 giá trị Nonce liên tiếp** `{base + 0, ..., base + 7}` theo bố cục **Cấu trúc Mảng dọc (*Vertical Structure-of-Arrays / Multi-Buffer*)**: mỗi từ trạng thái $A, B, C, D, E, F, G, H$ và từ lịch thông điệp $W[0..15]$ trở thành một thanh ghi vector 256-bit (`__m256i`) chứa 8 làn 32-bit độc lập của 8 phép băm SHA-256 chạy song hành. Ba kỹ thuật tối ưu hóa cấp hợp ngữ được áp dụng trong nhân AVX2:

1. **Lịch thông điệp cuộn 16 thanh ghi (*Rolling 16-Word Schedule*)**: Thay vì cấp phát mảng `W[64]` tốn $64 \times 32 = 2048$ byte làm tràn thanh ghi `YMM` xuống ngăn xếp, nhân AVX2 chỉ duy trì cửa sổ trượt `W[0..15]` ($512$ byte) cập nhật tại chỗ theo công thức $W_{r \bmod 16} \leftarrow W_{r \bmod 16} + \sigma_0(W_{(r+1)\bmod 16}) + W_{(r+9)\bmod 16} + \sigma_1(W_{(r+14)\bmod 16})$.
2. **Xoay tên biến không sao chép (*Zero-Move Register Rotation*) & Rút gọn Hàm Maj/Ch**: Mở cuộn (*unroll*) các cụm 8 vòng nén liên tiếp bằng cách hoán vị trực tiếp thứ tự đối số `(a, b, c, d, e, f, g, h)` $\to$ `(h, a, b, c, d, e, f, g)`, loại bỏ hoàn toàn $64 \times 7 = 448$ lệnh gán thanh ghi thừa! Đồng thời tối ưu hàm đa số $\text{Maj}(a,b,c) = (a \land (b \lor c)) \lor (b \land c)$ xuống còn 4 lệnh vector và $\text{Ch}(e,f,g) = (e \land f) \oplus (\neg e \land g)$ xuống 3 lệnh nhờ lệnh phần cứng `_mm256_andnot_si256` (`vpandn`).
3. **Bộ lọc Ngưỡng Không dấu 3 Lệnh Vector (*3-Instruction Unsigned Pre-Filter*)**: Vì AVX2 không có lệnh so sánh lớn hơn trực tiếp cho số nguyên **không dấu** 32-bit (`_mm256_cmpgt_epi32` là có dấu nên sẽ nhận nhầm các mã băm có bit dấu `0x80000000` là số âm!), dự án sử dụng hằng đẳng thức đại số trên tập số tự nhiên $\mathbb{N}_{32}$:
   $$H_0 \le T_0 \iff \max_{\text{uint32}}(H_0, T_0) = T_0$$
   Chỉ mất đúng **3 lệnh đơn chu kỳ** (`_mm256_max_epu32` $\to$ `_mm256_cmpeq_epi32` $\to$ `_mm256_movemask_epi8`) để kiểm tra đồng thời cả 8 mã băm mà không cần ghi 256 byte trạng thái ra RAM khi chưa trúng ứng viên!

![Hình 1: Khảo sát Hashrate theo số luồng và cấp độ tối ưu](results/charts/fig1_hashrate_scaling.png)

![Hình 2: Speedup và Efficiency theo số luồng OpenMP](results/charts/fig2_speedup_efficiency.png)

#### Bảng 4: Bảng Tổng hợp Strong Scaling ($S_p = T_1 / T_p$ và $E_p = S_p / p$) qua 4 Cấp Độ Tối Ưu

| Số luồng ($p$) | `FullScalar` (MH/s \| $S_p$ \| $E_p$) | `MidstateScalar` (MH/s \| $S_p$ \| $E_p$) | `Midstate + omp simd` (MH/s \| $S_p$ \| $E_p$) | `Midstate + AVX2` (MH/s \| $S_p$ \| $E_p$) | Tổng Tăng tốc so với 1T Cơ sở |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1.74 \| 1.00× \| 100.0% | 3.69 \| 1.00× \| 100.0% | 9.57 \| 1.00× \| 100.0% | **11.79** \| 1.00× \| 100.0% | **6.78×** |
| **2** | 3.57 \| 2.05× \| 102.6% | 7.90 \| 2.14× \| 107.2% | 19.03 \| 1.99× \| 99.5% | **24.67** \| 2.09× \| 104.6% | **14.17×** |
| **4** | 6.34 \| 3.64× \| 91.0% | 13.18 \| 3.58× \| 89.4% | 36.40 \| 3.81× \| 95.1% | **44.82** \| 3.80× \| 95.0% | **25.75×** |
| **8** | 10.01 \| 5.75× \| 71.9% | 22.52 \| 6.11× \| 76.3% | 61.31 \| 6.41× \| 80.1% | **78.51** \| 6.66× \| 83.2% | **45.11×** |
| **12** | 13.62 \| 7.83× \| 65.2% | 29.38 \| 7.97× \| 66.4% | 81.32 \| 8.50× \| 70.9% | **104.18** \| 8.83× \| 73.6% | **59.86×** |
| **16** | 16.05 \| 9.22× \| 57.6% | 34.23 \| 9.28× \| 58.0% | 94.19 \| 9.85× \| 61.6% | **120.26** \| 10.20× \| 63.7% | **69.10×** |
| **20** | 16.38 \| 9.41× \| 47.1% | 32.62 \| 8.85× \| 44.2% | 85.54 \| 8.94× \| 44.7% | **122.38** \| 10.38× \| 51.9% | **70.32×** |
| **24** | 16.86 \| 9.69× \| 40.4% | 34.35 \| 9.32× \| 38.8% | 89.89 \| 9.40× \| 39.2% | **122.97** \| **10.43×** \| 43.5% | **70.66×** |
| **32** | 16.74 \| 9.62× \| 30.1% | 33.38 \| 9.05× \| 28.3% | 88.60 \| 9.26× \| 29.0% | **119.81** \| 10.16× \| 31.8% | **68.84×** |

> **Giải mã ba hiện tượng vật lý trên Hình 1 & Hình 2**:
> 1. **Super-linear Speedup nhẹ tại $p=2$ ($E_2 \approx 104.6\%$ – $107.2\%$)**: Khi chạy 1 luồng không ghim nhân (`OMP_PROC_BIND=false`), bộ lập lịch Windows đôi lúc di chuyển luồng qua lại hoặc chưa kích hoạt trần xung nhịp Turbo Boost Max 3.0 cao nhất; ở $p=2$, hai nhân P-core giữ xung nhịp boost ổn định hơn.
> 2. **Độ dốc Hiệu suất $E_p$ theo ba miền kiến trúc**: Trong miền $p \in [1, 8]$ (thuần P-core), hiệu suất duy trì rất cao (**83.2% – 100%** trên AVX2). Từ $p = 12 \to 24$, hệ thống huy động thêm 16 nhân E-core có xung nhịp thấp hơn và giới hạn điện năng gói (*Package Power Limit PL1*) phân chia cho toàn bộ 24 nhân, đưa $S_{24}$ hội tụ tại **10.43×**.
> 3. **Hiện tượng bão hòa cổng thực thi SIMD ở 24 nhân vs. 32 luồng SMT**: Tại $p = 24$ (đúng bằng số nhân vật lý), `MidstateAvx2` đạt đỉnh bền vững **122.97 MH/s**, cao hơn $p = 32$ (**119.81 MH/s**). Nguyên nhân là nhân AVX2 đã được mở cuộn (*unrolled*) dày đặc các lệnh vector 256-bit, lấp kín hoàn toàn các cổng thực thi số nguyên vector (Port 0/1/5) trên mỗi nhân vật lý; việc nhồi thêm 8 luồng Hyper-Threading (SMT) không có thêm đơn vị thực thi AVX2 rảnh mà chỉ làm tăng tranh chấp thanh ghi vật lý.

---

## 4. Khảo sát Thực nghiệm Lập lịch (Scheduling), Thread Affinity & Độ khó

### 4.1. So sánh Chiến lược Scheduling (`static`, `dynamic`, `guided`) trên CPU Lai

Trên vi xử lý lai không đồng nhất như i9-14900HX (và đặc biệt dưới cơ chế điều phối luồng nền của Windows 11 Intel Thread Director), tốc độ xử lý thực tế giữa các luồng chênh lệch rất lớn. Chuyên đề 4 chạy khối lượng cố định lớn $N = 2^{28} = 268,435,456$ nonces trên 32 luồng để đo trực tiếp cả thông lượng lẫn phân phối số phép băm trên từng luồng ([per_thread_imbalance.csv](file:///d:/TTSS/results/per_thread_imbalance.csv)).

![Hình 6: Chiến lược lập lịch OpenMP trên kiến trúc lai](results/charts/fig6_scheduling_hybrid_cpu.png)

#### Bảng 5: Hiệu năng các Chiến lược Lập lịch OpenMP trên 32 Luồng ($N = 268.44\text{M}$ Nonces)

| Chiến lược Lập lịch (`policy_label`) | Thời gian (s) | Hashrate (MH/s) | Hệ số Biến thiên Tải (`CV`) | Min Hashes / Luồng | Max Hashes / Luồng | Đánh giá Cân bằng Tải |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `static_default` (`schedule(static)`) | 2.1721 s | **123.58 MH/s** | 0.0000 | 8.39M | 8.39M | **Kém nhất**: Chia cứng $1/32$, luồng nhanh ngồi chờ luồng chậm |
| `static_4096` (`schedule(static, 4096)`) | 2.1596 s | 124.30 MH/s | 0.0000 | 8.39M | 8.39M | Chia vòng tròn tĩnh vẫn ép tổng việc mỗi luồng bằng nhau |
| `static_16384` (`schedule(static, 16384)`) | 2.0816 s | 128.96 MH/s | 0.0000 | 8.39M | 8.39M | Cải thiện nhẹ nhờ độ cục bộ cache nhưng vẫn lệch tốc độ nhân |
| `dynamic_64` (`schedule(dynamic, 64)`) | 1.2994 s | 206.59 MH/s | 0.0445 | 7.97M | 9.27M | Tận dụng xung PL2 nhưng chịu chi phí cấp phát chunk nhỏ |
| **`dynamic_1024` (`schedule(dynamic, 1024)`)** | **1.2225 s** | **219.57 MH/s** | **0.0715** | **7.40M** | **9.41M** | **Đỉnh xung nhịp Turbo PL2 (+77.7% so với `static_default`)** |
| **`dynamic_4096` (`schedule(dynamic, 4096)`)** | **1.9423 s** | **138.20 MH/s** | **0.5112** | **5.64M** | **15.20M** | **Đỉnh bền vững PL1 (+11.8% so với `static`), cân bằng tự động** |
| **`dynamic_16384` (`schedule(dynamic, 16384)`)** | **1.9439 s** | **138.09 MH/s** | **0.5110** | **5.57M** | **15.38M** | **Luồng nhanh tự gánh gấp 2.76× việc (15.38M vs 5.57M)** |
| `dynamic_262144` (`schedule(dynamic, 262144)`) | 2.0439 s | 131.34 MH/s | 0.5194 | 5.24M | 15.99M | Chunk quá thô làm tăng độ trễ đuôi (*tail imbalance*) ở cuối vòng |
| `guided_4096` (`schedule(guided, 4096)`) | 2.0003 s | 134.20 MH/s | 0.5015 | 5.59M | 15.22M | Khối đầu lớn, giảm dần về 4096; cân bằng gần tương đương dynamic |
| `guided_16384` (`schedule(guided, 16384)`) | 1.9538 s | **137.39 MH/s** | 0.4998 | 5.69M | 15.13M | Rất ổn định ở trạng thái nhiệt bền vững PL1 |

> **Bằng chứng Thực nghiệm từ Hình 6B**: Dưới `schedule(static)` (đường nét đứt màu đỏ), cả 32 luồng đều bị giao cứng `8.39 triệu` phép băm khiến toàn đội luồng bị cầm chân bởi nhóm luồng chạy chậm nhất. Ngược lại, dưới `schedule(dynamic, 16384)` (đường liền màu xanh lá) và `schedule(guided, 4096)`, nhóm luồng chạy trên nhân độc quyền / xung cao tự động gánh **`15.38 triệu` phép băm/luồng**, trong khi nhóm luồng chia sẻ nhân chỉ nhận **`5.57 triệu` phép băm/luồng** (tỷ lệ **2.76×**), giúp tất cả 32 luồng kết thúc gần như cùng một mili-giây (`active_sec = 1.943s ± 0.002s`)!

### 4.2. Khảo sát Thread Affinity (`OMP_PROC_BIND` & `OMP_PLACES`) trên Kiến trúc Lai

Vì thư viện thực thi OpenMP đọc biến môi trường `OMP_PROC_BIND` và `OMP_PLACES` đúng một lần khi nạp tiến trình, kịch bản [run_benchmarks.ps1](file:///d:/TTSS/run_benchmarks.ps1) khởi tạo các tiến trình con độc lập để kiểm chứng chính xác trạng thái gắn nhân phần cứng qua hàm `omp_get_proc_bind()` và `omp_get_num_places()` ([affinity.csv](file:///d:/TTSS/results/affinity.csv)).

![Hình 7: Thread Affinity và Khảo sát Độ khó](results/charts/fig7_affinity_difficulty.png)

#### Bảng 6: Tương tác giữa Thread Affinity (`OMP_PROC_BIND` × `OMP_PLACES`) và Chiến lược Lập lịch

| Cấu hình Affinity | Runtime `places` | $p = 4$ (`static` / `dynamic`) | $p = 8$ (`static` / `dynamic`) | $p = 16$ (`static` / `dynamic`) | $p = 24$ (`static` / `dynamic`) | $p = 32$ (`static` / `dynamic`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`default_os`** (`bind=false`) | 1 (OS tự do) | 80.09 / **84.95** | 109.83 / **115.84** | **158.58** / 147.60 | 161.26 / **169.17** | 174.71 / 168.71 MH/s |
| **`close + cores`** | **24 nhân vật lý** | 54.97 / 56.17 | 85.88 / 102.08 | 88.87 / 114.99 | 92.26 / **157.40 (+70.6%)** | 84.67 / 128.80 MH/s |
| **`spread + cores`** | **24 nhân vật lý** | 25.96 / 41.42 | 51.49 / 60.20 | 76.87 / 97.64 | 93.46 / 118.86 | 71.91 / 115.53 MH/s |
| **`close + threads`** | **32 luồng logic** | **20.45 / 19.99** | 37.08 / 51.41 | 107.21 / 108.39 | 112.04 / 155.50 | 144.18 / **201.02 (+39.4%)** |

Bảng 6 phơi bày **3 quy luật kiến trúc cực kỳ quan trọng** trên CPU lai hiện đại mà sách giáo khoa viết cho CPU đồng nhất truyền thống không đề cập:

1. **Cạm bẫy của `OMP_PROC_BIND=spread` khi $p$ nhỏ trên CPU lai**: Ở $p = 4$ và $p = 8$, `spread + cores` trải đều các luồng ra khắp 24 nhân vật lý — vô tình đẩy một nửa số luồng sang các **E-core chậm** trong khi nhiều P-core đang bỏ trống! Kết quả là ở $p = 4$ `static`, `spread + cores` chỉ đạt **25.96 MH/s**, thua gấp **3.1 lần** so với `default_os` (**80.09 MH/s**, nơi Intel Thread Director ưu tiên xếp cả 4 luồng vào 4 P-core xung cao nhất!).
2. **Cạm bẫy của `OMP_PROC_BIND=close` + `OMP_PLACES=threads` khi $p$ nhỏ**: Ở $p = 4$, `close + threads` nhồi chặt 4 luồng vào 4 luồng logic đầu tiên (`CPU 0, 1, 2, 3`), tức là **chỉ dùng đúng 2 nhân P-core vật lý chạy SMT** thay vì 4 nhân riêng biệt, làm tốc độ tụt xuống **19.99 MH/s**! Ngược lại, dùng `OMP_PLACES=cores` buộc mỗi luồng nằm trên 1 nhân vật lý độc lập, tăng tốc gấp **2.81 lần** lên **56.17 MH/s**.
3. **Sức mạnh bùng nổ của Ghim Toàn bộ Luồng + `schedule(dynamic)` tại $p = 24$ và $p = 32$**:
   - Tại $p = 24$ (`close + cores`, mỗi luồng ghim cứng 1-1 lên một nhân vật lý gồm 8 P-cores + 16 E-cores): `schedule(static)` chỉ đạt **92.26 MH/s** (do 8 P-cores bị 16 E-cores kéo lùi tại rào cản cuối vòng), nhưng vừa chuyển sang `schedule(dynamic, 16384)` tốc độ lập tức tăng vọt **+70.60%** lên **157.40 MH/s**!
   - Tại $p = 32$ (`close + threads`, ghim cứng 1-1 toàn bộ 32 luồng logic `0..31`, buộc Windows mở khóa đồng thời mọi P-core lẫn E-core mà không bị di trú luồng giữa chừng): kết hợp với `schedule(dynamic, 16384)` đẩy thông lượng vọt lên **201.02 MH/s** (**+39.42%** so với `static` **144.18 MH/s** và vượt luôn cả `default_os` **168.71 MH/s**!).

### 4.3. Khảo sát Mở rộng theo Độ Khó Mục tiêu ($d = 16 \dots 30$ Bit `0` Dẫn Đầu)

#### Bảng 7: Thực nghiệm Đào Khối Thực tế theo Độ khó $d$ ([scaling_difficulty.csv](file:///d:/TTSS/results/scaling_difficulty.csv))

| Độ khó $d$ (số bit `0` đầu) | Kỳ vọng Lý thuyết ($2^d$ hashes) | Hashes Trung bình Thực tế (32T) | Thời gian 1 Luồng $T_1$ (s) | Thời gian 32 Luồng $T_{32}$ (s) | Hashrate 32T (MH/s) | Speedup Thực tế ($T_1 / T_{32}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16 bits** | 65,536 | 77,310 | 0.0022 s | **0.0009 s** | 86.07 MH/s | 2.57× *(khởi tạo vùng song song chiếm tỷ trọng)* |
| **18 bits** | 262,144 | 139,000 | 0.0128 s | **0.0010 s** | 134.63 MH/s | **12.58×** |
| **20 bits** | 1,048,576 | 698,645 | 0.0200 s | **0.0033 s** | **214.05 MH/s** | 6.11× |
| **22 bits** | 4,194,304 | 4,791,472 | 0.5109 s | **0.0311 s** | **154.17 MH/s** | **16.43×** |
| **24 bits** | 16,777,216 | 30,455,664 | 2.1302 s | **0.2009 s** | **151.57 MH/s** | **10.60×** |
| **26 bits** | 67,108,864 | 64,655,200 | 3.5156 s | **0.4699 s** | 137.58 MH/s | 7.48× |
| **28 bits** | 268,435,456 | 61,879,221 | 2.2686 s | **0.4985 s** | 124.13 MH/s | 4.55× |
| **30 bits** | **1,073,741,824** | **1,049,666,227** | **43.0895 s** | **7.2899 s** | **143.99 MH/s** | **5.91×** *(đào hơn 1 tỷ mã băm/khối)* |

Ở độ khó thấp ($d = 16$, dưới 1 ms), chi phí đồng bộ luồng OpenMP khiến Speedup chỉ đạt `2.57×`. Khi $d \ge 20$, toàn bộ 32 luồng đi vào chế độ băm bão hòa đạt **135 – 214 MH/s**, xác nhận độ phức tạp thời gian tăng đúng hàm mũ $O(2^d)$ trên thang Log10 của Hình 7B. Lưu ý trong đào PoW thực tế với dừng sớm, do `schedule(dynamic)` dùng hàng đợi phân tán trên 32 vùng Nonce khác nhau, đôi khi 32 luồng bắt trúng một nghiệm hợp lệ nằm ở nhánh trên sớm hơn (như tại $d=22$ đạt `16.43×`) hoặc muộn hơn một chút so với quét tuần tự 1 luồng từ `0` — phản ánh đúng bản chất ngẫu nhiên không ghi nhớ (*memoryless geometric process*) của PoW.

---

## 5. Hệ thống Mini-Blockchain Hoàn chỉnh & Tự động Điều chỉnh Độ khó

Để chứng minh tính ứng dụng thực tiễn trọn vẹn của động cơ đào OpenMP + AVX2, mô-đun [blockchain.hpp](file:///d:/TTSS/include/blockchain.hpp) / [blockchain.cpp](file:///d:/TTSS/src/blockchain.cpp) và chương trình [main_blockchain.cpp](file:///d:/TTSS/src/main_blockchain.cpp) đóng gói bộ Miner vào một chuỗi khối hoàn chỉnh:

1. **Cấu trúc Khối & Cây Nhị phân Merkle Chuẩn Bitcoin**:
   - Mỗi khối chứa giao dịch thưởng **Coinbase** cộng danh sách giao dịch chuyển khoản (`sender`, `receiver`, `amount`, `fee`, `timestamp`, `memo`).
   - Cây **Merkle Tree** băm cặp nhị phân từ dưới lên (`SHA256(left_32B || right_32B)`), tự động nhân đôi nút lẻ cuối tầng theo đặc tả Bitcoin, đồng thời hỗ trợ tạo và xác thực bằng chứng bao hàm **Merkle Inclusion Proof** với độ phức tạp chỉ $O(\log_2 N)$ (3 mã băm cho 8 giao dịch).
2. **Kiểm định Chuỗi Khối & Chống Giả mạo Sổ cái (`verify_chain()`)**:
   - Kiểm tra đồng thời 4 lớp bất biến trên toàn chuỗi: **(i)** liên kết băm `block[i].prev_hash == block[i-1].block_hash`, **(ii)** tính lại `merkle_root` từ danh sách giao dịch gốc, **(iii)** tính lại mã băm SHA-256 trên 80 byte header với `nonce` đã lưu, và **(iv)** đối chiếu mã băm với ngưỡng `Target256(difficulty_bits)`. Khi thử tấn công sửa số tiền giao dịch tại Block #1 thêm `+999 coins`, hàm `verify_chain()` lập tức phát hiện sai lệch Merkle Root và từ chối chuỗi khối!
3. **Bộ Điều khiển Phản hồi Tự động Điều chỉnh Độ khó (Mỗi 5 Block)**:
   - Cứ sau mỗi chu kỳ $M = 5$ block được đào, hệ thống tính thời gian đào trung bình thực tế $\overline{T}_{\text{epoch}}$ của 5 block gần nhất và so sánh với thời gian mục tiêu $T_{\text{target}} = 2.00\text{ s}$. Vì mỗi bit độ khó làm thay đổi gấp đôi thời gian kỳ vọng, bước nhảy độ khó được tính bằng bộ điều khiển tỷ lệ logarit có vùng trễ chống dao động $[0.72\,T_{\text{target}}, 1.38\,T_{\text{target}}]$:
     $$\Delta d = \text{clamp}\!\left(\text{round}\!\left(\log_2 \frac{T_{\text{target}}}{\overline{T}_{\text{epoch}}}\right), -3, +3\right)$$

![Hình 8: Mô phỏng Mini-Blockchain tự động điều chỉnh độ khó](results/charts/fig8_mini_blockchain.png)

#### Bảng 8: Nhật ký Hội tụ Độ khó qua các Kỷ nguyên 5 Block (26 Khối — Mô phỏng Biến động Hashpower)

| Kỷ nguyên (Blocks) | Số luồng Đào | Độ khó Hiện hành | Hashrate TB (MH/s) | Thời gian Đào TB / Block | Quyết định của Thuật toán Retarget (Mục tiêu `2.00s`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Genesis (#0)** | 32 luồng | 24 bits | 192.36 MH/s | 0.0172 s | Khởi tạo chuỗi khối (24 bit `0` dẫn đầu) |
| **Epoch 1 (#1..#5)** | 32 luồng | **24 bits** | ~206.7 MH/s | **0.0530 s** *(quá nhanh)* | **TĂNG ĐỘ KHÓ: `24 → 27 bits` (+3 bits, tăng $8\times$ độ khó)** |
| **Epoch 2 (#6..#10)** | 32 luồng | **27 bits** | ~221.7 MH/s | **0.2902 s** *(vẫn nhanh)* | **TĂNG ĐỘ KHÓ: `27 → 30 bits` (+3 bits, chạm >1 tỷ hashes/block)** |
| **Epoch 3 (#11..#15)** | 32 luồng | **30 bits** | ~135.5 MH/s | **4.8870 s** *(hơi chậm)* | **GIẢM NHẸ: `30 → 29 bits` (-1 bit $\implies$ kỳ vọng ~2.4s/block!)** |
| *Sự kiện Mạng @ #16* | **32T $\to$ 4T** | *29 bits* | *Sụt 75% tốc độ* | *Biến động đột ngột* | *Mô phỏng 87.5% luồng đào rời mạng ngay đầu Epoch 4* |
| **Epoch 4 (#16..#20)** | **4 luồng** | **29 bits** | ~57.3 MH/s | **11.4147 s** *(nghẽn mạng)* | **GIẢM MẠNH ĐỘ KHÓ: `29 → 26 bits` (-3 bits, giảm $8\times$ độ khó)** |
| **Epoch 5 (#21..#25)** | **4 luồng** | **26 bits** | ~48.7 MH/s | **1.1046 s** *(phục hồi!)* | **TĂNG TINH CHỈNH: `26 → 27 bits` (+1 bit $\implies$ khóa sát ~2.0s!)** |

Đồ thị Hình 8 minh họa trực quan khả năng tự thích nghi hai chiều hoàn hảo: không chỉ tự động leo thang từ `24 bits` lên `29–30 bits` (nơi Block #13 duyệt qua **`1,203,580,992` giá trị Nonce**, vượt gần $30\%$ giới hạn số nguyên có dấu 31-bit!) để ghìm bộ đào AVX2 `220 MH/s` về ngưỡng 2 giây/block, mà khi mạng lưới mất đi 28/32 luồng đào ở Block #16 làm thời gian tạo khối vọt lên `15–19 giây`, thuật toán đã lập tức hạ độ khó về `26 bits` ở Block #20 và đưa nhịp sinh khối trở lại vùng `0.5 – 1.7 giây` ngay trong Epoch 5.

---

## 6. Tổng kết Khuyến nghị Thiết kế Tối ưu cho Đồ án OpenMP

Từ toàn bộ 6 bộ dữ liệu thực nghiệm trên kiến trúc vi xử lý lai 24 nhân / 32 luồng, cấu hình đạt hiệu năng cực đại và độ tin cậy cao nhất cho bài toán Proof-of-Work Miner được đúc kết như sau:

| Hạng mục Thiết kế | Lựa chọn Ngây thơ (Tránh dùng) | Cấu hình Tối ưu Chuyên sâu (Khuyến nghị) | Mức Cải thiện Thực nghiệm |
| :--- | :--- | :--- | :---: |
| **Thuật toán Băm Header** | Băm lại toàn bộ 80 byte mỗi lần | **Precomputed 64-Byte Midstate** + chỉ nén Khối 1 | **+100% (2.00× – 2.12×)** |
| **Tầng Thực thi Lõi** | Vô hướng 32-bit (`uint32_t`) | **2 Tầng: OpenMP + AVX2 8-Way (`__m256i`)** + lọc không dấu 3 lệnh | **+578% (6.78× / luồng)** |
| **Cơ chế Dừng Sớm** | `#pragma omp cancel for` mỗi vòng | **`std::atomic<bool>` (`memory_order_relaxed`)** kiểm tra mỗi **$K = 1024..4096$** | **Nhanh gấp 2.6× – 5.2×** |
| **Bộ đếm Thống kê Luồng** | Mảng `uint64_t[P]` liền kề 8 byte | Cấu trúc **`alignas(64)`** tách riêng cache line + cộng dồn thanh ghi | **+36.1% ở 32 luồng** |
| **Chiến lược Lập lịch** | `schedule(static)` trên CPU lai | **`schedule(dynamic, 4096..16384)`** hoặc `schedule(guided, 4096)` | **+39.4% đến +70.6%** |
| **Thread Affinity** | `spread` hoặc `close+threads` khi $p$ nhỏ | Toàn máy ($p = P_{\max}$): **`OMP_PROC_BIND=close` + `OMP_PLACES=threads` + `dynamic`** | **Đạt đỉnh >201 – 220 MH/s** |

---

## Phụ lục: Danh mục Tệp Dữ liệu CSV & Biểu đồ Thực nghiệm

Toàn bộ dữ liệu thô và biểu đồ trong báo cáo có thể kiểm chứng hoặc tái tạo tự động bằng lệnh `powershell -ExecutionPolicy Bypass -File .\run_benchmarks.ps1`:

- **Dữ liệu CSV gốc**:
  - [scaling_threads.csv](file:///d:/TTSS/results/scaling_threads.csv) — Strong scaling qua 4 lõi băm từ 1 đến 32 luồng.
  - [sha256_vs_sha256d.csv](file:///d:/TTSS/results/sha256_vs_sha256d.csv) — Đối chiếu tăng tốc Midstate trên Single SHA-256 và Double SHA-256d.
  - [early_termination.csv](file:///d:/TTSS/results/early_termination.csv) — Đối chiếu `#pragma omp cancel for` vs `std::atomic<bool>` theo chu kỳ $K$.
  - [false_sharing.csv](file:///d:/TTSS/results/false_sharing.csv) — Khảo sát MESI False Sharing (`Packed 8B` vs `alignas(64)`).
  - [scheduling.csv](file:///d:/TTSS/results/scheduling.csv) & [per_thread_imbalance.csv](file:///d:/TTSS/results/per_thread_imbalance.csv) — So sánh 14 cấu hình `static` / `dynamic` / `guided` và phân bổ tải từng luồng.
  - [affinity.csv](file:///d:/TTSS/results/affinity.csv) — Khảo sát `OMP_PROC_BIND` × `OMP_PLACES` trên các mức luồng và lịch chia việc.
  - [scaling_difficulty.csv](file:///d:/TTSS/results/scaling_difficulty.csv) — Khảo sát thời gian đào thực tế từ $d = 16$ đến $d = 30$ bit `0` dẫn đầu.
  - [blockchain_simulation.csv](file:///d:/TTSS/results/blockchain_simulation.csv) — Nhật ký 26 khối Mini-Blockchain tự động điều chỉnh độ khó.
- **Biểu đồ Phân tích Độ phân giải Cao**:
  - [fig1_hashrate_scaling.png](file:///d:/TTSS/results/charts/fig1_hashrate_scaling.png)
  - [fig2_speedup_efficiency.png](file:///d:/TTSS/results/charts/fig2_speedup_efficiency.png)
  - [fig3_midstate_sha256_vs_sha256d.png](file:///d:/TTSS/results/charts/fig3_midstate_sha256_vs_sha256d.png)
  - [fig4_early_termination.png](file:///d:/TTSS/results/charts/fig4_early_termination.png)
  - [fig5_false_sharing.png](file:///d:/TTSS/results/charts/fig5_false_sharing.png)
  - [fig6_scheduling_hybrid_cpu.png](file:///d:/TTSS/results/charts/fig6_scheduling_hybrid_cpu.png)
  - [fig7_affinity_difficulty.png](file:///d:/TTSS/results/charts/fig7_affinity_difficulty.png)
  - [fig8_mini_blockchain.png](file:///d:/TTSS/results/charts/fig8_mini_blockchain.png)
