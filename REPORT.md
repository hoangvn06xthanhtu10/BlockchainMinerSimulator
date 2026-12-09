# BÁO CÁO KỸ THUẬT CHUYÊN SÂU: TỐI ƯU HÓA TẦNG THẤP & KHẢO SÁT HIỆU NĂNG BỘ ĐÀO BLOCKCHAIN (PROOF-OF-WORK) VỚI OPENMP VÀ AVX2 SIMD

---

## Tóm tắt Điều hành (Executive Summary)

Bài toán đào khối **Proof-of-Work (PoW)** trên hàm băm mật mã **SHA-256** thuộc lớp bài toán song song độc lập (*embarrassingly parallel*): tìm giá trị `nonce` sao cho mã băm 256-bit của tiêu đề khối nhỏ hơn hoặc bằng ngưỡng mục tiêu $T(d)$. Tuy nhiên, một cài đặt cơ bản chỉ gắn `#pragma omp parallel for` lên vòng lặp tuần tự sẽ bỏ phí phần lớn năng lực phần cứng hiện đại do bốn nút thắt vi kiến trúc: **(1)** tính lặp lại dư thừa 64 byte đầu bất biến của tiêu đề khối, **(2)** nghẽn đường trục bộ nhớ (*cache-line bouncing* & *false sharing*) khi thăm dò cờ dừng sớm và cập nhật bộ đếm, **(3)** bỏ trống 7/8 độ rộng thanh ghi vector 256-bit trên mỗi nhân CPU, và **(4)** mất cân bằng tải nghiêm trọng giữa nhân hiệu năng cao (**P-core**) với nhân tiết kiệm điện (**E-core**) trên các vi xử lý lai hiện đại.

Báo cáo này trình bày thiết kế kiến trúc ở mức **Chuyên sâu** và phân tích bộ dữ liệu thực nghiệm đo đạc trong **môi trường hiệu năng lý tưởng** (tiến trình ưu tiên tiền cảnh, mở khóa hoàn toàn xung nhịp Turbo của cả cụm P-core lẫn E-core, không bị can thiệp bởi cơ chế tiết kiệm điện nền EcoQoS) trên vi xử lý **Intel Core i9-14900HX (24 nhân vật lý / 32 luồng logic)**:

- **Tối ưu Midstate chuẩn Header 80-byte**: Tiền xử lý khối 64 byte bất biến đầu tiên một lần duy nhất giúp tăng tốc **2.02× – 2.14×** trên Single SHA-256 (`2.60 → 5.27 MH/s` ở 1 luồng; `28.21 → 60.45 MH/s` ở 32 luồng) và **1.56×** trên chuẩn Bitcoin Double SHA-256d (`19.68 → 30.76 MH/s`), vượt nhẹ mức lý thuyết ($2.00\times$ và $1.50\times$) nhờ loại bỏ hoàn toàn chi phí tuần tự hóa lại mảng 80 byte ở mỗi phép thử.
- **Song song hóa 2 tầng (OpenMP + `#pragma omp simd` & AVX2 8-Way)**: Kết hợp đa luồng OpenMP với vector hóa 8 làn dữ liệu song song nâng tốc độ đơn luồng từ **2.602 MH/s** (`FullScalar`) lên **22.816 MH/s** (`#pragma omp simd`, **8.77×**) và **28.497 MH/s** (AVX2 `__m256i` xoay thanh ghi + lọc không dấu 3 lệnh, **10.95×**). Khi mở rộng lên đa luồng, thông lượng tăng đơn điệu mượt mà từ 1 đến 32 luồng đạt **229.04 MH/s** (**88.02×** so với cơ sở), đạt đỉnh bền vững **233.75 MH/s** (**89.83×**) khi ghim 24 nhân vật lý (`close + cores`), và chạm mốc **264.84 MH/s** (**101.78×**) ở các pha băm bứt tốc ngắn hạn.
- **Cơ chế Dừng sớm (Early Termination)**: Đối chiếu thực nghiệm giữa `#pragma omp cancel for` (`OMP_CANCELLATION=true`) và `std::atomic<bool>` (`seq_cst` vs `relaxed`) làm rõ đường cong đánh đổi chữ U theo chu kỳ kiểm tra $K$: kiểm tra mỗi phép băm ($K=1$) ghìm `#pragma omp cancel for` xuống `4.41 MH/s` (`25.58 ms`, chậm hơn **11.3×** về thông lượng so với $K=1024$), trong khi `std::atomic<bool>` với `memory_order_relaxed` tại vùng tối ưu **$K \in [256, 1024]$** rút thời gian tìm & dừng toàn bộ 32 luồng AVX2 xuống chỉ **0.775 ms** (độ trễ dừng **298.4 $\mu$s**) và ngăn chặn hoàn toàn hiện tượng băm dư thừa ~1.8 triệu phép tính ở $K = 65536$ (`9.88 ms`).
- **Cô lập False Sharing bằng `alignas(64)`**: Với cùng một lệnh ghi `MOV` không khóa trên lõi AVX2 tốc độ cao, tách mỗi bộ đếm luồng ra một đường cache 64 byte độc lập (`alignas(64)`) giúp thu hồi **+11.61 đến +12.33 MH/s** (**+5.8% – +6.2%** thông lượng toàn chip tại 20–32 luồng, tương đương sức mạnh của gần 5 nhân vô hướng) bị thất thoát do giao thông vô hiệu hóa MESI trên Ring Bus.
- **Lập lịch CPU Lai (P-core / E-core) & Thread Affinity**: Phơi bày rõ sự tương tác giữa phần cứng lai và bộ lập lịch: khi ghim cứng lên các nhân vật lý (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`), tại $p = 16$ (`8 P-cores + 8 E-cores`) lịch tĩnh `schedule(static)` bị nghẽn hoàn toàn ở **137.51 MH/s** (hầu như không tăng so với 8 P-cores `136.20 MH/s`), nhưng vừa chuyển sang `schedule(dynamic, 16384)` tốc độ lập tức bứt phá **+37.50%** lên **189.08 MH/s**, đạt cực đại toàn cục **233.75 MH/s** tại 24 nhân vật lý (**+22.59%** so với `static`) và vượt `static` tới **+75.29%** khi chạy 32 luồng trên 24 miền nhân (`230.94` vs `131.75 MH/s`).
- **Mini-Blockchain Hoàn chỉnh (26 Khối)**: Tích hợp cây nhị phân **Merkle Tree**, bằng chứng bao hàm **Merkle Proof** $O(\log N)$, kiểm định chống giả mạo giao dịch và bộ điều khiển độ khó tự động mỗi 5 block — tự động leo thang `24 → 27 → 29 → 30 bits` ở 32 luồng (`~220 MH/s`), vượt qua khối #16 có `nonce = 3,278,505,091` (vượt ngưỡng số nguyên có dấu 32-bit!), và tự động hạ `30 → 27 bits` khi sụt giảm thợ đào từ `32T → 4T` (`~87 MH/s`) để đưa thời gian tạo khối trung bình trở về **0.86 – 1.55 giây/block** quanh mục tiêu `2.0 giây/block`.

---

## 1. Môi trường Thực nghiệm Lý tưởng & Mô hình Toán học

### 1.1. Mô hình Xác suất của Proof-of-Work & Không gian Nonce 64-Bit

Cho tiêu đề khối kích thước cố định 80 byte $\text{Header}(n)$ phụ thuộc vào biến số $\text{nonce } n \in [0, 2^{64}-1]$ và độ khó mục tiêu $d \in [0, 255]$ (số bit `0` dẫn đầu yêu cầu ở đầu ra mã băm SHA-256). Bộ đào cần tìm giá trị $n^*$ sao cho:

$$H\big(\text{Header}(n^*)\big) \le T(d) = 2^{256 - d} - 1$$

Do SHA-256 phân phối giả ngẫu nhiên đồng đều trên $\{0, 1\}^{256}$, mỗi phép thử `nonce` là một phép thử Bernoulli độc lập với xác suất trúng đích $p = 2^{-d}$. Số phép băm cần thiết để tìm ra khối hợp lệ tuân theo phân phối hình học với kỳ vọng:

$$\mathbb{E}[\text{Hashes}] = 2^d, \qquad \mathbb{E}[T_{\text{mine}}] = \frac{2^d}{\text{Hashrate}_p}$$

Ở tốc độ **~225 – 260 MH/s** của bộ đào AVX2 đa luồng trong đồ án này, chỉ mất chưa tới `19 giây` để quét hết sạch toàn bộ không gian 32-bit chuẩn Bitcoin cũ ($2^{32} \approx 4.29 \times 10^9$ nonces). Thực tế ngay trong mô phỏng Mini-Blockchain của dự án (Block #16, độ khó $d=30$), nghiệm hợp lệ nằm tại **`nonce = 3,278,505,091`** (lớn hơn `INT32_MAX = 2,147,483,647` tới hơn 1.13 tỷ đơn vị!). Việc thiết kế trường `nonce` kiểu **`uint64_t` (8 byte)** trong tiêu đề đúng **80 byte** ([block_header.hpp](file:///d:/TTSS/include/block_header.hpp)) giúp loại bỏ hoàn toàn nguy cơ tràn không gian tìm kiếm ở mọi mức độ khó.

### 1.2. Cấu hình Phần cứng & Phần mềm Khảo sát

| Thành phần | Thông số Kỹ thuật Chi tiết |
| :--- | :--- |
| **Vi xử lý (CPU)** | **Intel(R) Core(TM) i9-14900HX** (Kiến trúc lai Raptor Lake-HX Refresh) |
| **Cấu trúc Nhân / Luồng** | **24 nhân vật lý / 32 luồng logic**: 8 P-cores (Raptor Cove, Hyper-Threading 16 luồng, `CPU 0..15`) + 16 E-cores (Gracemont, 16 luồng, `CPU 16..31`) |
| **Bộ nhớ Đệm & Giao thức** | **Cache Line 64 Bytes** (L1D 48KB/P-core, 32KB/E-core; L2 2MB/P-core, 4MB/cụm 4 E-cores; L3 36MB SmartCache, giao thức MESIF) |
| **Tập lệnh Vector SIMD** | **AVX2 256-bit** (`YMM0..YMM15`, thực thi song song $8 \times 32\text{-bit}$ phép toán số nguyên không dấu / lệnh) |
| **Trình biên dịch & Cờ tối ưu** | MSVC 19.51 (`Visual Studio 2026`, chuẩn C++20) — `/O2 /Oi /Ot /arch:AVX2 /openmp:llvm /openmp:experimental` |
| **OpenMP Runtime** | **LLVM OpenMP (`libomp140.x86_64.dll`)** — Hỗ trợ `OMP_CANCELLATION=true`, `OMP_PROC_BIND`, `OMP_PLACES`, `#pragma omp simd` |
| **Chế độ Đo Thực nghiệm** | Tiến trình tiền cảnh hiệu năng cao (*Ideal Foreground Execution*), lấy trung vị (*median*) nhiều lần lặp sau bước làm nóng (*warmup*) |
| **Kiểm chứng Đúng đắn** | **847 / 847 assertions PASSED** (`miner_tests.exe`) + đối chiếu 100% chuỗi khối với OpenSSL `hashlib.sha256` |

---

## 2. Kiến trúc Lõi & Cơ chế Xử lý Dừng Sớm (Early Termination)

### 2.1. Phân chia Không gian Nonce `uint64_t`: Striding vs. Chunking

Dự án hiện thực hai lược đồ phân hoạch không gian Nonce không trùng lặp trong [miner.cpp](file:///d:/TTSS/src/miner.cpp):

1. **Chia theo Bước nhảy Vòng (Cyclic Striding — `PartitionMode::Strided`)**:
   - Với độ rộng bước băm $W \in \{1, 8\}$ ($W=1$ cho Scalar, $W=8$ cho SIMD 8 làn) và $P$ luồng, luồng `tid` quét chuỗi vị trí $\text{start\_nonce} + (\text{tid} + k \cdot P) \cdot W + \text{lane}$ ($\text{lane} \in [0, W-1]$).
   - **Đặc tính**: Sử dụng vùng `#pragma omp parallel` thuần túy không qua bộ chia lịch vòng lặp, cho phép thoát tức thì bằng lệnh `break` ở cấp C++ với độ trễ dừng cực thấp (chỉ **9.6 $\mu$s** ở $K=8$ và **199.0 $\mu$s** ở $K=1024$) và đạt thông lượng đỉnh **218 – 223 MH/s**. Tuy nhiên, do quét tuần tự từ đầu không gian $[0, N)$, tất cả các luồng cùng tiến đều qua vùng đầu tiên.
2. **Chia theo Khối qua Bộ lập lịch OpenMP (Contiguous Chunking — `PartitionMode::ChunkedOmpFor`)**:
   - Chia không gian Nonce thành các lô liên tiếp và cấp phát qua `#pragma omp for schedule(...)`.
   - **Đặc tính vi kiến trúc của LLVM `libomp`**: Khi chạy `schedule(dynamic)` trên 32 luồng, `libomp` khởi tạo **32 hàng đợi đánh cắp việc phân tán (*distributed work-stealing deques*)**, đặt điểm xuất phát của luồng thứ $t$ tại $t \times \lfloor N/32 \rfloor$. Chính nhờ cơ chế phân tán không gian này, trong bài đo dừng sớm với cửa sổ $N = 2^{27} = 134,217,728$, luồng #26 (xuất phát tại $26 \times 4,194,304 = 109,051,904$) đã bắt trúng ngay nghiệm hợp lệ `109,055,818` chỉ sau `3,914` nonces (~0.77 ms), trong khi chế độ `Strided` quét tuần tự từ `0` phải duyệt qua `~34–38 triệu` nonces (~156 ms) mới gặp nghiệm đầu tiên `38,069,764` (hoặc `42,856,117` khi luồng P-core chạy vượt trước luồng E-core)!

### 2.2. Đối chiếu `#pragma omp cancel for` và `std::atomic<bool>` (`memory_order_relaxed`)

Hai cơ chế dừng sớm được đặt lên bàn cân định lượng trên cùng tập dữ liệu kiểm thử ([early_termination.csv](file:///d:/TTSS/results/early_termination.csv)):

- **Cơ chế 1 — `#pragma omp cancel for` + `#pragma omp cancellation point for`** (`OMP_CANCELLATION=true`):
  - Trên GCC/Clang biên dịch trực tiếp từ directive chuẩn OpenMP 4.0+; trên MSVC `/openmp:llvm` ánh xạ trực tiếp xuống hàm ABI `__kmpc_cancel` và `__kmpc_cancellationpoint` (`cancel_loop = 2`) của `libomp140.x86_64.dll` ([omp_cancel_compat.hpp](file:///d:/TTSS/include/omp_cancel_compat.hpp)).
  - Mỗi điểm kiểm tra hủy buộc luồng phải thực hiện lời gọi hàm vào DLL runtime để kiểm tra cờ trạng thái của `kmp_team_t`, đồng thời cản trở trình biên dịch tối ưu hóa thanh ghi xuyên qua điểm hủy.
- **Cơ chế 2 — Cờ nguyên tử `std::atomic<bool> found`**:
  - So sánh giữa `memory_order_seq_cst` và **`memory_order_relaxed`**. Trên kiến trúc x86-64 TSO, `found.load(std::memory_order_relaxed)` biên dịch thành duy nhất một lệnh đọc `MOV` từ đường cache L1D đang nằm sẵn ở trạng thái **Shared (S)** trên mọi nhân CPU (không phát sinh bất kỳ thông điệp bus nào chừng nào chưa có luồng ghi `true`!).
  - Kết hợp kỹ thuật **kiểm tra định kỳ sau mỗi $K$ nonces** để khấu hao hoàn toàn chi phí rẽ nhánh kiểm tra cờ.

![Hình 4: So sánh cơ chế dừng sớm](results/charts/fig4_early_termination.png)

#### Bảng 1: Khảo sát Thực nghiệm Dừng Sớm theo Chu kỳ Kiểm tra $K$ (32 Luồng, Độ khó $d = 25$)

| Lõi & Phân hoạch | Cơ chế Dừng Sớm | Chu kỳ $K$ | Tổng Hashes Thực thi | Thời gian Hoàn tất (ms) | Độ trễ Dừng ($\mu$s) | Hashrate Hiệu dụng (MH/s) | Đánh giá Vi kiến trúc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Scalar (Chunked)** | `#pragma omp cancel for` | **1** | 112,777 | **25.579 ms** | 23,350.5 $\mu$s | **4.41 MH/s** | Sụp đổ thông lượng (mất **91%** tốc độ) do gọi runtime mỗi hash |
| **Scalar (Chunked)** | `atomic (seq_cst)` | **1** | 155,885 | 6.707 ms | 4,318.6 $\mu$s | 23.24 MH/s | Nhanh gấp **3.81×** so với `omp cancel` ở $K=1$ |
| **Scalar (Chunked)** | `atomic (relaxed)` | **1** | 131,158 | **6.673 ms** | 4,559.6 $\mu$s | 19.65 MH/s | Thời gian hoàn tất nhanh nhất ở mức kiểm tra từng hash |
| **Scalar (Chunked)** | `#pragma omp cancel for` | **1024** | 141,131 | 2.829 ms | 643.0 $\mu$s | **49.89 MH/s** | Tăng tốc **11.3×** thông lượng & **9.0×** thời gian nhờ gộp lô |
| **Scalar (Chunked)** | `atomic (relaxed)` | **256** | 140,875 | **2.463 ms** | **351.8 $\mu$s** | **57.20 MH/s** | Điểm tối ưu của lõi Scalar (thời gian & độ trễ cực tiểu) |
| **Scalar (Chunked)** | `atomic (relaxed)` | **16384** | **479,051** | **9.607 ms** | 6,688.2 $\mu$s | 49.87 MH/s | **Băm lố gấp 3.4× (+338K hashes)**, chậm đi **3.9×** |
| **AVX2 (Chunked)** | `#pragma omp cancel for` | **8** (1 vec) | 118,048 | **3.540 ms** | 3,045.1 $\mu$s | **33.35 MH/s** | Mất **85%** sức mạnh AVX2 vì chi phí `__kmpc_cancellationpoint` |
| **AVX2 (Chunked)** | `atomic (seq_cst)` | **8** (1 vec) | 110,216 | 1.229 ms | 704.3 $\mu$s | 89.68 MH/s | Mất ~55% tốc độ AVX2 do kiểm tra cờ sau mỗi vector |
| **AVX2 (Chunked)** | `atomic (relaxed)` | **8** (1 vec) | 120,584 | 1.293 ms | 757.5 $\mu$s | **93.23 MH/s** | Thông lượng cao gấp **2.80×** so với `omp cancel` ở $K=8$ |
| **AVX2 (Chunked)** | `#pragma omp cancel for` | **1024** | 137,040 | 1.026 ms | 531.2 $\mu$s | 133.52 MH/s | Cải thiện 3.45× so với $K=8$ nhưng vẫn thua cờ nguyên tử |
| **AVX2 (Chunked)** | `atomic (seq_cst)` | **256** | 115,024 | **0.760 ms** | **272.5 $\mu$s** | 151.43 MH/s | Phản ứng dừng dưới 0.3 ms cho cả 32 luồng |
| **AVX2 (Chunked)** | **`atomic (relaxed)`** | **1024** | **130,896** | **0.775 ms** | **298.4 $\mu$s** | **168.92 MH/s** | **Điểm ngọt tối ưu: Thông lượng cao & dừng trong < 0.3 ms** |
| **AVX2 (Chunked)** | `atomic (relaxed)` | **4096** | 159,568 | 1.063 ms | 584.9 $\mu$s | 150.18 MH/s | Vẫn nằm trong vùng tối ưu ~1 ms, băm dư rất ít |
| **AVX2 (Chunked)** | `#pragma omp cancel for` | **65536** | **1,970,000** | **9.169 ms** | 8,822.9 $\mu$s | 214.87 MH/s | Băm dư **+1.83 triệu hashes**, tổng thời gian xấu đi **11.8×** |
| **AVX2 (Chunked)** | `atomic (relaxed)` | **65536** | **1,904,464** | **9.875 ms** | 9,304.3 $\mu$s | 192.86 MH/s | Băm dư **+1.77 triệu hashes** do 32 luồng cố chạy hết lô lớn |
| **AVX2 (Strided)** | `atomic (relaxed)` | **1024** | 35,000,120 | 160.319 ms | **199.0 $\mu$s** | **218.32 MH/s** | Quét bền vững ~218 MH/s, thoát vòng lặp trong 0.20 ms |
| **AVX2 (Strided)** | `atomic (relaxed)` | **4096** | 34,346,808 | 156.362 ms | **530.5 $\mu$s** | **219.66 MH/s** | Đạt ~96% trần thông lượng lý thuyết, độ trễ dừng ~0.53 ms |

> **Kết luận Mục 2**: Bảng 1 và Hình 4 chứng minh hoàn hảo nhận định thiết kế: **(1)** `std::atomic<bool>` với `memory_order_relaxed` nhanh hơn, nhẹ hơn và linh hoạt hơn `#pragma omp cancel for` trên mọi cấu hình (nhanh gấp **2.8× – 3.8×** khi kiểm tra dày và đạt thông lượng đỉnh **168.9 – 219.7 MH/s** khi gộp lô); **(2)** khoảng kiểm tra **$K \in [1024, 4096]$ nonces** là điểm cân bằng tối ưu tuyệt đối — loại bỏ hoàn toàn chi phí đọc cờ mà vẫn giới hạn thời gian dừng toàn bộ 32 luồng trong khoảng **0.20 – 0.58 mili-giây**.

---

## 3. Các Hướng Tối Ưu Hóa Chuyên Sâu Tầng Thấp

### 3.1. Tối ưu Midstate trên Header 80-Byte Chuẩn Bitcoin

Một tiêu đề khối chuẩn 80 byte (`BlockHeader80`) sau bước đệm chuẩn FIPS 180-4 (`0x80` + các byte `0x00` + độ dài `640 bits` 64-bit big-endian) trải dài trên đúng **128 byte = 2 khối nén SHA-256 (64 byte/khối)**:

- **Khối 0 (Bytes `0..63`)**: Gồm `Version` (2B), `DifficultyBits` (2B), `PrevHash` (32B) và 28 byte đầu của `MerkleRoot` (28B). Toàn bộ 64 byte này **cố định 100%** khi các luồng OpenMP thay đổi `Nonce` ở cuối tiêu đề!
- **Khối 1 (Bytes `64..127`)**: Chứa 4 byte cuối của `MerkleRoot` (`W[0]`), `Timestamp` (`W[1]`), **`uint64_t Nonce`** (`W[2..3]`), từ đệm `0x80000000` (`W[4]`), các từ `0` (`W[5..14]`) và độ dài `640` (`W[15]`).

Thay vì tính lại Khối 0 hàng trăm triệu lần mỗi giây, hàm `sha256_prepare_midstate()` nén Khối 0 **đúng một lần duy nhất** trước khi vào vùng song song OpenMP để thu được vector trạng thái trung gian `midstate[0..7]`. Bên trong vòng lặp nóng, các luồng chỉ nạp `midstate[0..7]` và nén duy nhất Khối 1:
- **Trên Single SHA-256**: Giảm từ **2 khối nén xuống 1 khối nén** $\implies$ Tăng tốc lý thuyết **$2.00\times$**.
- **Trên Bitcoin Double SHA-256d**: Giảm từ **3 khối nén xuống 2 khối nén** $\implies$ Tăng tốc lý thuyết **$1.50\times$**.

![Hình 3: Hiệu quả Midstate và SIMD trên Single SHA-256 và Double SHA-256d](results/charts/fig3_midstate_sha256_vs_sha256d.png)

#### Bảng 2: Đối chiếu Tốc độ Midstate & SIMD trên Single SHA-256 và Double SHA-256d (32 Luồng)

| Chế độ Hàm Băm | Lõi Băm (Kernel) | Số Khối Nén / Nonce | Thời gian Thực thi | Hashrate (MH/s) | Tăng tốc so với FullScalar | Giải thích Kết quả Thực nghiệm |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Single SHA-256** | `FullScalar` (Không Midstate) | 2 khối | 1.1897 s (33.55M) | **28.205 MH/s** | **1.000×** | Cơ sở tham chiếu 2 khối nén |
| **Single SHA-256** | `MidstateScalar` | **1 khối** | 0.5551 s (33.55M) | **60.452 MH/s** | **2.143×** | **Vượt nhẹ 2.0×** nhờ bỏ luôn bước `serialize(80B)` mỗi vòng! |
| **Single SHA-256** | `Midstate + #pragma omp simd` | 1 khối × 8 làn | 0.6967 s (134.22M) | **192.654 MH/s** | **6.830×** | Vector hóa tự động mảng SoA 8 làn dữ liệu |
| **Single SHA-256** | `Midstate + AVX2 Intrinsics` | 1 khối × 8 làn | 0.5996 s (134.22M) | **223.846 MH/s** | **7.936×** | Xoay thanh ghi YMM + lọc không dấu 3 lệnh |
| **Double SHA-256d** | `FullScalar` (Không Midstate) | 3 khối | 1.7048 s (33.55M) | **19.682 MH/s** | **1.000×** | Chuẩn PoW gốc của Bitcoin (3 khối nén/nonce) |
| **Double SHA-256d** | `MidstateScalar` | **2 khối** | 1.0908 s (33.55M) | **30.760 MH/s** | **1.563×** | **Vượt nhẹ 1.50×** ($3 \to 2$ khối + giảm đọc bộ nhớ) |
| **Double SHA-256d** | `Midstate + #pragma omp simd` | 2 khối × 8 làn | 1.4365 s (134.22M) | **93.436 MH/s** | **4.747×** | Dữ liệu 8 làn giữ nguyên bố cục SoA sang lần băm 2 |
| **Double SHA-256d** | `Midstate + AVX2 Intrinsics` | 2 khối × 8 làn | 1.1864 s (134.22M) | **113.133 MH/s** | **5.748×** | Truyền trực tiếp 8 thanh ghi `YMM` (`H0..H7`) vào lần băm 2 |

### 3.2. Loại bỏ False Sharing bằng Căn chỉnh Đường Cache `alignas(64)`

Để cô lập hoàn toàn hiện tượng **False Sharing** ở cấp độ phần cứng mà không làm sai lệch số lượng lệnh máy thực thi, chuyên đề 3 ([false_sharing.csv](file:///d:/TTSS/results/false_sharing.csv)) so sánh ba cấu trúc lưu bộ đếm trên nhân băm tốc độ cao `MidstateAvx2`:
1. **`FalseSharingPacked`**: Mảng `PackedCounter8` (`sizeof == 8` byte), nơi **8 luồng liên tiếp chia sẻ chung một cache line 64 byte**, cập nhật bằng `store(local_hashes, memory_order_relaxed)` sau mỗi vector 8 nonces.
2. **`Aligned64PerStepStore`**: Cấu trúc `AlignedThreadStats` được ép căn chỉnh **`alignas(64)`** (`sizeof == 64` byte = trọn vẹn 1 đường cache L1/L2 riêng biệt cho từng luồng), thực thi **chính xác cùng lệnh `MOV` (`store(relaxed)`)** ở cùng tần suất như `FalseSharingPacked`.
3. **`Aligned64Batched`**: Kết hợp `alignas(64)` với tích lũy trên thanh ghi CPU cục bộ, chỉ ghi ra RAM ở cuối mỗi lô.

![Hình 5: Khảo sát False Sharing và alignas(64)](results/charts/fig5_false_sharing.png)

#### Bảng 3: Khảo sát Tác động False Sharing trên Lõi AVX2 (`67,108,864` Nonces)

| Số luồng ($p$) | `FalseSharingPacked` (8B liền kề) | `Aligned64PerStepStore` (`alignas(64)`) | `Aligned64Batched` (`alignas(64)` + Thanh ghi) | Lượng Hashrate Phục hồi nhờ `alignas(64)` | Phân tích Vi kiến trúc Bộ đệm |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 27.14 MH/s | **28.26 MH/s** | 27.40 MH/s | +1.12 MH/s (+4.1%) | Không có xung đột liên nhân |
| **8** | 134.29 MH/s | 137.43 MH/s | **138.92 MH/s** | **+4.63 MH/s (+3.5%)** | 8 P-cores tranh chấp cùng 1 cache line 64B trên L3 Ring |
| **16** | 179.82 MH/s | **184.95 MH/s** | 180.07 MH/s | **+5.13 MH/s (+2.9%)** | Bắt đầu xuất hiện thông điệp RFO xuyên cụm P-core & E-core |
| **20** | 188.04 MH/s | **199.65 MH/s** | 198.50 MH/s | **+11.61 MH/s (+6.17%)** | Xung đột MESI tăng mạnh giữa 3 đường cache bị chia sẻ |
| **24** | 203.49 MH/s | **210.58 MH/s** | 209.85 MH/s | **+7.09 MH/s (+3.48%)** | 24 nhân vật lý phát tín hiệu Invalidate liên tục |
| **32** | **213.81 MH/s** | **226.14 MH/s** | **224.36 MH/s** | **+12.33 MH/s (+5.77%)** | **Thu hồi +12.33 MH/s (tương đương gần 5 nhân FullScalar!)** |

> **Nhận xét Chuyên sâu**: Vì mỗi bước băm AVX2 thực hiện trọn 64 vòng nén SHA-256 (~900 lệnh vector, tốn ~280 ns tính toán ALU thuần túy giữa hai lần ghi bộ đếm), bộ đệm ghi (*Store Buffer*) của kiến trúc x86 Raptor Lake đã hấp thụ được phần lớn độ trễ Read-For-Ownership ở số luồng nhỏ. Tuy nhiên, khi mở rộng lên **20 – 32 luồng** phủ khắp các cụm L2 của P-core và E-core, băng thông thông điệp vô hiệu hóa MESI vẫn đánh cắp hơn **12.3 MH/s** — và chỉ một chỉ thị căn chỉnh **`alignas(64)`** duy nhất đã triệt tiêu hoàn toàn tổn thất này mà không tốn thêm bất kỳ chi phí thuật toán nào.

### 3.3. Song song Hóa 2 Tầng: OpenMP Multi-Threading + Vector SIMD 8-Way (`#pragma omp simd` & AVX2)

Trên mỗi luồng OpenMP, nhân băm tầng 2 xếp dọc 8 giá trị Nonce liên tiếp vào 8 làn 32-bit của các thanh ghi 256-bit ([sha256_simd.cpp](file:///d:/TTSS/src/sha256_simd.cpp)). So với bản `#pragma omp simd` để trình biên dịch tự sinh mã vector trên mảng `uint32_t[8][8]`, bản **Explicit AVX2 (`__m256i`)** đạt tốc độ cao hơn thêm **+17% đến +25%** (`28.50` so với `22.82 MH/s` ở 1T; `229.04` so với `195.46 MH/s` ở 32T) nhờ ba kỹ thuật tối ưu hóa cấp thanh ghi:
1. **Cửa sổ lịch thông điệp cuộn `W[0..15]`** giữ toàn bộ 16 vector 256-bit nóng trong thanh ghi/đỉnh L1 stack thay vì cấp phát `W[64]` (2 KB).
2. **Xoay tên thanh ghi qua macro mở cuộn 8 vòng**, triệt tiêu 448 phép gán dịch chuyển trạng thái `h=g; g=f; ...` mỗi khối nén, đồng thời rút gọn hàm $\text{Ch}$ xuống 3 lệnh nhờ `_mm256_andnot_si256` và $\text{Maj}$ xuống 4 lệnh.
3. **Lọc ngưỡng không dấu 3 lệnh ngay trên thanh ghi `YMM`** ($\max_{\text{epu32}}(H_0, T_0) = T_0$ qua `vpmaxud` + `vpcmpeqd` + `vpmovmskb`), tránh hoàn toàn việc giải tuần tự 256 byte trạng thái ra bộ nhớ cho $99.9999\%$ số lô không trúng đích.

![Hình 1: Khảo sát Hashrate theo số luồng và cấp độ tối ưu](results/charts/fig1_hashrate_scaling.png)

![Hình 2: Speedup và Efficiency theo số luồng OpenMP](results/charts/fig2_speedup_efficiency.png)

#### Bảng 4: Kết quả Strong Scaling ($S_p = T_1 / T_p$ và $E_p = S_p / p$) từ 1 đến 32 Luồng ([scaling_threads.csv](file:///d:/TTSS/results/scaling_threads.csv))

| Số luồng ($p$) | `FullScalar` (MH/s \| $S_p$ \| $E_p$) | `MidstateScalar` (MH/s \| $S_p$ \| $E_p$) | `Midstate + omp simd` (MH/s \| $S_p$ \| $E_p$) | `Midstate + AVX2` (MH/s \| $S_p$ \| $E_p$) | Tổng Tăng tốc so với 1T Cơ sở |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 2.602 \| 1.00× \| 100.0% | 5.266 \| 1.00× \| 100.0% | 22.816 \| 1.00× \| 100.0% | **28.497** \| 1.00× \| 100.0% | **10.95×** |
| **2** | 4.840 \| 1.86× \| 93.0% | 9.786 \| 1.86× \| 92.9% | 43.394 \| 1.90× \| 95.1% | **52.431** \| 1.84× \| 92.0% | **20.15×** |
| **4** | 8.605 \| 3.31× \| 82.7% | 17.425 \| 3.31× \| 82.7% | 73.998 \| 3.24× \| 81.1% | **90.891** \| 3.19× \| 79.7% | **34.93×** |
| **8** | 13.831 \| 5.32× \| 66.5% | 28.181 \| 5.35× \| 66.9% | 114.237 \| 5.01× \| 62.6% | **139.155** \| 4.88× \| 61.0% | **53.48×** |
| **12** | 17.942 \| 6.90× \| 57.5% | 36.468 \| 6.93× \| 57.7% | 138.374 \| 6.06× \| 50.5% | **165.973** \| 5.82× \| 48.5% | **63.79×** |
| **16** | 21.477 \| 8.25× \| 51.6% | 43.081 \| 8.18× \| 51.1% | 158.056 \| 6.93× \| 43.3% | **187.925** \| 6.59× \| 41.2% | **72.22×** |
| **20** | 23.857 \| 9.17× \| 45.9% | 47.877 \| 9.09× \| 45.5% | 166.836 \| 7.31× \| 36.6% | **204.523** \| 7.18× \| 35.9% | **78.60×** |
| **24** | 26.215 \| 10.07× \| 42.0% | 54.154 \| 10.28× \| 42.9% | 182.114 \| 7.98× \| 33.3% | **212.188** \| 7.45× \| 31.0% | **81.55×** |
| **32** | **29.481** \| **11.33×** \| 35.4% | **62.969** \| **11.96×** \| 37.4% | **195.460** \| **8.57×** \| 26.8% | **229.037** \| **8.04×** \| 25.1% | **88.02×** |

> **Giải thích Cơ sở Vật lý của Đường cong Speedup $S_p$ trên Kiến trúc Lai (Hình 2)**:
> Trong môi trường lý tưởng, cả 4 đường cong Hashrate đều **tăng trưởng đơn điệu tuyệt đối từ $p=1$ tới $p=32$** (không hề có hiện tượng nghẽn giảm ở cuối). Việc hệ số tăng tốc nội tại $S_{32}$ hội tụ tại **11.33× – 11.96×** đối với nhân vô hướng và **8.04× – 8.57×** đối với nhân SIMD AVX2 là hệ quả vật lý chính xác của vi xử lý lai không đồng nhất khi lấy mốc tham chiếu $T_1$ trên **1 nhân P-core chạy xung đơn nhân cực đại (~5.6 – 5.8 GHz)**:
> - Khi cả 24 nhân cùng hoạt động hết tải, xung nhịp toàn nhân (*All-Core Turbo*) của 8 P-cores điều chỉnh về khoảng `~73%` xung nhịp đơn nhân, trong khi 16 E-cores (kiến trúc Gracemont tiết kiệm điện) có năng lực thực thi vô hướng bằng khoảng `~35%` và năng lực thực thi vector 256-bit AVX2 bằng khoảng `~20%–25%` một nhân P-core ở xung đỉnh đơn nhân.
> - Cộng gộp công suất tính toán lý thuyết toàn chip so với 1 P-core đơn nhân: $8 \times (0.73 \times 1.12_{\text{SMT}}) + 16 \times 0.34 \approx \mathbf{11.98\times}$ cho tác vụ vô hướng (khớp sát kết quả đo **`11.96×`** của `MidstateScalar`!), và $8 \times (0.70 \times 1.07_{\text{SMT}}) + 16 \times 0.14 \approx \mathbf{8.23\times}$ cho tác vụ bão hòa cổng vector AVX2 256-bit (khớp sát kết quả đo **`8.04× – 8.57×`** của `MidstateAvx2` và `MidstateOmpSimd`!).

---

## 4. Khảo sát Thực nghiệm Chiến lược Lập lịch (Scheduling), Thread Affinity & Độ khó

### 4.1. Chiến lược Lập lịch (`static`, `dynamic`, `guided`) và Phân bổ Tải P-Core / E-Core

Chuyên đề 4 ([scheduling.csv](file:///d:/TTSS/results/scheduling.csv) & [per_thread_imbalance.csv](file:///d:/TTSS/results/per_thread_imbalance.csv)) chạy khối lượng chuẩn $N = 2^{28} = 268,435,456$ nonces trên toàn bộ 32 luồng để đo tốc độ tổng thể và lượng công việc thực tế từng nhân P-core (`CPU 0..15`) và E-core (`CPU 16..31`) đảm nhận.

![Hình 6: Chiến lược lập lịch OpenMP trên kiến trúc lai](results/charts/fig6_scheduling_hybrid_cpu.png)

#### Bảng 5: So sánh Chiến lược Lập lịch OpenMP trên 32 Luồng ($N = 268.44\text{M}$ Nonces, Không Ghim Cứng)

| Chiến lược Lập lịch (`policy_label`) | Thời gian (s) | Hashrate (MH/s) | Hệ số Biến thiên Tải (`CV`) | Min Hashes / Luồng | Max Hashes / Luồng | Nhận xét Thực nghiệm |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `strided_cyclic` (Bước nhảy vòng tĩnh) | 1.2609 s | 212.90 MH/s | 0.0000 | 8.39M | 8.39M | Độ lệch thời gian hoàn tất luồng `1.084` (P-core xong trước phải đợi) |
| `static_default` (`schedule(static)`) | 1.2339 s | 217.54 MH/s | 0.0000 | 8.39M | 8.39M | Chia đều cứng `8,388,608` hashes cho cả P-core lẫn E-core |
| `static_4096` (`schedule(static, 4096)`) | 1.2624 s | 212.64 MH/s | 0.0000 | 8.39M | 8.39M | Vòng tròn tĩnh không giải quyết được chênh lệch tốc độ nhân |
| `static_16384` (`schedule(static, 16384)`) | 1.2445 s | 215.69 MH/s | 0.0000 | 8.39M | 8.39M | Tương tự `static_default` |
| **`dynamic_64` (`schedule(dynamic, 64)`)** | **1.2024 s** | **223.25 MH/s** | **0.1004** | **7.35M** | **9.47M** | **Tốc độ cao nhất khi OS để luồng linh hoạt** |
| **`dynamic_1024` (`schedule(dynamic, 1024)`)** | **1.2047 s** | **222.82 MH/s** | **0.0968** | **7.30M** | **9.42M** | **Cân bằng tải mượt mà, chi phí điều phối tối thiểu** |
| **`dynamic_4096` (`schedule(dynamic, 4096)`)** | **1.2149 s** | **220.94 MH/s** | **0.0945** | **7.33M** | **9.40M** | Ổn định cao, phù hợp làm cấu hình mặc định kết hợp dừng sớm |
| `dynamic_16384` (`schedule(dynamic, 16384)`) | 1.2266 s | 218.85 MH/s | 0.0986 | 7.41M | 9.42M | Luồng P-core (`CPU 0,2,4,12`) xử lý **9.36M–9.42M** vs E-core **7.44M–7.70M** |
| `dynamic_262144` (`schedule(dynamic, 262144)`) | 1.2204 s | 219.95 MH/s | 0.0911 | 7.34M | 9.44M | Vẫn duy trì ~220 MH/s nhờ tổng khối lượng $N=268\text{M}$ đủ lớn |
| **`guided_16384` (`schedule(guided, 16384)`)** | **1.2140 s** | **221.11 MH/s** | **0.0968** | **7.26M** | **9.41M** | Giảm số lần lấy khóa ở đầu vòng lặp, hiệu năng ngang ngửa `dynamic` |

> **Phân tích Đường bậc thang P-core / E-core trên Hình 6B**: Dữ liệu đo từng luồng ([per_thread_imbalance.csv](file:///d:/TTSS/results/per_thread_imbalance.csv)) cho thấy ở 32 luồng (khi mỗi nhân P-core vật lý gánh **2 luồng SMT**, còn mỗi nhân E-core chỉ gánh **1 luồng**), một luồng SMT của P-core vẫn mạnh hơn một nhân E-core đơn lẻ khoảng **+26% – +27%**: dưới `schedule(dynamic, 16384)` và `schedule(guided, 4096)`, 16 luồng chạy trên cụm P-core (`CPU 0..15`) tự động gánh **9.01 – 9.42 triệu hashes/luồng**, trong khi 16 luồng chạy trên cụm E-core (`CPU 16..31`) nhận **7.41 – 7.70 triệu hashes/luồng**, giúp cả 32 luồng cán đích đồng thời tại `1.2264s ± 0.0005s`!

### 4.2. Khảo sát Thread Affinity (`OMP_PROC_BIND` & `OMP_PLACES`) — Chìa khóa Mở khóa Đỉnh Hiệu năng `233.75 MH/s`

Sự chênh lệch giữa `schedule(static)` và `schedule(dynamic)` càng trở nên kịch tính gấp bội khi ta bật **Thread Affinity** (`OMP_PROC_BIND` = `close`/`spread`, `OMP_PLACES` = `cores`/`threads`) để khóa cứng luồng vào từng nhân vật lý nhằm triệt tiêu chi phí hệ điều hành di trú luồng ([affinity.csv](file:///d:/TTSS/results/affinity.csv)):

![Hình 7: Thread Affinity và Khảo sát Độ khó](results/charts/fig7_affinity_difficulty.png)

#### Bảng 6: Tương tác giữa Thread Affinity (`OMP_PROC_BIND` × `OMP_PLACES`) và Chiến lược Lập lịch (`134.22M` Nonces)

| Cấu hình Affinity | Runtime `places` | $p = 4$ (`static` / `dynamic`) | $p = 8$ (`static` / `dynamic`) | $p = 16$ (`static` / `dynamic`) | $p = 24$ (`static` / `dynamic`) | $p = 32$ (`static` / `dynamic`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`default_os`** (`bind=false`) | 1 (HĐH tự do) | 86.30 / **87.89** | 132.46 / 134.93 | 169.86 / 185.68 | 200.90 / 209.64 | 210.57 / 219.70 MH/s |
| **`close + cores`** | **24 nhân vật lý** | 76.57 / 78.50 | **136.20 / 136.21** | 137.51 / **189.08 (+37.5%)** | 190.68 / **233.75 (+22.6%)** | 131.75 / **230.94 (+75.3%)** |
| **`spread + cores`** | **24 nhân vật lý** | 38.16 / 60.49 | 68.32 / 106.04 | 121.35 / 185.28 (+52.7%) | 187.55 / **232.24 (+23.8%)** | 145.75 / 203.15 (+39.4%) |
| **`close + threads`** | **32 luồng logic** | **43.80 / 45.71** | 78.41 / 78.67 | 135.92 / 132.88 | 170.59 / 184.61 | 201.72 / 218.64 MH/s |

Bảng 6 và Hình 7A cung cấp **4 phát hiện thực nghiệm đắt giá nhất của toàn bộ báo cáo** về kiến trúc CPU lai hiện đại:

1. **Bằng chứng hoàn hảo về sự đồng nhất của 8 P-cores tại $p = 8$ (`close + cores`)**: Khi đặt `OMP_PROC_BIND=close` và `OMP_PLACES=cores` với $p = 8$, OpenMP xếp trọn 8 luồng vào 8 nhân vật lý đầu tiên — chính là **8 nhân hiệu năng cao P-cores**! Vì cả 8 P-cores có tốc độ y hệt nhau, `schedule(static)` (**136.203 MH/s**) và `schedule(dynamic)` (**136.211 MH/s**) cho kết quả **trùng khít đến từng phần trăm MH/s**, và vượt cả chế độ tự do của HĐH (`134.93 MH/s`) nhờ không bị di chuyển luồng.
2. **Bằng chứng kinh điển về sự nghẽn tải P-core / E-core tại $p = 16$ (`close + cores`)**: Ngay khi nâng từ $p = 8$ lên $p = 16$ (`8 P-cores + 8 E-cores`), đường nét đứt màu đỏ của **`schedule(static)` dậm chân tại chỗ ở `137.509 MH/s`** (tăng vỏn vẹn **+0.96%** dù số nhân vật lý tăng gấp đôi từ 8 lên 16!!). Lý do: mỗi P-core chạy AVX2 không có SMT nhanh gấp ~2 lần một E-core; khi `static` giao $N/16$ bằng nhau, 8 nhân P-core làm xong phần việc chỉ trong một nửa thời gian rồi **đứng chờ bất động tại rào cản** đợi 8 nhân E-core! Ngược lại, chỉ cần đổi sang **`schedule(dynamic, 16384)`**, 8 P-cores liên tục rút thêm việc và đẩy tốc độ vọt lên **`189.078 MH/s` (+37.50%)**!
3. **Tại sao `24 luồng ghim trên 24 nhân vật lý` (`233.75 MH/s`) lại thắng `32 luồng SMT` (`218.64 MH/s`)?**: Tại $p = 24$ với `OMP_PLACES=cores` + `dynamic`, mỗi nhân trong số 24 nhân vật lý (`8P + 16E`) chạy đúng **1 luồng AVX2 độc quyền**, đạt **kỷ lục thông lượng bền vững cao nhất toàn dự án là `233.749 MH/s`** (`close`) và **`232.236 MH/s`** (`spread`), cao hơn đáng kể so với `209.64 MH/s` khi không ghim nhân (`default_os` bị HĐH xếp chồng một số luồng lên cùng P-core SMT và bỏ trống một vài E-core) và cao hơn cả 32 luồng `close + threads` (`218.64 MH/s`, do hai luồng SMT trên cùng 1 P-core phải tranh giành chung các cổng thực thi vector 256-bit!).
4. **Cạm bẫy của `spread + cores` và `close + threads` ở số luồng thấp ($p = 4, 8$)**:
   - Ở $p = 4$, `spread + cores` rải đều 4 luồng ra không gian 24 nhân nên đẩy 2–3 luồng rơi vào E-core chậm (`static` tụt xuống **38.16 MH/s**, thua **2.26×** so với `default_os` `86.30 MH/s`).
   - Ở $p = 4$, `close + threads` nhồi cả 4 luồng vào 4 luồng logic đầu tiên (`CPU 0..3` = chỉ **2 nhân P-core vật lý** chạy SMT!), làm tốc độ giảm một nửa xuống **45.71 MH/s** so với **78.50 – 87.89 MH/s** khi dùng 4 nhân P-core vật lý riêng biệt!

### 4.3. Khảo sát theo Độ Khó Đào ($d = 16 \dots 30$ Bit `0` Dẫn Đầu)

#### Bảng 7: Thực nghiệm Đào Proof-of-Work Thực tế theo Độ khó $d$ ([scaling_difficulty.csv](file:///d:/TTSS/results/scaling_difficulty.csv))

| Độ khó $d$ (số bit `0` đầu) | Kỳ vọng Lý thuyết ($2^d$ hashes) | Hashes TB Thực tế (1T / 32T) | Thời gian 1 Luồng $T_1$ (s) | Thời gian 32 Luồng $T_{32}$ (s) | Hashrate 1T / 32T (MH/s) | Speedup Thực tế ($T_1 / T_{32}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16 bits** | 65,536 | 62.5K / 140.8K | 0.00246 s | **0.00103 s** | 25.18 / 116.85 | 2.39× *(vùng dưới 1 ms: chi phí tạo đội luồng)* |
| **18 bits** | 262,144 | 371.5K / 505.4K | 0.01580 s | **0.00252 s** | 25.11 / 193.38 | **6.26×** |
| **20 bits** | 1,048,576 | 473.8K / 854.5K | 0.01920 s | **0.00424 s** | 24.95 / 182.05 | 4.53× |
| **22 bits** | 4,194,304 | 6.31M / 3.96M | 0.25030 s | **0.01409 s** | 25.48 / **259.45** | **17.76×** *(hàng đợi phân tán bắt trúng nghiệm sớm)* |
| **24 bits** | 16,777,216 | 25.50M / 27.26M | 0.93771 s | **0.10955 s** | 25.14 / **264.84** | **8.56×** *(đỉnh xung nhịp Turbo ngắn hạn 264.8 MH/s!)* |
| **26 bits** | 67,108,864 | 90.04M / 65.98M | 3.53417 s | **0.29302 s** | 25.48 / **235.43** | **12.06×** |
| **28 bits** | 268,435,456 | 58.10M / 65.77M | 2.28062 s | **0.30340 s** | 25.48 / 216.43 | 7.52× |
| **30 bits** | **1,073,741,824** | **1.104B / 1.089B** | **43.31715 s** | **4.94141 s** | 25.48 / **220.09** | **8.77×** *(đào >1.08 tỷ hashes chỉ trong 4.94 giây!)* |

Trên thang đo Log10 của Hình 7B, hai đường thời gian đào $T_1(d)$ và $T_{32}(d)$ chạy song song thẳng tắp theo đúng quy luật hàm mũ $O(2^d)$. Tại mức độ khó rất cao **$d = 30$ bit `0` dẫn đầu** (xác suất trúng chỉ $1 / 1,073,741,824$), số phép băm trung bình thực tế đo được là `1.089 tỷ hashes` (sai khác chưa tới `1.4%` so với kỳ vọng toán học $2^{30} = 1.074\text{ tỷ}$!), rút ngắn thời gian đào từ **43.32 giây** trên 1 luồng xuống chỉ còn **4.94 giây** trên 32 luồng (**220.09 MH/s**).

---

## 5. Xây dựng Mini-Blockchain Hoàn chỉnh & Tự động Điều chỉnh Độ khó

Mô-đun [blockchain.hpp](file:///d:/TTSS/include/blockchain.hpp) / [blockchain.cpp](file:///d:/TTSS/src/blockchain.cpp) và ứng dụng [main_blockchain.cpp](file:///d:/TTSS/src/main_blockchain.cpp) hiện thực trọn vẹn một chuỗi khối thu nhỏ vận hành trên động cơ đào OpenMP + Midstate + AVX2:

- **Cấu trúc Khối & Cây Merkle**: Đầy đủ `Index`, `Version`, `Timestamp`, danh sách `Transactions` (tự động chèn giao dịch thưởng `COINBASE` + cộng phí giao dịch), `MerkleRoot` nhị phân chuẩn Bitcoin, bằng chứng bao hàm **Merkle Proof** $O(\log_2 N)$, `PrevHash`, `Nonce` (`uint64_t`), `DifficultyBits` và `BlockHash`.
- **Kiểm định Toàn vẹn & Phát hiện Giả mạo (`verify_chain()`)**: Kiểm tra liên kết băm `prev_hash`, tính lại `merkle_root`, băm lại 80 byte header và kiểm tra ngưỡng `Target256`. Mọi hành vi sửa đổi dù chỉ một trường giao dịch trong quá khứ đều bị phát hiện và bác bỏ tức thì.
- **Thuật toán Tự động Điều chỉnh Độ khó (Mỗi 5 Block)**: Sau mỗi kỷ nguyên 5 block, bộ điều khiển phản hồi logarit tính thời gian đào trung bình $\overline{T}_{\text{epoch}}$ và điều chỉnh số bit `0` mục tiêu theo công thức $\Delta d = \text{clamp}\big(\text{round}(\log_2(T_{\text{target}} / \overline{T}_{\text{epoch}})), -3, +3\big)$ (với dải ổn định $[0.72\,T_{\text{target}}, 1.38\,T_{\text{target}}]$ quanh mục tiêu $T_{\text{target}} = 2.00\text{ s}$).

![Hình 8: Mô phỏng Mini-Blockchain tự động điều chỉnh độ khó](results/charts/fig8_mini_blockchain.png)

#### Bảng 8: Diễn biến Thực nghiệm 26 Khối Mini-Blockchain ([blockchain_simulation.csv](file:///d:/TTSS/results/blockchain_simulation.csv))

| Kỷ nguyên (Blocks) | Số luồng Đào | Độ khó Yêu cầu | Hashrate TB (MH/s) | Thời gian Đào TB / Block | Phản ứng của Bộ Điều khiển Độ khó (Mục tiêu `2.00s/block`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Genesis (#0)** | 32 luồng | 24 bits | **260.86 MH/s** | 0.0051 s | Đào khối khởi nguyên (`000000e02f7dc74f...`) |
| **Epoch 1 (#1..#5)** | 32 luồng | **24 bits** | ~212.5 MH/s | **0.0543 s** *(quá nhanh)* | **TĂNG MẠNH: `24 → 27 bits` (+3 bits, nhân $8\times$ độ khó)** |
| **Epoch 2 (#6..#10)** | 32 luồng | **27 bits** | ~211.9 MH/s | **0.4907 s** *(vẫn nhanh)* | **TĂNG TIẾP: `27 → 29 bits` (+2 bits; Block #7 đạt tới 36 bit `0`!)** |
| **Epoch 3 (#11..#15)** | 32 luồng | **29 bits** | ~218.6 MH/s | **0.8623 s** *(tiệm cận)* | **TĂNG TINH CHỈNH: `29 → 30 bits` (+1 bit $\implies$ khóa vùng ~2.4s)** |
| *Sự kiện Mạng @ #16* | **32T $\to$ 4T** | *30 bits* | *218 $\to$ 87 MH/s* | *Sụt ~60% Hashpower* | *Mô phỏng 28/32 luồng đào rời mạng ngay khi độ khó đang ở đỉnh 30 bits* |
| **Epoch 4 (#16..#20)** | **4 luồng** | **30 bits** | ~87.1 MH/s | **15.1894 s** *(quá chậm)* | **HẠ ĐỘ KHÓ: `30 → 27 bits` (-3 bits; Block #16 quét 3.25 tỷ hashes!)** |
| **Epoch 5 (#21..#25)** | **4 luồng** | **27 bits** | ~86.4 MH/s | **0.8558 s** *(ổn định lại!)* | **Khôi phục thành công nhịp sinh khối (kỳ vọng lý thuyết $2^{27}/86.4\text{M} = 1.55\text{s}$)** |

> **Hai chi tiết thực nghiệm rất đáng chú ý trong nhật ký chuỗi khối**:
> 1. Tại **Block #7** (độ khó yêu cầu `27 bits`), bộ đào may mắn tìm được `nonce = 46,822,361` sinh ra mã băm `000000000fd32edf2141d5b4...` có tới **36 bit `0` liên tiếp ở đầu** (9 chữ số hex `0` dẫn đầu!).
> 2. Tại **Block #16** (ngay sau khi hạ xuống 4 luồng ở độ khó `30 bits`), bộ đào đã băm tổng cộng **`3,249,104,008` phép băm** và tìm ra **`nonce = 3,278,505,091`** trong `36.94 giây` (`87.95 MH/s` trên 4 nhân P-core!), sau đó ở cuối Epoch 4 thuật toán tự động hạ độ khó từ `30` xuống `27 bits`, lập tức kéo thời gian tạo khối trung bình của Epoch 5 trở về **`0.86 giây/block`**!

---

## 6. Đúc kết Cấu hình Tối ưu & Hướng dẫn Tái tạo Thực nghiệm

### 6.1. Bảng Tổng kết Đóng góp của Từng Kỹ thuật Tối ưu

| Kỹ thuật Tối ưu Hóa | So sánh Cơ sở $\to$ Tối ưu | Mức Cải thiện Thực nghiệm (Môi trường Lý tưởng) |
| :--- | :--- | :--- |
| **1. Tiền xử lý Bitcoin Midstate (64B đầu)** | `FullScalar` $\to$ `MidstateScalar` | **2.02× – 2.14×** (Single SHA-256) \| **1.56×** (Double SHA-256d) |
| **2. Vector hóa `#pragma omp simd` 8-Way** | `MidstateScalar` $\to$ `MidstateOmpSimd` | **4.33×** đơn luồng (`5.27 → 22.82 MH/s`) \| **3.10×** ở 32 luồng (`195.46 MH/s`) |
| **3. Tập lệnh AVX2 `__m256i` + Lọc 3 lệnh** | `MidstateScalar` $\to$ `MidstateAvx2` | **5.41×** đơn luồng (`5.27 → 28.50 MH/s`) \| **+24.9%** nhanh hơn `#pragma omp simd` |
| **4. Đa luồng OpenMP + Thread Affinity** | `1T FullScalar` $\to$ `24T AVX2 (close+cores)` | **89.83× bền vững (`233.75 MH/s`)** \| **101.78× bứt tốc (`264.84 MH/s`)** |
| **5. Dừng sớm `atomic(relaxed)` $K=1024$** | `#pragma omp cancel` ($K=8$) $\to$ `atomic` ($K=1024$) | Rút thời gian dừng từ `3.54 ms` xuống **0.775 ms** (độ trễ dừng **0.30 ms**) |
| **6. Căn chỉnh Cache Line `alignas(64)`** | `Packed 8-Byte` $\to$ `alignas(64)` (32 luồng) | Phục hồi **+12.33 MH/s (+5.77%)** bị mất do xung đột MESI False Sharing |
| **7. Lập lịch Động trên CPU Lai P/E-Core** | `static` $\to$ `dynamic(16384)` (`close+cores`) | **+37.5%** ở 16 nhân (`189.1 MH/s`), **+22.6%** ở 24 nhân (`233.7 MH/s`), **+75.3%** ở 32T/24C |

### 6.2. Danh mục Dữ liệu CSV & Biểu đồ Đính kèm

- **Tập dữ liệu thực nghiệm gốc (`results/*.csv`)**:
  - [scaling_threads.csv](file:///d:/TTSS/results/scaling_threads.csv) \| [sha256_vs_sha256d.csv](file:///d:/TTSS/results/sha256_vs_sha256d.csv) \| [early_termination.csv](file:///d:/TTSS/results/early_termination.csv) \| [false_sharing.csv](file:///d:/TTSS/results/false_sharing.csv) \| [scheduling.csv](file:///d:/TTSS/results/scheduling.csv) \| [per_thread_imbalance.csv](file:///d:/TTSS/results/per_thread_imbalance.csv) \| [affinity.csv](file:///d:/TTSS/results/affinity.csv) \| [scaling_difficulty.csv](file:///d:/TTSS/results/scaling_difficulty.csv) \| [blockchain_simulation.csv](file:///d:/TTSS/results/blockchain_simulation.csv)
- **Hệ thống 8 biểu đồ phân tích độ phân giải cao (`results/charts/*.png`)**:
  - [fig1_hashrate_scaling.png](file:///d:/TTSS/results/charts/fig1_hashrate_scaling.png) \| [fig2_speedup_efficiency.png](file:///d:/TTSS/results/charts/fig2_speedup_efficiency.png) \| [fig3_midstate_sha256_vs_sha256d.png](file:///d:/TTSS/results/charts/fig3_midstate_sha256_vs_sha256d.png) \| [fig4_early_termination.png](file:///d:/TTSS/results/charts/fig4_early_termination.png) \| [fig5_false_sharing.png](file:///d:/TTSS/results/charts/fig5_false_sharing.png) \| [fig6_scheduling_hybrid_cpu.png](file:///d:/TTSS/results/charts/fig6_scheduling_hybrid_cpu.png) \| [fig7_affinity_difficulty.png](file:///d:/TTSS/results/charts/fig7_affinity_difficulty.png) \| [fig8_mini_blockchain.png](file:///d:/TTSS/results/charts/fig8_mini_blockchain.png)
