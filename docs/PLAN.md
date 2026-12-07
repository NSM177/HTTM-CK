# Kế hoạch triển khai: Mini DeepSeek-V3
## Tái hiện Auxiliary-Loss-Free Load Balancing và Multi-Token Prediction trên Kaggle

> Trạng thái: **BẢN NHÁP, chờ nhóm duyệt**. Chưa viết code cho đến khi cả nhóm xác nhận kế hoạch (mục 0.3).
> Nguồn chính: DeepSeek-V3 Technical Report (arXiv:2412.19437), §2.1.2 (DeepSeekMoE và Auxiliary-Loss-Free Load Balancing), §2.2 (Multi-Token Prediction), §4.5 (các ablation). Tài liệu phụ: *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts* (Wang et al., 2024, arXiv:2408.15664), là bài gốc của cơ chế bias.
> Quy ước: mọi con số về Kaggle (GPU, quota, RAM, disk, thời gian) trong tài liệu này là **giá trị dự kiến, phải đo lại** ở task M3-1. Mọi con số trích từ bài báo phải ghi rõ số bảng/trang khi đưa vào báo cáo. Tài liệu này cố ý **không** chép số liệu từ bài báo.

---

## 0. Tóm tắt điều hành

### 0.1 Ý tưởng
Tự xây một Transformer MoE nhỏ (~15–20M tham số tổng, ~5M tham số kích hoạt mỗi token), huấn luyện từ đầu trên một tập con TinyStories, rồi chạy một **thí nghiệm giai thừa 2×2**:

| | NTP | MTP (D=2) |
|---|---|---|
| **Aux loss (baseline)** | EXP-01 | EXP-03 |
| **Aux-loss-free (bias + seq-wise aux rất nhỏ)** | EXP-02 | EXP-04 |

- So sánh **theo hàng** (01↔02, 03↔04) đo hiệu quả của kỹ thuật A.
- So sánh **theo cột** (01↔03, 02↔04) đo hiệu quả của kỹ thuật B.
- Thiết kế 2×2 còn cho phép kiểm tra **tương tác**: MTP có làm thay đổi hành vi cân bằng tải hay không.

### 0.2 Các quyết định kỹ thuật quan trọng (giải thích ngắn)
| Quyết định | Lựa chọn đề xuất | Vì sao |
|---|---|---|
| Hàm gating | **Sigmoid + chuẩn hoá trên các expert được chọn** cho **cả 4** thí nghiệm | DeepSeek-V3 dùng sigmoid. Nếu baseline dùng softmax còn bản đề xuất dùng sigmoid thì đã thay đổi 2 yếu tố cùng lúc, kết quả không còn so sánh sạch. |
| Số expert | **8 routed + 1 shared, Top-2** (phương án dự phòng: 4 routed, Top-2) | Với 4 expert Top-2, mỗi token đã dùng một nửa số expert nên mức mất cân bằng tối đa rất hạn chế, khó thấy khác biệt giữa hai phương pháp. 8 expert cho tín hiệu rõ hơn mà vẫn nhẹ. |
| Tokenizer | **Tự huấn luyện BPE, vocab 8192**, chỉ trên tập train | Với d_model 256, nếu dùng GPT-2 (vocab ~50k) thì embedding + output head chiếm phần lớn tham số và bộ nhớ, che lấp phần MoE. TinyStories có từ vựng đơn giản nên 8k là đủ. Huấn luyện chỉ trên train để tránh leakage. |
| Ngân sách huấn luyện | **Cố định theo số token / số step**, không theo epoch | Bốn thí nghiệm phải thấy đúng cùng một lượng dữ liệu. Chạy 5–10 epoch trên tập con nhỏ dễ overfit; tốt hơn là 1–2 epoch trên tập con lớn hơn. |
| Chuẩn bị dữ liệu | **Packing** (nối các truyện bằng `<eos>` rồi cắt thành đoạn dài `seq_len`) cho train; ghi rõ trong báo cáo | Không lãng phí compute cho padding. Phần padding/truncation vẫn được triển khai và dùng cho phần đánh giá theo từng truyện (tuỳ chọn). |
| Precision | **fp16 AMP + GradScaler**; router và aux loss tính bằng fp32 | GPU của Kaggle (T4/P100) không hỗ trợ bf16 tốt. Router rất nhạy với sai số số học. |
| Khối Transformer trong module MTP | **Khối dense** (attention + FFN thường) | Giảm độ phức tạp, và chỉ số load balancing chỉ đo trên các lớp MoE của mô hình chính, nên không bị nhiễu. Ghi vào danh sách giản lược. |
| Chỉ số so sánh chất lượng | Val loss / perplexity của **head chính (NTP)** | Module MTP bị bỏ khi suy luận (giống DeepSeek-V3), nên so sánh công bằng phải dùng cùng một head. |

### 0.3 Cần nhóm xác nhận trước khi code
1. Deadline thật: kế hoạch giả định **6 tuần**; có phương án nén còn 4 tuần (mục 6.3).
2. Cấu hình 8 expert Top-2 thay vì 4 expert Top-2 (vẫn giữ 4 expert làm dự phòng).
3. Tự huấn luyện tokenizer BPE 8k.
4. Mỗi thành viên dùng **quota Kaggle của tài khoản riêng** để chạy song song (mục 11).
5. Dùng GitHub làm repo chung (cần để lưu git commit cho từng experiment).

---

## 1. Tổng quan kiến trúc hệ thống

### 1.1 Kiến trúc mô hình (Mini DeepSeek-V3)

```mermaid
flowchart TB
    T["Token IDs t_1..t_T"] --> E["Embedding (dùng chung)"]
    E --> B1["Block 1: RMSNorm → Causal MHA + RoPE → RMSNorm → MoE"]
    B1 --> B2["Block 2"] --> B3["Block 3"] --> B4["Block 4"]
    B4 --> N["Final RMSNorm"] --> H0["hidden h⁰"]
    H0 --> OH["Output Head (dùng chung)"] --> L0["logits depth 0: dự đoán t_{i+1} (NTP)"]

    H0 --> M1["MTP module k=1"]
    E -. "Emb(t_{i+1})" .-> M1
    M1 --> H1["h¹"] --> OH1["Output Head (dùng chung)"] --> L1["dự đoán t_{i+2}"]
    H1 --> M2["MTP module k=2"]
    E -. "Emb(t_{i+2})" .-> M2
    M2 --> H2["h²"] --> OH2["Output Head (dùng chung)"] --> L2["dự đoán t_{i+3}"]
```

Lớp MoE bên trong mỗi block:

```mermaid
flowchart LR
    X["u_t (hidden của token)"] --> R["Router: s_i = sigmoid(u_t · e_i)"]
    R --> SEL["Chọn Top-K theo (s_i + b_i)"]
    BIAS["bias b_i (buffer, không có gradient)"] --> SEL
    R --> W["Trọng số g_i = s_i / Σ s_j trên các expert được chọn (KHÔNG cộng bias)"]
    SEL --> W
    X --> SH["Shared expert"]
    SEL --> EX["Routed experts 1..8 (SwiGLU FFN)"]
    EX --> SUM["Σ g_i · FFN_i(u_t)"]
    W --> SUM
    SH --> OUT["output = u_t + shared + Σ ..."]
    SUM --> OUT
    SEL --> STAT["đếm token/expert → stats"]
```

### 1.2 Kỹ thuật A: hai cơ chế cân bằng tải (theo §2.1.2)

Ký hiệu: N_r là số routed expert, K_r là Top-K, T là số token.

**Gating (giống nhau ở cả hai phương pháp):**
- s_{i,t} = Sigmoid(u_t^T e_i)
- Chọn expert: tập Top-K_r theo **s_{i,t} + b_i**
- Trọng số kết hợp: g_{i,t} = s_{i,t} / Σ_{j∈TopK} s_{j,t}. Bias **chỉ** quyết định chọn expert nào, **không** đi vào trọng số. Đây là điểm cốt lõi, phải có unit test riêng.

**Baseline (EXP-01, EXP-03): Auxiliary loss**
- b_i = 0 và không cập nhật.
- L_bal = α · Σ_i f_i · P_i, trong đó f_i = (N_r / (K_r·T)) · Σ_t 1[expert i được chọn cho token t] và P_i = (1/T) · Σ_t s'_{i,t}, với s'_{i,t} = s_{i,t} / Σ_j s_{j,t}.
- Tính **theo từng sequence** (T = độ dài một sequence), sau đó lấy trung bình trên batch. Dùng đúng công thức này cho cả hai nhánh để chỉ α và bias khác nhau.
- α_baseline: giá trị “bình thường” của các MoE dùng aux loss, đề xuất 0.01. Tuỳ chọn: sweep nhỏ {0.003, 0.01, 0.03} trong pilot để baseline không bị yếu một cách không công bằng.

**Đề xuất (EXP-02, EXP-04): Auxiliary-loss-free**
- Mỗi lớp MoE có vector bias b ∈ R^{N_r} riêng (register_buffer).
- Sau **mỗi optimizer step**: đếm load_i (số token-assignment của expert i trong cả batch, cộng dồn qua mọi micro-batch nếu dùng gradient accumulation), so với trung bình mean_load = (T_batch · K_r) / N_r.
  - load_i > mean_load (quá tải): b_i ← b_i − γ
  - load_i < mean_load (thiếu tải): b_i ← b_i + γ
  - Viết gọn: b_i ← b_i + γ · sign(mean_load − load_i)
- Vẫn giữ **complementary sequence-wise auxiliary loss** với α rất nhỏ (đề xuất 1e-4; kiểm tra lại giá trị trong bài báo). Mục đích: tránh mất cân bằng cực đoan **bên trong một sequence**. Vì vậy phương pháp này **không** có nghĩa là bỏ hết mọi auxiliary loss.
- γ (bias update speed): bài báo dùng giá trị nhỏ ở quy mô lớn. Ở quy mô nhỏ cần pilot {1e-3, 1e-2} **một lần**, chốt và dùng chung cho EXP-02/04.
- Khi eval: bias vẫn được dùng để chọn expert nhưng **không cập nhật**.

**Phân biệt batch-wise và sequence-wise (phải giải thích trong báo cáo):**
- Bias được cập nhật từ thống kê **cả batch**, tức là nó cân bằng tải ở cấp batch. Ràng buộc này lỏng hơn: trong một sequence, các expert vẫn được phép chuyên môn hoá theo domain/chủ đề.
- Sequence-wise aux loss ép cân bằng **trong từng sequence**, chặt hơn và có thể làm hại chất lượng nếu α lớn. Vì thế DeepSeek-V3 chỉ giữ nó với α cực nhỏ, như một lớp “bảo hiểm”.
- Ablation tuỳ chọn EXP-02b: bias + α = 0 (thuần tuý không aux), để cho thấy vai trò của số hạng sequence-wise.

**Giản lược so với bản gốc:** không có node-limited routing (chỉ 1 GPU), không có expert parallelism, không có MLA (dùng MHA thường), không có FP8, không token dropping (giống V3).

### 1.3 Kỹ thuật B: Multi-Token Prediction (theo §2.2)

Với độ sâu k = 1..D (dự án dùng D=2), mỗi module MTP_k gồm: embedding **dùng chung** với mô hình chính, output head **dùng chung**, một khối Transformer TRM_k riêng và một ma trận chiếu M_k ∈ R^{d×2d} riêng.

- h'^k_i = M_k · [ RMSNorm(h^{k−1}_i) ; RMSNorm(Emb(t_{i+k})) ], phép nối theo chiều đặc trưng.
- h^k_{1:T−k} = TRM_k(h'^k_{1:T−k}), có causal mask.
- P^k_{i+k+1} = OutHead(h^k_i)
- L^k_MTP = CrossEntropy(P^k, t_{2+k : T+1})
- L_MTP = (λ / D) · Σ_k L^k_MTP
- **Tổng loss:** L = L_main + L_MTP + L_bal (+ không có L_bal trong nhánh aux-free, chỉ có số hạng seq-wise với α nhỏ)

**Giải thích dễ hiểu:**
- Ở vị trí i, depth 0 dự đoán t_{i+1}.
- Depth 1 đã “biết” t_{i+1} (qua Emb(t_{i+1})) và dự đoán t_{i+2}.
- Depth 2 biết thêm t_{i+2} và dự đoán t_{i+3}.

Chuỗi nhân quả được giữ trọn vẹn, nên đây là dự đoán **tuần tự**, khác với các cách song song dùng nhiều head độc lập.

**Shape (B = batch, T = seq_len, d = d_model):**

| Depth | Input hidden | Token embedding dùng | Độ dài hữu dụng | Target |
|---|---|---|---|---|
| 0 | — | t_{1..T} | T | t_{2..T+1} |
| 1 | h⁰[:, 0:T−1] | Emb(t_{2..T}) | T−1 | t_{3..T+1} |
| 2 | h¹[:, 0:T−2] | Emb(t_{3..T−1}) | T−2 | t_{4..T+1} |

Để có t_{T+1}, mỗi mẫu cần độ dài **T + 1 + D** token (data loader cắt chunk dài `seq_len + 1 + D`). Dùng chung kích thước chunk này cho cả NTP để dữ liệu giống hệt nhau.

**Causal masking:** mỗi TRM_k dùng causal mask chuẩn. Kiểm tra bằng unit test kiểu “perturbation”: thay token ở vị trí > i+k thì logits depth k tại vị trí i phải **không đổi**.

**Khi suy luận:** bỏ module MTP. Mô hình chính của NTP và MTP có **cùng số tham số**; chỉ chi phí lúc huấn luyện khác nhau.

**λ:** bài báo giảm λ theo thời gian huấn luyện. Đề xuất dùng λ = 0.3 cố định (tuỳ chọn: 0.3 → 0.1 ở 30% step cuối); ghi rõ trong báo cáo.

### 1.4 Danh sách giản lược so với DeepSeek-V3 (đưa vào báo cáo)
| DeepSeek-V3 | Mini (dự án) |
|---|---|
| 671B tổng / 37B kích hoạt | ~15–20M tổng / ~5M kích hoạt |
| MLA (Multi-head Latent Attention) | MHA + RoPE |
| 256 routed + 1 shared, Top-8, node-limited | 8 routed + 1 shared, Top-2, không node-limit |
| Vài lớp đầu là dense FFN | Tất cả lớp là MoE (tuỳ chọn: lớp 1 dense) |
| MTP D=1, TRM_k chứa MoE | MTP D=2, TRM_k dense |
| FP8, DualPipe, expert parallelism | fp16 AMP, 1 GPU |
| 14.8T token đa ngôn ngữ | ~50–200M token TinyStories (chốt sau benchmark) |

---

## 2. Luồng dữ liệu và luồng huấn luyện

### 2.1 Luồng dữ liệu (làm **một lần**, dùng chung cho cả 4 thí nghiệm)

```mermaid
flowchart LR
    A["HF: roneneldan/TinyStories"] --> B["Kiểm tra: số truyện, dung lượng, độ dài"]
    B --> C["Làm sạch + chuẩn hoá khoảng trắng + khử trùng lặp exact-hash"]
    C --> D["Split theo truyện: train subset / val (tách từ train) / test = split validation chính thức"]
    D --> E["Huấn luyện BPE 8k CHỈ trên train subset"]
    E --> F["Tokenize → nối bằng <eos> → mảng uint16"]
    F --> G["train.bin / val.bin / test.bin + meta.json (hash, số token)"]
    G --> H["Upload thành Kaggle Dataset có phiên bản"]
    H --> I["DataLoader: memmap, cắt chunk seq_len+1+D, seed cố định"]
```

**Chống leakage:**
- Chia theo **truyện**, không chia theo chunk.
- Khử trùng lặp exact-hash trước khi chia; báo cáo số truyện trùng giữa các split (kỳ vọng là 0).
- Tokenizer chỉ học từ train.
- Test chỉ chạy **một lần** ở cuối, không dùng để chọn hyperparameter.

### 2.2 Luồng huấn luyện (mỗi optimizer step)

```mermaid
flowchart TB
    S["Lấy batch (B, seq_len+1+D)"] --> F["Forward, autocast fp16"]
    F --> L0["L_main = CE(depth 0)"]
    F --> LM["L_MTP = λ/D · Σ CE(depth k) (chỉ khi MTP)"]
    F --> LB["L_bal: α_base (baseline) hoặc α_seq nhỏ (aux-free)"]
    L0 --> TOT["L = L_main + L_MTP + L_bal"]
    LM --> TOT
    LB --> TOT
    TOT --> BW["backward (GradScaler) → clip grad 1.0 → AdamW step → LR scheduler"]
    BW --> BU{"aux-free?"}
    BU -- "có" --> UPD["Mỗi lớp MoE: b ← b + γ·sign(mean_load − load), load gom từ mọi micro-batch"]
    BU -- "không" --> LOG
    UPD --> LOG["Ghi log: loss từng thành phần, load/expert/layer, MaxVio, tok/s, mem"]
    LOG --> EV{"step % eval_every == 0?"}
    EV -- "có" --> VAL["Validate: val loss, ppl, acc theo depth, load trên val (bias đóng băng)"]
    EV --> CK{"step % ckpt_every == 0?"}
    CK -- "có" --> SAVE["Checkpoint: model, optimizer, scaler, scheduler, bias buffers, RNG states, step, data cursor"]
```

---

## 3. Phân chia vai trò

| | Member 1: Model & Load Balancing | Member 2: MTP & Training | Member 3: Data, Kaggle & Evaluation |
|---|---|---|---|
| Sở hữu code | `model/` (trừ `mtp.py`) | `model/mtp.py`, `training/` | `data/`, `eval/`, `utils/`, `scripts/`, `notebooks/` |
| Sở hữu thí nghiệm | Phân tích Experiment A (01↔02, 03↔04) | Phân tích Experiment B (01↔03, 02↔04) | Điều phối chạy, bảng/biểu đồ tổng hợp |
| Báo cáo | §2 (phần MoE), §3, phần A của §7 | §2 (phần MTP), §4, phần B của §7 | §1, §5, §6, §8 (cùng cả nhóm), tổng hợp |
| Review chéo | Review code của M2 | Review code của M3 | Review code của M1 |

**Quy tắc phối hợp:**
- Mọi thay đổi vào `main` đi qua Pull Request và cần **1 người review khác**.
- Interface ở mục 9 được chốt ở Tuần 1. Muốn đổi interface phải báo cả nhóm.
- Mỗi người tự chạy ít nhất 1/3 số run trên tài khoản Kaggle của mình, để ai cũng chạm vào pipeline thật.
- Họp sync 2 lần/tuần (15–20 phút): việc đã xong, việc đang bị chặn, việc tiếp theo.

---

## 4. Danh sách task chi tiết

Ký hiệu: **C-x** là task chung, **M1-x / M2-x / M3-x** là task theo thành viên. Mỗi task có: người phụ trách, mục tiêu, công việc, input, output, tiêu chí hoàn thành, dependency.

### 4.1 Task chung

**C-1. Đọc bài báo và chốt thiết kế** (cả nhóm; điều phối: M1)
- Mục tiêu: cả 3 người hiểu cùng một cách về hai kỹ thuật; chốt kiến trúc và interface.
- Công việc: đọc §2.1.2, §2.2, §4.5 (V3) và bài arXiv:2408.15664. Mỗi người trình bày phần mình 15 phút. Chốt cấu hình ban đầu, interface ở mục 9, danh sách giản lược ở mục 1.4.
- Input: bài báo, repo GitHub DeepSeek-V3 (tham khảo `inference/model.py` cho cách viết Gate/MoE).
- Output: `docs/paper_notes.md` (công thức, mỗi công thức ghi kèm số trang), `docs/design.md` (interface đã chốt).
- Hoàn thành khi: cả 3 người ký duyệt `design.md`; mọi công thức có tham chiếu trang/section.
- Dependency: không có.

**C-2. Tích hợp và smoke test** (cả nhóm; điều phối: M2)
- Mục tiêu: pipeline chạy đầu-cuối cho cả 4 cấu hình.
- Công việc: chạy `configs/smoke.yaml` (mô hình rất nhỏ, khoảng 200 step) cho 4 cấu hình trên Kaggle. Kiểm tra loss giảm, không NaN, có gradient ở mọi tham số cần học, bias thay đổi đúng chiều, checkpoint/resume cho ra kết quả khớp.
- Input: M1-4, M1-5, M2-3, M2-6, M2-7, M3-4, M3-5.
- Output: notebook smoke test có output lưu trên Kaggle; issue list.
- Hoàn thành khi: cả 4 cấu hình chạy xong; checklist DoD Phase 4 (mục 13) đạt hết.
- Dependency: Phase 3 xong.

**C-3. Chạy thí nghiệm chính** (cả nhóm, chia run theo tài khoản; điều phối: M3)
- Mục tiêu: có kết quả EXP-01..04 (seed 42 trước, sau đó seed 43 và 44).
- Công việc: chạy theo lịch ở mục 10.4. Mỗi run lưu đầy đủ artefact theo mục 7.
- Hoàn thành khi: mỗi run có `summary.json` hợp lệ (đủ trường), có biểu đồ, có checkpoint cuối.
- Dependency: M3-6 (cấu hình đã chốt).

**C-4. Báo cáo cuối** (cả nhóm; điều phối: M3)
- Xem mục 8 của đề bài và phần phân công ở mục 3.

### 4.2 Member 1: Model Architecture & Load Balancing

**M1-1. Ghi chú bài báo phần Load Balancing**
- Mục tiêu: hiểu chính xác gating sigmoid, bias, seq-wise aux loss, và vì sao bias không đi vào trọng số.
- Công việc: viết lại các công thức kèm ví dụ số tay (2 token, 4 expert): tính s, chọn Top-2 có bias và không bias, tính g. So sánh với hàm `Gate` trong repo DeepSeek-V3.
- Input: §2.1.2, §4.5.2–4.5.3, arXiv:2408.15664.
- Output: phần LB trong `docs/paper_notes.md`.
- Hoàn thành khi: M2 đọc và tự làm lại được ví dụ số tay.
- Dependency: không có.

**M1-2. Backbone Transformer**
- Mục tiêu: có khối Transformer decoder-only chuẩn.
- Công việc: `RMSNorm`, `CausalSelfAttention` (MHA, RoPE, dùng `F.scaled_dot_product_attention(is_causal=True)`), `SwiGLUFFN`, `Block` (pre-norm, residual), chọn được FFN dense hoặc MoE qua config.
- Input: `design.md`.
- Output: `model/norm.py`, `model/attention.py`, `model/ffn.py`, `model/block.py`.
- Hoàn thành khi: test shape đạt; test causal attention đạt (đổi token tương lai, output quá khứ không đổi); mô hình dense nhỏ overfit được 1 batch (loss < 0.1).
- Dependency: C-1.

**M1-3. Router**
- Mục tiêu: gating sigmoid, chọn Top-K theo s + b, trọng số từ s.
- Công việc: lớp `Router` với `e` (Linear, không bias), buffer `expert_bias` (khởi tạo 0), tính toán bằng fp32. Trả về `RouterOutput` (mục 9).
- Input: M1-2.
- Output: `model/router.py`.
- Hoàn thành khi: qua các test T-R1..T-R4 (M1-6).
- Dependency: M1-2.

**M1-4. MoE layer**
- Mục tiêu: dispatch token đến expert, kết hợp đầu ra, ghi lại stats.
- Công việc: N_r routed expert + N_s shared expert (SwiGLU). Dispatch theo vòng lặp qua expert với `index_select` / `index_add_` (đủ nhanh với 8 expert, dễ đọc và dễ debug). Không drop token. Trả về `MoEOutput` gồm `load_counts` (N_r,), `scores_mean` (N_r,), `aux_loss`.
- Input: M1-3.
- Output: `model/moe.py`.
- Hoàn thành khi: output khớp với một bản cài đặt “ngây thơ” (vòng lặp qua từng token) với sai số < 1e-5 ở fp32; tổng `load_counts` = B·T·K.
- Dependency: M1-3.

**M1-5. Cơ chế cân bằng tải**
- Mục tiêu: cài đặt baseline aux loss và aux-free bias update dưới cùng một interface.
- Công việc: `sequence_wise_aux_loss(scores, topk_idx, n_experts, k)` theo đúng công thức mục 1.2. Lớp `BiasBalancer` có `accumulate(load_counts)` (gọi sau mỗi micro-batch) và `step()` (gọi sau optimizer step; reset bộ đếm). Hàm `build_balancer(cfg)` trả về `NoBiasUpdate` (baseline) hoặc `SignBiasUpdate(gamma)`.
- Input: M1-4.
- Output: `model/balancing.py`.
- Hoàn thành khi: qua T-B1..T-B5; bias không nằm trong `model.parameters()` của optimizer; bias **có** trong `state_dict`.
- Dependency: M1-4.

**M1-6. Unit test cho routing và load balancing**
- Mục tiêu: chứng minh tính đúng đắn của cơ chế.
- Công việc (`tests/test_router.py`, `tests/test_balancing.py`):
  - T-R1: Top-K luôn trả về K expert khác nhau; Σ trọng số = 1.
  - T-R2: **Bias đổi lựa chọn nhưng không đổi trọng số.** Đặt b lớn cho expert j: j phải được chọn, và trọng số = s_j / Σ s trên tập được chọn (tính tay để so).
  - T-R3: Router không nhận gradient qua đường bias (`expert_bias.grad is None`).
  - T-R4: router tính bằng fp32 kể cả khi chạy trong autocast fp16.
  - T-B1: aux loss đạt giá trị nhỏ nhất (= α) khi phân phối đều tuyệt đối; lớn hơn khi lệch (kiểm tra bằng input dựng sẵn).
  - T-B2: expert quá tải thì bias giảm đúng γ; thiếu tải thì tăng đúng γ; tải đúng bằng trung bình thì giữ nguyên.
  - T-B3: với gradient accumulation, load được cộng dồn và bias chỉ cập nhật 1 lần mỗi optimizer step.
  - T-B4: mô phỏng: router có độ lệch cố định (một expert bị ưu tiên mạnh). Chạy 500 bước update bias (không cần huấn luyện) thì MaxVio giảm mạnh.
  - T-B5: ở `model.eval()` bias không thay đổi.
- Hoàn thành khi: `pytest tests/` xanh trên máy local và trên Kaggle.
- Dependency: M1-5.

**M1-7. Chỉ số và logging expert load** (cùng M3-5)
- Mục tiêu: có các chỉ số chuẩn cho kỹ thuật A.
- Công việc: trong `eval/metrics.py` cài
  - `load_fraction` (N_layers × N_r)
  - `maxvio` = max_i load_i / mean_load − 1 (định nghĩa theo arXiv:2408.15664; ghi rõ trong báo cáo)
  - `cv` = std/mean
  - `utilization` = tỉ lệ expert có load ≥ 0.5·mean (ngưỡng ghi rõ trong báo cáo)
  - `routing_entropy` chuẩn hoá về [0, 1]
  
  Tính hai loại: **MaxVio_batch** (trung bình qua các step huấn luyện) và **MaxVio_global** (trên toàn bộ tập val). Log mỗi `log_every` step, kèm bias của từng lớp.
- Output: `eval/metrics.py`; các trường trong `metrics.jsonl`.
- Hoàn thành khi: có test với input dựng sẵn cho ra giá trị tính tay.
- Dependency: M1-4, M3-5.

**M1-8. Phân tích Experiment A**
- Mục tiêu: trả lời “aux-loss-free có cân bằng tải tốt hơn hoặc bằng mà không làm hại (hoặc cải thiện) val loss hay không?”
- Công việc: so 01↔02 và 03↔04. Vẽ heatmap load (layer × expert) theo thời gian, đường MaxVio, quỹ đạo bias, val loss/ppl kèm mean ± std qua các seed. Chạy ablation tuỳ chọn EXP-02b (α_seq = 0) và sweep γ nếu còn quota.
- Output: `report/sections/03_loss_free_lb.md`, phần A của §7, các hình trong `results/figures/A_*`.
- Hoàn thành khi: mọi nhận định đều dựa trên số liệu có trong `results/summary.csv`; có nêu độ biến thiên giữa các seed.
- Dependency: C-3, M3-8.

### 4.3 Member 2: Multi-Token Prediction & Training

**M2-1. Ghi chú bài báo phần MTP**
- Mục tiêu: hiểu chính xác cách module MTP kết hợp h^{k−1} với Emb(t_{i+k}), cách dịch target, và cách lấy trung bình loss.
- Công việc: vẽ bảng shape/offset (như bảng ở mục 1.3) cho T=8, D=2 bằng tay. Ghi rõ phần nào dùng chung (Emb, OutHead), phần nào riêng (M_k, TRM_k).
- Input: §2.2 và Hình 3 của bài báo.
- Output: phần MTP trong `docs/paper_notes.md`.
- Hoàn thành khi: M1 đọc và tự giải thích được tại sao không có leakage.
- Dependency: không có.

**M2-2. NTP baseline: head, loss, accuracy**
- Mục tiêu: đường NTP chuẩn để so sánh.
- Công việc: `MiniDeepSeekV3.forward` trả về logits depth 0; có tuỳ chọn tied weights giữa embedding và head (chốt **cùng một lựa chọn** cho mọi thí nghiệm; đề xuất là untied cho giống V3). Viết `compute_losses()` cho depth 0, `token_accuracy()`.
- Input: M1-2, interface ở mục 9.
- Output: `model/transformer.py` (lớp tổng, M1 và M2 cùng sở hữu), `training/losses.py`.
- Hoàn thành khi: mô hình dense NTP overfit được 1 batch; perplexity tính bằng `exp(mean CE)` theo token (không theo batch).
- Dependency: M1-2.

**M2-3. Module MTP**
- Mục tiêu: cài D module MTP tuần tự.
- Công việc: lớp `MTPModule` (2 RMSNorm, `proj: Linear(2d → d)`, một `Block` dense). Lớp `MTPStack` nhận `h0`, `embed_fn`, `head_fn`, `tokens` và trả về `list[logits_k]`, cắt độ dài đúng như bảng ở mục 1.3. Emb và OutHead truyền vào bằng tham chiếu, không copy.
- Input: M2-1, M2-2.
- Output: `model/mtp.py`.
- Hoàn thành khi: qua T-M1..T-M4; số tham số chung không bị nhân đôi (kiểm tra `id()` của weight).
- Dependency: M2-2.

**M2-4. Loss nhiều độ sâu**
- Mục tiêu: L_MTP = (λ/D) Σ_k L^k, có log riêng từng L^k và accuracy riêng từng depth.
- Công việc: mở rộng `compute_losses()`; λ đọc từ config, hỗ trợ lịch giảm λ tuỳ chọn.
- Output: `training/losses.py`.
- Hoàn thành khi: test T-M3 đạt (target dịch đúng); với D=0 thì kết quả trùng khớp đường NTP.
- Dependency: M2-3.

**M2-5. Test causal masking cho MTP** (`tests/test_mtp_causal.py`)
- T-M1: đổi token ở vị trí j thì logits depth k ở mọi vị trí i < j − k **không đổi** (dùng fp32, tolerance 1e-5).
- T-M2: logits depth k tại vị trí i **có** thay đổi khi đổi t_{i+k} (chứng minh embedding tương lai thực sự được dùng).
- T-M3: target của depth k tại vị trí i đúng là t_{i+k+1} (kiểm tra bằng sequence `0,1,2,…`).
- T-M4: gradient từ L^2 chảy về backbone chính, M_1 và M_2.
- Hoàn thành khi: test xanh. Dependency: M2-4.

**M2-6. Training loop**
- Mục tiêu: một trainer duy nhất cho cả 4 thí nghiệm, chọn chế độ hoàn toàn qua config.
- Công việc: AdamW (β = (0.9, 0.95), weight decay 0.1, không decay cho norm/bias/embedding), warmup tuyến tính rồi cosine, grad clip 1.0, AMP fp16 + GradScaler, gradient accumulation. Gọi `balancer.accumulate()` sau mỗi micro-batch và `balancer.step()` **sau** `optimizer.step()`. Tôn trọng giới hạn thời gian: khi gần hết `max_wallclock`, lưu checkpoint rồi thoát sạch. Đo tok/s và `torch.cuda.max_memory_allocated`.
- Input: M1-5, M2-4, M3-4, M3-5.
- Output: `training/trainer.py`, `training/optim.py`, `scripts/train.py`.
- Hoàn thành khi: smoke run cả 4 config chạy được; log đủ các trường ở mục 7.
- Dependency: M1-5, M2-4, M3-4, M3-5.

**M2-7. Validation và checkpoint/resume**
- Mục tiêu: resume chính xác sau khi Kaggle ngắt phiên.
- Công việc: checkpoint gồm model (có bias buffer), optimizer, scaler, scheduler, step, RNG (python/numpy/torch/cuda), con trỏ data loader, config, git commit. Giữ `last.pt` và `best.pt` (theo val loss). Validation trên một tập val cố định (lấy N batch đầu, thứ tự cố định).
- Test T-C1 (`tests/test_checkpoint.py`): chạy 20 step liên tục so với chạy 10 step, lưu, nạp lại, chạy tiếp 10 step. Loss của hai cách khớp nhau (fp32, CPU, tolerance 1e-6) và bias khớp nhau.
- Output: `training/checkpoint.py`, `eval/evaluate.py`.
- Hoàn thành khi: T-C1 xanh; resume trên Kaggle (dùng output của phiên trước làm input) thành công.
- Dependency: M2-6.

**M2-8. Phân tích Experiment B**
- Mục tiêu: trả lời “MTP có cải thiện chất lượng head chính không, và tốn thêm bao nhiêu thời gian/bộ nhớ?”
- Công việc: so 01↔03 và 02↔04 về val loss/ppl (head chính), accuracy theo depth 0/1/2, tok/s, memory đỉnh, thời gian mỗi step. Thêm biểu đồ val loss theo **số token** và theo **thời gian thực**: MTP có thể tốt hơn tính theo token nhưng tệ hơn tính theo thời gian, cần trình bày cả hai.
- Output: `report/sections/04_mtp.md`, phần B của §7, hình `results/figures/B_*`.
- Hoàn thành khi: có bảng chi phí (overhead %) và bảng chất lượng (mean ± std).
- Dependency: C-3, M3-8.

### 4.4 Member 3: Dataset, Kaggle Infrastructure & Evaluation

**M3-1. Kiểm tra môi trường Kaggle (làm sớm nhất, ngay Tuần 1)**
- Mục tiêu: có số liệu **thực tế** thay cho giả định.
- Công việc: notebook `00_env_check.ipynb` ghi lại loại GPU (`nvidia-smi`), VRAM, CUDA/PyTorch version, RAM, CPU, dung lượng `/kaggle/working` và `/kaggle/temp`, có Internet hay không, hỗ trợ bf16 hay không. Đọc trang quota của **từng tài khoản** (GPU giờ/tuần, thời gian tối đa mỗi phiên). Thử “Save Version → Save & Run All” chạy nền rồi đọc lại output làm input. Lưu kết quả vào `env_report.json`.
- Output: `notebooks/00_env_check.ipynb`, `docs/env_report.md`.
- Hoàn thành khi: có bảng thực tế cho cả 3 tài khoản và mỗi loại GPU có thể chọn (P100, T4×2, …).
- Dependency: không có.

**M3-2. Khảo sát dataset, chọn subset và chia tập**
- Mục tiêu: tập dữ liệu cố định, không leakage, vừa sức Kaggle.
- Công việc: tải TinyStories (`datasets`), thống kê số truyện, dung lượng, phân phối độ dài (ký tự/từ). Chuẩn hoá (strip, gộp khoảng trắng), bỏ truyện rỗng/quá ngắn, khử trùng lặp exact-hash. Chia:
  - **test** = split `validation` chính thức (đã khử trùng với train);
  - **val** = 1% (hoặc khoảng 10k truyện) lấy ngẫu nhiên có seed từ split train;
  - **train subset** = lấy ngẫu nhiên có seed từ phần còn lại. Kích thước chốt sau M3-6. Đề xuất ban đầu khoảng 300k–600k truyện; tạo sẵn nhiều mức (S/M/L) để chọn.
  
  Ghi danh sách ID truyện của mỗi split vào file.
- Output: `data/prepare_tinystories.py`, `splits/*.ids`, `data_report.md`.
- Hoàn thành khi: số truyện trùng giữa các split = 0; script chạy lại cho ra **cùng hash**.
- Dependency: không có.

**M3-3. Tokenizer**
- Mục tiêu: BPE 8192 cố định cho cả 4 thí nghiệm.
- Công việc: `tokenizers` ByteLevel BPE, special token `<eos>`, `<pad>`, `<unk>`, chỉ huấn luyện trên train subset. Đo: số token trung bình mỗi truyện, tỉ lệ nén, phần vị 50/90/99 của độ dài. Từ đó đề xuất `seq_len` (128 hoặc 256) và giải thích lựa chọn.
- Output: `data/tokenizer.py`, `artifacts/tokenizer.json` (kèm SHA256), đoạn giải thích trong `data_report.md`.
- Hoàn thành khi: encode/decode lại đúng văn bản gốc trên 1000 mẫu; có SHA256 của tokenizer.
- Dependency: M3-2.

**M3-4. Tokenize, đóng gói và DataLoader**
- Mục tiêu: dữ liệu nhị phân nạp nhanh, giống hệt nhau cho mọi run.
- Công việc: tokenize, nối bằng `<eos>`, lưu `uint16` vào `train.bin` / `val.bin` / `test.bin`, kèm `meta.json` (số token, hash, vocab, tokenizer SHA). Upload thành **Kaggle Dataset** có phiên bản. `PackedDataset` đọc qua memmap, cắt chunk dài `seq_len+1+D_max`, xáo trộn bằng seed và hỗ trợ resume từ con trỏ. Thêm `PaddedStoryDataset` (padding/truncation + attention mask; loss bỏ qua `<pad>`) cho đánh giá theo truyện và để đáp ứng yêu cầu đề bài.
- Output: `data/dataset.py`, Kaggle Dataset `mini-dsv3-tinystories-v1`.
- Hoàn thành khi: `tests/test_dataset.py` đạt (không chunk nào vượt biên file; cùng seed cho ra cùng batch; resume tiếp đúng chỗ); tải 1 batch mất < 5 ms.
- Dependency: M3-3.

**M3-5. Theo dõi thí nghiệm (experiment tracking)**
- Mục tiêu: mỗi run tự đủ thông tin để tái lập (mục 7).
- Công việc: `utils/logging.py` tạo thư mục `runs/<exp_id>_s<seed>_<timestamp>/` gồm `config.resolved.yaml`, `env.json` (GPU, versions, git commit, data/tokenizer hash), `metrics.jsonl`, `summary.json`. Không phụ thuộc dịch vụ ngoài (W&B là tuỳ chọn). `utils/gpu.py` đo bộ nhớ và nhiệt độ/clock nếu có.
- Output: `utils/logging.py`, `utils/gpu.py`, `utils/seed.py`.
- Hoàn thành khi: run smoke sinh đủ các file; thiếu trường bắt buộc thì `summary.json` báo lỗi.
- Dependency: C-1.

**M3-6. Benchmark và chốt cấu hình** (cùng M1, M2)
- Mục tiêu: chọn cấu hình lớn nhất vẫn chạy xong trong ngân sách thời gian.
- Công việc: `scripts/benchmark_step.py` đo tok/s, memory đỉnh, ms/step cho lưới nhỏ: {4E top-2, 8E top-2} × {d 128, 256} × {seq 128, 256} × {NTP, MTP} × {B 32, 64}. Tính ngân sách token: `tokens = tok/s(chậm nhất trong 4 config) × thời gian cho phép mỗi run`. Chọn kích thước train subset sao cho số epoch nằm trong khoảng 1–3.
- Output: `docs/benchmark.md`, `configs/base.yaml` **đã khoá** (gắn tag git `config-v1`).
- Hoàn thành khi: cả nhóm duyệt; cấu hình chậm nhất (MTP) dự kiến hoàn thành trong ≤ 70% giới hạn phiên Kaggle.
- Dependency: C-2.

**M3-7. Điều phối chạy trên Kaggle**
- Mục tiêu: chạy 12 run (4 exp × 3 seed) đúng lịch, không trùng, không mất dữ liệu.
- Công việc: notebook `10_run_experiment.ipynb` chỉ nhận tham số `EXP_ID`, `SEED`, `RESUME_FROM`. Nó clone repo theo **tag/commit cố định**, gắn Kaggle Dataset dữ liệu, chạy `scripts/train.py`, và lưu `runs/` vào output. Tạo bảng phân run theo tài khoản (mục 10.4) và `results/run_registry.csv` (exp, seed, tài khoản, GPU, link version Kaggle, trạng thái).
- Output: notebook, `run_registry.csv`.
- Hoàn thành khi: mọi run trong registry có trạng thái `done` và link tới output.
- Dependency: M3-6.

**M3-8. Đánh giá, tổng hợp và vẽ biểu đồ**
- Mục tiêu: bảng và hình tự sinh từ log, không nhập số bằng tay.
- Công việc: `scripts/evaluate.py` chạy test set **một lần** trên `best.pt` của mỗi run. `scripts/aggregate_results.py` gom `summary.json` thành `results/summary.csv` (mean ± std qua seed). `scripts/plot_results.py` vẽ: đường loss train/val, ppl, MaxVio theo step, heatmap load, quỹ đạo bias, accuracy theo depth, biểu đồ cột chi phí (tok/s, memory), val loss theo thời gian thực.
- Output: `results/summary.csv`, `results/figures/*.png`, `notebooks/20_analysis.ipynb`.
- Hoàn thành khi: chạy lại script từ log thô sinh lại đúng hệt bảng và hình.
- Dependency: C-3.

**M3-9. Tích hợp báo cáo**
- Mục tiêu: báo cáo thống nhất, phân biệt rõ ba loại kết quả: tự đo, trích dẫn, và không so sánh trực tiếp được.
- Công việc: khung báo cáo, §1, §5, §6, phối hợp §8; kiểm tra mọi con số trong báo cáo đều truy được về `summary.csv` hoặc trang/bảng của bài báo.
- Output: `report/report.md` (xuất PDF).
- Dependency: M1-8, M2-8, M3-8.

---

## 5. Dependency giữa các task

```mermaid
flowchart LR
    C1["C-1 Thiết kế"] --> M12["M1-2 Backbone"]
    C1 --> M35["M3-5 Tracking"]
    M11["M1-1 Notes LB"] --> C1
    M21["M2-1 Notes MTP"] --> C1
    M31["M3-1 Env check"] --> M36
    M32["M3-2 Split"] --> M33["M3-3 Tokenizer"] --> M34["M3-4 Pack + Loader"]
    M12 --> M13["M1-3 Router"] --> M14["M1-4 MoE"] --> M15["M1-5 Balancing"] --> M16["M1-6 Tests LB"]
    M14 --> M17["M1-7 Metrics"]
    M35 --> M17
    M12 --> M22["M2-2 NTP"] --> M23["M2-3 MTP"] --> M24["M2-4 Multi-depth loss"] --> M25["M2-5 Causal tests"]
    M15 --> M26["M2-6 Trainer"]
    M24 --> M26
    M34 --> M26
    M35 --> M26
    M26 --> M27["M2-7 Val + Ckpt"]
    M16 --> C2["C-2 Integration + smoke"]
    M25 --> C2
    M27 --> C2
    M17 --> C2
    C2 --> M36["M3-6 Benchmark + khoá config"] --> M37["M3-7 Orchestration"] --> C3["C-3 Chạy EXP-01..04"]
    C3 --> M38["M3-8 Aggregate + plots"]
    M38 --> M18["M1-8 Phân tích A"]
    M38 --> M28["M2-8 Phân tích B"]
    M18 --> C4["C-4 / M3-9 Báo cáo"]
    M28 --> C4
```

**Đường găng (critical path):** C-1 → M1-2 → M1-3 → M1-4 → M1-5 → M2-6 → M2-7 → C-2 → M3-6 → C-3 → M3-8 → Báo cáo.
Router/MoE của M1 nằm trên đường găng, nên M2 có thể viết trainer trước với **FFN dense giả lập MoE** (trả về `aux_loss=0` và `load_counts` giả) để không bị chặn.

---

## 6. Timeline

### 6.1 Kế hoạch 6 tuần (đề xuất)

| Tuần | Phase | Member 1 | Member 2 | Member 3 | Mốc kiểm tra cuối tuần |
|---|---|---|---|---|---|
| 1 | P1: Paper & Design | M1-1, điều phối C-1 | M2-1 | **M3-1** (env check), bắt đầu M3-2 | `design.md` được duyệt; `env_report.md` có số thực tế |
| 2 | P2: Data & Env, bắt đầu P3 | M1-2, M1-3 | M2-2, khung trainer với MoE giả | M3-2, M3-3, M3-4, M3-5 | Kaggle Dataset v1 đã upload; mô hình dense overfit được 1 batch |
| 3 | P3: Core | M1-4, M1-5, M1-6 | M2-3, M2-4, M2-5, M2-6 | M1-7 (cùng M1), test dataset, notebook chạy | `pytest` xanh; trainer chạy được với MoE thật |
| 4 | P4: Integration | C-2, sửa lỗi routing | M2-7, C-2 | C-2, **M3-6** benchmark, pilot γ / α_baseline | Smoke 4 config đạt; `config-v1` đã khoá; resume trên Kaggle đã chạy thử thành công |
| 5 | P5: Experiments | Chạy 4 run (tài khoản 1) | Chạy 4 run (tài khoản 2) | Chạy 4 run (tài khoản 3), M3-7, theo dõi registry | Seed 42 xong cả 4 exp (giữa tuần); seed 43/44 xong (cuối tuần) |
| 6 | P6: Analysis & Report | M1-8, viết §3 | M2-8, viết §4 | M3-8, M3-9, §1/§5/§6 | Báo cáo hoàn chỉnh; checklist mục 14 đạt hết |

Dự phòng: các task phụ (ablation EXP-02b, sweep γ, sweep α) chỉ làm khi đường găng đã xong. Tuần 6 có 2 ngày đệm.

### 6.2 Chi tiết theo ngày: Tuần 1 (tuần có nhiều phối hợp nhất)
| Ngày | Việc |
|---|---|
| T2 | Kick-off; mỗi người đọc phần mình phụ trách; M3 tạo repo GitHub, notebook env check |
| T3 | M1/M2 viết notes kèm ví dụ số tay; M3 chạy env check trên cả 3 tài khoản |
| T4 | Buổi “dạy chéo”: mỗi người trình bày phần của mình 15 phút |
| T5 | Viết nháp `design.md` (interface ở mục 9, cấu hình ban đầu) |
| T6 | Review `design.md`, chốt; tạo issue trên GitHub cho mọi task ở mục 4 |

### 6.3 Phương án nén 4 tuần
- Tuần 1: P1 + P2 (gộp; giảm phần notes).
- Tuần 2: P3.
- Tuần 3: P4 trong 2 ngày đầu, sau đó chạy seed 42.
- Tuần 4: seed 43 (nếu kịp), phân tích, báo cáo.

Bỏ: ablation, sweep, `PaddedStoryDataset`.

---

## 7. Cấu trúc thư mục project

```
HTTM_DEEPSEEK_V3/
├── README.md                    # cách cài, chạy smoke, chạy experiment
├── pyproject.toml               # hoặc requirements.txt (pin version)
├── configs/
│   ├── base.yaml                # cấu hình chung (khoá ở tag config-v1)
│   ├── smoke.yaml               # mô hình tí hon để test nhanh
│   ├── exp01_aux_ntp.yaml       # chỉ override: balancing=aux, mtp_depth=0
│   ├── exp02_free_ntp.yaml
│   ├── exp03_aux_mtp.yaml
│   └── exp04_free_mtp.yaml
├── src/minidsv3/
│   ├── config.py                # dataclass Config + load/merge YAML
│   ├── data/
│   │   ├── prepare_tinystories.py
│   │   ├── tokenizer.py
│   │   └── dataset.py
│   ├── model/
│   │   ├── norm.py  attention.py  ffn.py  block.py
│   │   ├── router.py  moe.py  balancing.py
│   │   ├── mtp.py
│   │   └── transformer.py       # MiniDeepSeekV3
│   ├── training/
│   │   ├── losses.py  optim.py  trainer.py  checkpoint.py
│   ├── eval/
│   │   ├── metrics.py  evaluate.py
│   └── utils/
│       ├── seed.py  logging.py  gpu.py  env_report.py
├── scripts/
│   ├── prepare_data.py  train.py  evaluate.py
│   ├── benchmark_step.py  aggregate_results.py  plot_results.py
├── tests/
│   ├── test_router.py  test_balancing.py  test_moe.py
│   ├── test_mtp_causal.py  test_losses.py
│   ├── test_checkpoint.py  test_dataset.py  test_metrics.py
├── notebooks/
│   ├── 00_env_check.ipynb  01_data_prep.ipynb  02_benchmark.ipynb
│   ├── 10_run_experiment.ipynb  20_analysis.ipynb
├── docs/
│   ├── PLAN.md (tài liệu này)  paper_notes.md  design.md
│   ├── env_report.md  data_report.md  benchmark.md
├── results/
│   ├── run_registry.csv  summary.csv  figures/
│   └── runs/                    # chỉ commit summary.json + metrics.jsonl; không commit checkpoint
└── report/
    ├── report.md  sections/  figures/
```

---

## 8. Danh sách file/module cần triển khai

| File | Chủ | Nội dung chính | Test |
|---|---|---|---|
| `config.py` | M3 | `ModelConfig`, `MoEConfig`, `MTPConfig`, `TrainConfig`, `DataConfig`, `ExpConfig`; merge base + override; in config đã resolve | `test_config` (nhỏ) |
| `data/prepare_tinystories.py` | M3 | tải, làm sạch, dedup, split, ghi ID | hash ổn định |
| `data/tokenizer.py` | M3 | train/load BPE, SHA256 | roundtrip |
| `data/dataset.py` | M3 | `PackedDataset`, `PaddedStoryDataset`, `make_loader` | `test_dataset` |
| `model/norm.py, attention.py, ffn.py, block.py` | M1 | RMSNorm, MHA+RoPE causal, SwiGLU, Block | `test_moe`, causal attention |
| `model/router.py` | M1 | sigmoid gating, Top-K theo s+b, trọng số từ s | `test_router` |
| `model/moe.py` | M1 | shared + routed experts, dispatch, stats | `test_moe` |
| `model/balancing.py` | M1 | `sequence_wise_aux_loss`, `BiasBalancer` | `test_balancing` |
| `model/mtp.py` | M2 | `MTPModule`, `MTPStack` | `test_mtp_causal` |
| `model/transformer.py` | M1+M2 | `MiniDeepSeekV3` | overfit 1 batch |
| `training/losses.py` | M2 | CE nhiều depth, accuracy, gom aux | `test_losses` |
| `training/optim.py` | M2 | AdamW param groups, scheduler | — |
| `training/trainer.py` | M2 | vòng lặp, AMP, accum, hook balancer, eval, ckpt, wallclock guard | smoke |
| `training/checkpoint.py` | M2 | save/load đầy đủ state | `test_checkpoint` |
| `eval/metrics.py` | M1+M3 | MaxVio, CV, utilization, entropy, ppl, acc | `test_metrics` |
| `eval/evaluate.py` | M2+M3 | đánh giá val/test trên checkpoint | — |
| `utils/*` | M3 | seed, logging, gpu, env | — |
| `scripts/*` | M3 (`train.py`: M2) | CLI entrypoints | — |

---

## 9. Thiết kế API / interface giữa các module

Chốt ở C-1. Dưới đây là **chữ ký và hợp đồng dữ liệu** (không phải code cài đặt).

### 9.1 Config
```text
ModelConfig: vocab_size, d_model, n_layers, n_heads, max_seq_len, rope_theta, tie_embeddings
MoEConfig:   n_routed, n_shared, top_k, expert_hidden, dense_layers: list[int]
             balancing: "aux" | "loss_free"
             aux_alpha: float          # baseline (vd 0.01) hoặc complementary seq-wise (vd 1e-4)
             bias_gamma: float         # chỉ dùng khi loss_free
MTPConfig:   depth: int (0 = NTP), lambda_: float, lambda_schedule: optional
TrainConfig: seed, batch_size, grad_accum, lr, warmup_steps, max_steps, weight_decay,
             betas, grad_clip, amp_dtype, eval_every, log_every, ckpt_every, max_wallclock_min
DataConfig:  dataset_dir, seq_len, tokenizer_path, train_tokens_hash
```
**Quy tắc:** các file `exp0X.yaml` chỉ được override `moe.balancing`, `moe.aux_alpha`, `moe.bias_gamma`, `mtp.depth`, `mtp.lambda_`. Script kiểm tra tự động và báo lỗi nếu file exp đổi trường khác.

### 9.2 Model
```text
Router.forward(x: [N, d]) -> RouterOutput
    topk_idx:     LongTensor [N, K]
    topk_weight:  FloatTensor [N, K]      # từ s, KHÔNG có bias, tổng = 1
    scores:       FloatTensor [N, E]      # sigmoid, fp32, dùng cho aux loss
    load_counts:  LongTensor  [E]         # đã detach

MoELayer.forward(x: [B, T, d]) -> (y: [B, T, d], MoEStats)
    MoEStats: aux_loss (scalar, đã nhân alpha), load_counts [E], scores_mean [E]

BiasBalancer
    accumulate(layer_id, load_counts)     # sau mỗi micro-batch, chỉ khi training
    step()                                # sau optimizer.step(); cập nhật bias, reset bộ đếm
    state_dict() / load_state_dict()

MTPStack.forward(h0: [B,T,d], tokens: [B,T+D], embed, head) -> list[logits_k: [B, T-k, V]]

MiniDeepSeekV3.forward(tokens: [B, T+1+D]) -> ModelOutput
    logits:      [B, T, V]                # depth 0
    mtp_logits:  list[[B, T-k, V]]        # rỗng nếu depth = 0
    aux_loss:    scalar                   # tổng qua các lớp MoE
    moe_stats:   list[MoEStats]           # mỗi lớp MoE một phần tử
```

### 9.3 Training / Eval
```text
compute_losses(out: ModelOutput, tokens, cfg) -> dict
    total, main_ce, mtp_ce_k (list), mtp_total, aux, acc_k (list)

Trainer(cfg, model, balancer, loaders, logger).fit(resume_from=None) -> RunSummary
evaluate(model, loader, cfg) -> dict(val_loss, ppl, acc_k, maxvio_global, load_fraction)
Logger.log(step, dict) ; Logger.finalize(summary: dict)  # kiểm tra đủ trường bắt buộc
```

### 9.4 Hợp đồng dữ liệu log (`metrics.jsonl`, mỗi dòng là một bản ghi)
`step, tokens_seen, wallclock_s, lr, loss_total, loss_main, loss_mtp_1, loss_mtp_2, loss_aux, grad_norm, tok_per_s, mem_alloc_mb, maxvio_batch[layer], cv[layer], load_fraction[layer][expert], bias[layer][expert]` (bias chỉ có ở nhánh loss_free); ở các step eval có thêm `val_loss, val_ppl, val_acc_0..D, val_maxvio_global[layer]`.

---

## 10. Thiết kế bốn experiment

### 10.1 Cố định chung (không được đổi giữa các exp)
Dataset version (hash), tokenizer (SHA256), seq_len, kiến trúc mô hình chính, số step, batch size hiệu dụng, LR schedule, optimizer, precision, eval set, loại GPU (cho các so sánh thời gian).

### 10.2 Các yếu tố thay đổi
| Exp | `balancing` | `aux_alpha` | `bias_gamma` | `mtp.depth` | `lambda` | Câu hỏi |
|---|---|---|---|---|---|---|
| EXP-01 | aux | 0.01* | — | 0 | — | Baseline |
| EXP-02 | loss_free | 1e-4* | 1e-3* | 0 | — | A: bias có cân bằng tốt hơn mà không hại chất lượng? |
| EXP-03 | aux | 0.01* | — | 2 | 0.3 | B: MTP giúp head chính? |
| EXP-04 | loss_free | 1e-4* | 1e-3* | 2 | 0.3 | Kết hợp A+B; có tương tác không? |
| EXP-02b (tuỳ chọn) | loss_free | 0 | 1e-3* | 0 | — | Vai trò của số hạng seq-wise |

\* Giá trị chốt sau pilot ở Tuần 4. Pilot dùng **val**, không dùng test; sweep cùng số lượng thử cho cả hai nhánh để công bằng (ví dụ 3 giá trị α cho baseline và 3 giá trị γ cho loss_free, mỗi giá trị chạy ~20% ngân sách).

### 10.3 Chỉ số và cách báo cáo
- **Chất lượng:** val loss và ppl (head chính) tại step cuối và tại `best`; test loss/ppl đo **một lần**; accuracy top-1 theo depth.
- **Cân bằng tải:** MaxVio_batch (trung bình toàn quá trình và trung bình 10% cuối), MaxVio_global trên val, CV, utilization, entropy, heatmap.
- **Chi phí:** tok/s, ms/step, tổng thời gian, memory đỉnh, số tham số (tổng / kích hoạt / chỉ dùng khi train).
- **Thống kê:** mean ± std qua 3 seed. Với n=3, **không** khẳng định “có ý nghĩa thống kê”; chỉ nói “nhất quán ở cả 3 seed” hoặc “nằm trong độ biến thiên giữa các seed”.

### 10.4 Lịch chạy (ví dụ, điều chỉnh theo quota thực tế)
| Tài khoản | Đợt 1 (seed 42) | Đợt 2 | Đợt 3 |
|---|---|---|---|
| M1 | EXP-01 | EXP-01 s43 | EXP-01 s44 |
| M2 | EXP-03 | EXP-03 s43 | EXP-03 s44 |
| M3 | EXP-02, EXP-04 | EXP-02/04 s43 | EXP-02/04 s44 |

Ưu tiên: **4 exp × seed 42 trước tiên**. Nếu dùng chế độ 2×T4, có thể chạy 2 run song song trong một notebook (mỗi run một GPU), nhưng khi đó số đo thời gian bị nhiễu nhẹ; ghi chú điều này, hoặc dùng các run chạy riêng cho bảng chi phí.

### 10.5 Quy tắc tái lập
`torch.manual_seed` / `numpy` / `random` / `cuda` theo `seed`; DataLoader có `generator` seed riêng; ghi lại `torch.backends.cudnn` flags. Vì có các phép cộng atomic trên GPU nên kết quả có thể không trùng **bit-for-bit**; mục tiêu là tái lập trong phạm vi độ biến thiên giữa các seed.

---

## 11. Cấu hình Kaggle GPU dự kiến (phải xác nhận bằng M3-1)

### 11.1 Môi trường (giả định cần kiểm chứng)
| Hạng mục | Giả định ban đầu | Cách xác nhận |
|---|---|---|
| GPU | Tesla P100 16GB hoặc 2× T4 16GB | `nvidia-smi` |
| bf16 | Không (P100/T4) → dùng fp16 AMP | `torch.cuda.is_bf16_supported()` |
| Quota GPU | Khoảng vài chục giờ/tuần/tài khoản | trang Settings/Quota của từng tài khoản |
| Thời gian tối đa/phiên | Khoảng 9–12 giờ | tài liệu Kaggle + thử thực tế |
| RAM | ~29–30 GB | `free -h` |
| Disk `/kaggle/working` | ~20 GB, được lưu thành output | `df -h` |
| Internet | Bật được (cần xác minh số điện thoại) | thử `pip`/`git clone` |

### 11.2 Cấu hình mô hình và huấn luyện đề xuất (khởi điểm cho benchmark)
| Tham số | Giá trị đề xuất | Dự phòng nếu chậm | Ghi chú |
|---|---|---|---|
| vocab | 8192 | 4096 | BPE tự huấn luyện |
| seq_len | 256 | 128 | chốt theo phân phối độ dài ở M3-3 |
| d_model / heads | 256 / 4 | 128 / 4 | |
| n_layers | 4 | 2 | |
| routed / shared / top-k | 8 / 1 / 2 | 4 / 1 / 2 | đề bài gợi ý 4/–/2 |
| expert_hidden | 512 | 256 | SwiGLU |
| MTP depth | 2 | 1 (như V3) | |
| batch × accum | 64 × 1 (≈16k token/step) | 32 × 2 | batch hiệu dụng giống nhau cho cả 4 exp |
| LR / warmup / schedule | 1e-3 / 2% step / cosine về 10% | 6e-4 | chốt bằng pilot NTP-aux, sau đó giữ cố định |
| AdamW | β = (0.9, 0.95), wd 0.1, clip 1.0 | | |
| Ngân sách token | tok/s × thời gian cho phép (ví dụ ~2–3 giờ/run) | | quyết định ở M3-6 |
| eval / ckpt | mỗi ~5% tổng step / mỗi ~30 phút | | |

**Ước lượng tham số** (cấu hình đề xuất, tính nhẩm, cần kiểm tra bằng code): mỗi expert ≈ 3·256·512 ≈ 0.39M; 9 expert × 4 lớp ≈ 14M; attention ≈ 1M; embedding + head ≈ 4.2M (untied). Tổng ≈ 19M, kích hoạt ≈ 7–8M/token. MTP thêm khoảng 2× (proj + block dense) ≈ 2M chỉ dùng khi huấn luyện. Mô hình cỡ này nằm thoải mái trong 16GB VRAM; thứ giới hạn là **thời gian**, không phải bộ nhớ.

### 11.3 Checkpoint và resume trên Kaggle
- Lưu vào `/kaggle/working/runs/...`. Khi chạy “Save & Run All”, output được giữ lại sau khi phiên kết thúc.
- Resume: tạo notebook version mới, “Add Input” là output của version trước, đặt `RESUME_FROM` trỏ tới `last.pt`.
- Bảo vệ thời gian: trainer tự dừng khi chạm `max_wallclock_min` (ví dụ giới hạn phiên trừ 30 phút) và lưu checkpoint trước khi thoát.
- Chỉ giữ `last.pt` + `best.pt` để tiết kiệm disk (mỗi file chỉ cỡ vài chục đến ~250MB kể cả optimizer state).

---

## 12. Rủi ro và phương án dự phòng

| # | Rủi ro | Khả năng | Ảnh hưởng | Phòng ngừa | Dự phòng |
|---|---|---|---|---|---|
| R1 | Hết quota GPU / phiên bị ngắt | Cao | Cao | Chia run theo 3 tài khoản; ước lượng thời gian từ benchmark | Resume từ checkpoint; giảm còn 1 seed; giảm ngân sách token **đồng đều** cho cả 4 exp |
| R2 | GPU khác nhau giữa các tài khoản/phiên | TB | TB (so sánh thời gian bị lệch) | Ghi loại GPU vào `env.json` | Chỉ so sánh thời gian giữa các run cùng GPU; chạy lại benchmark chi phí trên cùng 1 GPU |
| R3 | Routing collapse (vài expert nhận hết token) | TB | Cao | Theo dõi MaxVio từ step đầu; khởi tạo router nhỏ | Tăng γ (aux-free) hoặc α (baseline) trong pilot; ghi lại hiện tượng như một kết quả |
| R4 | Khác biệt giữa các exp nhỏ hơn nhiễu giữa các seed | Cao | TB | Chạy 3 seed; báo cáo std | Trình bày trung thực là “không có khác biệt rõ ở quy mô này”; phân tích lý do (quy mô, dữ liệu đơn giản) |
| R5 | NaN/overflow fp16 | TB | Cao | Router và loss tính fp32; GradScaler; clip grad | Hạ LR; chuyển sang fp32 cho **mọi** exp nếu cần |
| R6 | Leakage giữa các split / tokenizer | Thấp | Cao | Dedup, chia theo truyện, tokenizer chỉ học từ train | Test tự động đếm số truyện trùng |
| R7 | Bug MTP lệch target (off-by-one) | TB | Cao | Test T-M1..T-M3 với sequence `0,1,2,…` | Review chéo bắt buộc cho `mtp.py` và `losses.py` |
| R8 | MoE dispatch chậm | TB | TB | Benchmark sớm (Tuần 4) | Giảm số expert xuống 4 hoặc d_model xuống 128, áp dụng cho cả 4 exp |
| R9 | Baseline yếu không công bằng (α kém) | TB | Cao (kết luận sai) | Sweep α với cùng số lần thử như γ | Báo cáo cả kết quả sweep |
| R10 | Thành viên trễ hạn / mất cân bằng khối lượng | TB | TB | Mock MoE cho M2; review chéo; sync 2 lần/tuần | Phân lại task phụ; cắt ablation |
| R11 | Kaggle đổi giao diện/chính sách | Thấp | TB | Code không phụ thuộc Kaggle (chạy được cả local/Colab) | Chuyển sang Colab với cùng config |

---

## 13. Definition of Done theo phase

**Phase 1: Paper & Design**
- [ ] `paper_notes.md` có đủ công thức gating, bias update, seq-wise aux loss, MTP (kèm số section/trang).
- [ ] Ví dụ số tay cho router và cho bảng offset MTP.
- [ ] `design.md` (interface mục 9) được cả 3 người duyệt.
- [ ] Danh sách giản lược (mục 1.4) được chốt.

**Phase 2: Dataset & Environment**
- [ ] `env_report.md` có số thực tế của cả 3 tài khoản.
- [ ] Split có ID cố định; số truyện trùng giữa các split = 0.
- [ ] Tokenizer kèm SHA256; `seq_len` được chọn kèm lý do.
- [ ] Kaggle Dataset v1 đã upload; `meta.json` có hash.
- [ ] Đã chạy thử benchmark 1 step trên Kaggle (với mô hình dense).

**Phase 3: Core Implementation**
- [ ] Router, MoE, balancing, MTP, losses, trainer, checkpoint đã merge vào `main` qua PR có review.
- [ ] `pytest` xanh: T-R1..4, T-B1..5, T-M1..4, T-C1, test dataset, test metrics.
- [ ] Mô hình (cả NTP và MTP) overfit được 1 batch.

**Phase 4: Integration**
- [ ] Smoke 4 config trên Kaggle: loss giảm, không NaN.
- [ ] Mọi tham số cần học đều có gradient khác 0 sau 1 step (trừ các expert không được chọn trong step đó; ghi nhận).
- [ ] Bias đổi đúng chiều trong smoke EXP-02.
- [ ] Resume trên Kaggle (qua output → input) cho đường loss liền mạch.
- [ ] `benchmark.md` có số liệu; `config-v1` được gắn tag; pilot α/γ xong và đã chốt.

**Phase 5: Experiments**
- [ ] EXP-01..04 × seed 42 xong; mỗi run có đủ trường ở mục 7.
- [ ] (Nếu đủ quota) seed 43, 44 xong.
- [ ] `run_registry.csv` cập nhật đủ, có link tới các version Kaggle.
- [ ] Test set được đánh giá đúng một lần cho mỗi run.

**Phase 6: Analysis & Report**
- [ ] `summary.csv` và mọi hình sinh tự động từ log.
- [ ] Báo cáo đủ 10 mục; ba loại kết quả (tự đo / trích dẫn / không so sánh trực tiếp được) được đánh dấu rõ.
- [ ] Mỗi con số trích từ bài báo có số bảng/trang; không có số nào không có nguồn.
- [ ] Phần “Discussion & Limitations” nêu rõ ảnh hưởng của quy mô.

---

## 14. Checklist nghiệm thu cuối cùng

**Tính đúng đắn của cơ chế**
- [ ] Bias **chỉ** ảnh hưởng việc chọn expert; trọng số kết hợp tính từ s (có test T-R2).
- [ ] Bias cập nhật theo `sign(mean − load)` với bước γ, sau optimizer step, dùng load cấp batch.
- [ ] Nhánh aux-free vẫn có complementary sequence-wise aux loss (α nhỏ); báo cáo giải thích batch-wise khác sequence-wise thế nào.
- [ ] MTP tuần tự: h'^k = M_k[RMSNorm(h^{k−1}); RMSNorm(Emb(t_{i+k}))], dùng chung Emb và OutHead, target của depth k là t_{i+k+1}, loss = λ/D·Σ L^k.
- [ ] Test causal cho cả backbone và MTP đều xanh.
- [ ] Cả 4 exp dùng cùng hàm gating sigmoid và cùng kiến trúc mô hình chính.

**Tính công bằng của so sánh**
- [ ] Cùng dataset hash, tokenizer SHA, seq_len, số step, batch hiệu dụng, LR schedule, precision.
- [ ] Hyperparameter của baseline và của bản đề xuất được tune với cùng mức nỗ lực.
- [ ] Mọi thay đổi so với kế hoạch được ghi vào `docs/changelog.md` và áp dụng cho cả 4 exp.

**Tracking và tái lập**
- [ ] Mỗi run có: exp ID, git commit, seed, dataset subset/hash, tokenizer, model config, hyperparameters, train loss, val loss, ppl, expert load, load imbalance, training time, GPU memory, checkpoint path.
- [ ] Clone repo ở tag cuối và chạy `scripts/aggregate_results.py` thì sinh lại đúng bảng/hình.
- [ ] README hướng dẫn chạy lại 1 experiment trên Kaggle từ đầu.

**Báo cáo**
- [ ] Đủ 10 mục theo cấu trúc đề bài.
- [ ] Không có số liệu tự tạo; số của bài báo có trích dẫn chính xác.
- [ ] Có bảng “Những gì có thể / không thể so sánh với bài báo” (quy mô 671B so với ~20M, 14.8T token so với ~10⁸ token, benchmark downstream so với chỉ val loss/ppl).
- [ ] Phần Limitations: quy mô nhỏ, dữ liệu đơn giản, ít seed, 1 GPU, các giản lược ở mục 1.4.

**Phân công**
- [ ] Mỗi thành viên có commit code thật trong `src/` và có ít nhất 4 run trên tài khoản của mình.
- [ ] Mỗi PR có reviewer là một thành viên khác.

---

## Phụ lục A: Cấu trúc báo cáo và người viết chính
| Mục | Người viết chính | Ghi chú |
|---|---|---|
| 1. Introduction | M3 | |
| 2. DeepSeek-V3 Architecture Overview | M1 (MoE) + M2 (MTP) | chỉ mô tả, không cần số liệu |
| 3. Auxiliary-Loss-Free Load Balancing | M1 | công thức, batch-wise vs seq-wise |
| 4. Multi-Token Prediction | M2 | công thức, bảng offset, causal |
| 5. Experimental Setup | M3 | dataset, tokenizer, env, config |
| 6. Implementation Details | cả nhóm | giản lược, interface, test |
| 7. Experimental Results | M1 (A), M2 (B), M3 (bảng tổng, tương tác) | chỉ số tự đo |
| 8. Comparison with Original Paper | cả nhóm | phân loại: trích dẫn / tự đo / không so sánh được |
| 9. Discussion & Limitations | cả nhóm | |
| 10. Conclusion | M3 | |

## Phụ lục B: Những gì có thể so sánh với bài báo
- **So sánh được về xu hướng (định tính):** aux-free có giảm mất cân bằng mà không làm tăng val loss không; MTP có cải thiện loss của head chính không; chi phí huấn luyện của MTP.
- **Không so sánh trực tiếp được:** giá trị tuyệt đối của loss/ppl (khác dữ liệu, tokenizer, quy mô), điểm benchmark downstream, tỉ lệ chấp nhận khi dùng MTP cho speculative decoding.
- Bài báo có các ablation riêng cho MTP, cho aux-loss-free và cho batch-wise vs sequence-wise (xem §4.5). Khi trích dẫn, ghi **đúng số bảng** và chép số nguyên văn kèm quy mô mô hình mà bài báo dùng.
