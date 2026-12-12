# Mini DeepSeek-V3

Tái hiện hai kỹ thuật cốt lõi của **DeepSeek-V3** (arXiv:2412.19437) trên mô hình Transformer MoE quy mô nhỏ (~19M tham số tổng) huấn luyện trên TinyStories:

1. **Auxiliary-Loss-Free Load Balancing** (§2.1.2 & Wang et al., arXiv:2408.15664): gating sigmoid, chọn Top-K theo `s + b`, trọng số kết hợp tính từ `s` (không cộng `b`), cập nhật buffer bias cấp batch sau mỗi optimizer step, kèm complementary sequence-wise aux loss với `alpha` rất nhỏ.
2. **Multi-Token Prediction (MTP, D=2)** (§2.2): chuỗi module dự đoán tuần tự dùng chung `Embedding` và `Output Head`, chỉ bật khi huấn luyện và bỏ khi suy luận.

## Cài đặt

```bash
pip install -e ".[dev]"
```

## Chạy kiểm thử

```bash
pytest
```

## Quy trình thí nghiệm

> **Trên Kaggle:** dùng một notebook chung [`notebooks/kaggle_all_in_one.ipynb`](notebooks/kaggle_all_in_one.ipynb). Chỉ cần sửa ô "1. Cấu hình" để bật giai đoạn cần chạy: env check, chuẩn bị dữ liệu, smoke, benchmark, thí nghiệm (tự resume từ output version trước), hoặc tổng hợp. Các bước dưới đây là lệnh tương đương khi chạy tay.

1. **Kiểm tra môi trường Kaggle:** chạy [`notebooks/00_env_check.ipynb`](notebooks/00_env_check.ipynb).
2. **Chuẩn bị dữ liệu & tokenizer:**
   ```bash
   python scripts/prepare_data.py --output-dir data_cache/tinystories --max-train-stories 300000
   ```
   (hoặc chạy [`notebooks/01_data_prep.ipynb`](notebooks/01_data_prep.ipynb) và upload thành Kaggle Dataset).
3. **Smoke test 4 cấu hình:**
   ```bash
   python scripts/train.py --base configs/smoke.yaml --exp configs/exp01_aux_ntp.yaml --seed 42
   python scripts/train.py --base configs/smoke.yaml --exp configs/exp02_free_ntp.yaml --seed 42
   python scripts/train.py --base configs/smoke.yaml --exp configs/exp03_aux_mtp.yaml --seed 42
   python scripts/train.py --base configs/smoke.yaml --exp configs/exp04_free_mtp.yaml --seed 42
   ```
4. **Benchmark & chốt cấu hình:**
   ```bash
   python scripts/benchmark_step.py --config configs/base.yaml
   ```
5. **Chạy 4 thí nghiệm chính (EXP-01..04):**
   ```bash
   python scripts/train.py --base configs/base.yaml --exp configs/exp01_aux_ntp.yaml --seed 42
   ```
   Trên Kaggle, dùng [`notebooks/10_run_experiment.ipynb`](notebooks/10_run_experiment.ipynb) với các tham số `EXP_ID`, `SEED`, `RESUME_FROM`.
6. **Đánh giá trên test set (chạy 1 lần duy nhất cho mỗi run):**
   ```bash
   python scripts/evaluate.py --checkpoint runs/<run_dir>/best.pt --split test
   ```
7. **Tổng hợp kết quả và vẽ biểu đồ:**
   ```bash
   python scripts/aggregate_results.py --runs-dir results/runs --out results/summary.csv
   python scripts/plot_results.py --runs-dir results/runs --out-dir results/figures
   ```

## Ma trận thí nghiệm 2×2

| Exp | Balancing | `aux_alpha` | `bias_gamma` | `mtp.depth` | `mtp.lambda_` |
|---|---|---|---|---|---|
| `exp01_aux_ntp` | `aux` | `0.01` | `0.0` | `0` | `0.0` |
| `exp02_free_ntp` | `loss_free` | `1e-4` | `1e-3` | `0` | `0.0` |
| `exp03_aux_mtp` | `aux` | `0.01` | `0.0` | `2` | `0.3` |
| `exp04_free_mtp` | `loss_free` | `1e-4` | `1e-3` | `2` | `0.3` |

## Dashboard kết quả tương tác

Cài package project trước nếu chưa cài (`pip install -e .`), sau đó khởi động server local từ thư mục gốc repository:

```bash
python scripts/serve_dashboard.py --port 8000
```

Sau đó truy cập <http://127.0.0.1:8000/dashboard/>. Server chỉ bind vào loopback máy local và phục vụ dashboard cùng API inference; không kết nối dịch vụ bên ngoài.

- Chọn/bỏ chọn experiment, lọc theo phương pháp cân bằng tải hoặc NTP/MTP để cập nhật KPI, biểu đồ và bảng.
- Đổi metric giữa test loss, perplexity và next-token accuracy.
- Kéo ngân sách token để xem validation loss tại các mốc đã ghi log; đổi trục để so theo thời gian hoặc số token.
- Chọn run focus để xem cấu hình và heatmap expert tương ứng.
- Chọn một checkpoint trong `model/` để chạy riêng, hoặc nhập cùng prompt rồi bấm **So sánh cả 4**. Batch chạy tuần tự trên cùng prompt, seed và decoding settings để giảm áp lực bộ nhớ và giúp đối chiếu nhất quán.
- So sánh live hiển thị văn bản sinh, số token, thời gian inference, tốc độ token/giây, thời gian nạp checkpoint, CPU time/core ước tính và peak VRAM nếu dùng GPU. Thời gian nạp được tách khỏi thời gian inference; model MTP cũng dùng NTP head khi suy luận.
- `Test PPL` là kết quả đánh giá offline đã lưu cùng checkpoint, không phải điểm chất lượng của văn bản vừa sinh. Đây là mô hình nhỏ huấn luyện trên TinyStories, không phải chatbot instruction-tuned.

Các tương tác biểu đồ chỉ lọc dữ liệu đã có, không thay đổi cấu hình hoặc tự chạy lại training. Muốn tạo kết quả huấn luyện mới, hãy chạy pipeline bằng `scripts/train.py`, đánh giá checkpoint bằng `scripts/evaluate.py`, rồi cập nhật kết quả đã tổng hợp. Các checkpoint `*.pt` lớn được giữ local và không cần commit vào Git.
