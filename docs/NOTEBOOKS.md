# Hướng dẫn chi tiết các notebook

Tài liệu này mô tả năm notebook trong `notebooks/`, các script/cấu hình mà chúng gọi, đầu ra dự kiến và trình tự sử dụng. Notebook chủ yếu làm nhiệm vụ điều phối lệnh; logic xử lý dữ liệu, benchmark, huấn luyện và phân tích nằm trong `scripts/` và `src/minidsv3/`.

> **Tình trạng hiện tại:** các notebook được kiểm tra đều chưa có kết quả chạy được lưu (`execution_count` là `null`, `outputs` rỗng). Các file đầu ra nêu dưới đây là dự kiến theo mã nguồn, không phải kết quả đã được tạo.

## Luồng sử dụng tổng quát

| Thứ tự | Notebook | Vai trò | Đầu ra chính |
|---|---|---|---|
| 1 | [00_env_check.ipynb](../notebooks/00_env_check.ipynb) | Ghi nhận môi trường Kaggle/GPU | `env_report.json` |
| 2 | [01_data_prep.ipynb](../notebooks/01_data_prep.ipynb) | Làm sạch, chia tập dữ liệu, huấn luyện BPE và đóng gói token | `train.bin`, `val.bin`, `test.bin`, `meta.json`, `tokenizer.json` |
| 3 | [02_benchmark.ipynb](../notebooks/02_benchmark.ipynb) | Đo tốc độ và bộ nhớ cho bốn cấu hình | JSON benchmark in ra notebook |
| 4 | [10_run_experiment.ipynb](../notebooks/10_run_experiment.ipynb) | Huấn luyện một experiment đã chọn | Thư mục run, checkpoint và log |
| 5 | [20_analysis.ipynb](../notebooks/20_analysis.ipynb) | Tổng hợp log và vẽ biểu đồ | CSV và PNG |

Đây là quy trình trong môi trường Kaggle. Notebook 01 và 10 hiện dùng URL GitHub dạng placeholder (`https://github.com/<org>/deepseek-v3-techniques-lab.git`), vì vậy cần thay bằng URL repository thật trước khi chạy.

## 1. Kiểm tra môi trường — `00_env_check.ipynb`

### Các cell thực hiện

1. Chạy `nvidia-smi`, `free -h` và `df -h` để hiển thị thông tin GPU, RAM và dung lượng đĩa. Nếu hai đường dẫn Kaggle không tồn tại, lệnh `df` dự phòng kiểm tra thư mục hiện tại.
2. Dùng Python, `platform` và PyTorch để thu thập:
   - phiên bản Python, hệ điều hành/nền tảng và số CPU;
   - phiên bản PyTorch, CUDA và trạng thái CUDA;
   - hỗ trợ BF16 và tên/dung lượng VRAM từng GPU;
   - dung lượng đĩa trống tại thư mục hiện hành.
3. Ghi JSON vào `env_report.json` trong thư mục làm việc hiện hành và in nội dung ra cell output.

### Mục đích và lưu ý

Đây là bước kiểm tra trước khi benchmark hoặc huấn luyện, giúp ghi nhận phần cứng thực tế thay vì giả định loại GPU/VRAM. Các lệnh `nvidia-smi`, `free` và đường dẫn `/kaggle/...` hướng đến Linux/Kaggle; không thể chạy nguyên trạng trong PowerShell Windows.

File này tự thu thập môi trường riêng; nó không gọi `src/minidsv3/utils/env_report.py`. Khi chạy training, `RunLogger` sẽ tạo một báo cáo khác tên `env.json` trong thư mục run, có thêm commit Git, trạng thái dirty, hash dữ liệu và hash tokenizer nếu có.

## 2. Chuẩn bị TinyStories — `01_data_prep.ipynb`

### Các cell thực hiện

1. Clone repository theo `GIT_REF`, chuyển vào thư mục `repo` và cài package ở chế độ editable bằng `pip install -e .`.
2. Gọi `scripts/prepare_data.py` với các tham số:
   - dataset mặc định `roneneldan/TinyStories`;
   - thư mục dữ liệu `/kaggle/working/mini-dsv3-tinystories-v1`;
   - thư mục lưu ID split `/kaggle/working/splits`;
   - tokenizer tại `/kaggle/working/mini-dsv3-tinystories-v1/tokenizer.json`;
   - vocabulary 8192, validation 10.000 truyện, tối đa 300.000 truyện train và seed 42.

### Logic xử lý thật trong `scripts/prepare_data.py`

Script gọi các hàm trong `src/minidsv3/data/prepare_tinystories.py`, `src/minidsv3/data/tokenizer.py` và `src/minidsv3/data/dataset.py` để:

1. Tải split `train` và `validation` của TinyStories từ Hugging Face.
2. Chuẩn hóa khoảng trắng, loại truyện ngắn hơn 20 ký tự và khử trùng lặp theo SHA-256. Các hash trùng với split validation chính thức bị loại khỏi train.
3. Dùng validation chính thức làm `test`; rút ngẫu nhiên `val` từ tập train còn lại theo seed; lấy tối đa số truyện train đã yêu cầu. Có kiểm tra giao nhau giữa các split.
4. Lưu danh sách hash từng split thành `train.ids`, `val.ids`, `test.ids` trong thư mục splits.
5. Huấn luyện ByteLevel BPE **chỉ trên train** (không dùng val/test), kiểm tra round-trip trên tối đa 1.000 mẫu và lưu tokenizer cùng SHA-256.
6. Tokenize từng truyện, nối bằng `<eos>`, ghi mảng `uint16` thành các file nhị phân, tính hash và ghi metadata.

### Đầu ra dự kiến

- Trong thư mục dataset: `train.bin`, `val.bin`, `test.bin`, `meta.json`, `tokenizer.json` và file hash tokenizer `tokenizer.json.sha256`.
- Trong `/kaggle/working/splits`: các file `.ids` có hash truyện theo split.
- Tại repository trong phiên chạy script: `docs/data_report.json`.

`meta.json` lưu dataset/seed, kích thước vocabulary, hash tokenizer, kết quả round-trip, thống kê khử trùng lặp, số truyện/độ dài mỗi split, hash ID split và số token/hash từng binary. Các binary được mã hóa `uint16`, nên phải giữ vocabulary trong miền biểu diễn kiểu dữ liệu này.

### Lưu ý trước khi chạy

- Thay URL `<org>` bằng địa chỉ repo thực. `|| true` sau `git clone` sẽ bỏ qua lỗi clone; cần kiểm tra thư mục repo và package đã cài đúng, không xem thông báo lỗi clone là vô hại.
- Nếu Kaggle yêu cầu xác thực/tải dataset hoặc mạng bị giới hạn, bước tải dữ liệu từ Hugging Face có thể thất bại.
- Notebook tạo dataset trong `/kaggle/working`, còn model config mặc định dùng `data_cache/tinystories`. Notebook huấn luyện khắc phục điều này bằng cách truyền `--dataset-dir`; khi chạy ngoài notebook cần trỏ đường dẫn tương ứng.
- Upload thư mục dataset đã sinh thành Kaggle Dataset phiên bản hóa để notebook huấn luyện có thể đọc tại `/kaggle/input/mini-dsv3-tinystories-v1`.

## 3. Benchmark — `02_benchmark.ipynb`

Notebook lặp qua `exp01_aux_ntp`, `exp02_free_ntp`, `exp03_aux_mtp`, `exp04_free_mtp`, mỗi lượt gọi:

```text
python scripts/benchmark_step.py --config configs/base.yaml --exp configs/<experiment>.yaml --warmup 3 --steps 10
```

`scripts/benchmark_step.py` hợp nhất cấu hình base với override experiment, khởi tạo model, balancer và optimizer, sau đó chạy warmup và các bước forward/backward/optimizer. Nó đo thời gian mỗi step, tokens/giây và peak GPU memory, rồi in cấu hình và số tham số cùng các phép đo dưới dạng JSON. Mỗi run chỉ xử lý một config; notebook hiện không truyền `--out`, nên không lưu riêng file kết quả.

### Ma trận cấu hình

| Config | Cân bằng tải | `aux_alpha` | `bias_gamma` | MTP depth | `lambda_` |
|---|---|---:|---:|---:|---:|
| `configs/exp01_aux_ntp.yaml` | `aux` | 0.01 | 0 | 0 | 0 |
| `configs/exp02_free_ntp.yaml` | `loss_free` | 0.0001 | 0.001 | 0 | 0 |
| `configs/exp03_aux_mtp.yaml` | `aux` | 0.01 | 0 | 2 | 0.3 |
| `configs/exp04_free_mtp.yaml` | `loss_free` | 0.0001 | 0.001 | 2 | 0.3 |

Thông số mô hình/chạy chung nằm trong [base.yaml](../configs/base.yaml): model 4 lớp, `d_model=256`, 8 routed experts, Top-2, batch 64, sequence length 256 và AMP fp16. Benchmark tạo token ngẫu nhiên trong bộ nhớ; **không đọc TinyStories hay dataset đã chuẩn bị**. Mục tiêu là so tốc độ/VRAM cấu hình, không phải đánh giá chất lượng.

## 4. Huấn luyện experiment — `10_run_experiment.ipynb`

### Tham số cần chọn

- `EXP_ID`: một trong bốn experiment ở bảng trên.
- `SEED`: seed của lần chạy (mặc định 42).
- `DATASET_DIR`: đường dẫn Kaggle Dataset đầu vào.
- `RESUME_FROM`: checkpoint để tiếp tục; chuỗi rỗng nghĩa là bắt đầu mới.
- `OUTPUT_DIR`: thư mục output, hiện đặt `/kaggle/working/runs`.
- `GIT_REF`: nhánh/tag được clone. Comment gợi ý dùng tag `config-v1` cho thí nghiệm chính, nhưng giá trị hiện tại là `main`.

Notebook clone/cài repo rồi gọi `scripts/train.py` với base config, experiment override, seed, dataset và output dir. Nếu có checkpoint thì thêm `--resume-from`.

### Luồng training và artifact

`scripts/train.py` nạp config, cố định seed, mở `train.bin` và `val.bin` bằng `PackedDataset`, khởi tạo model/balancer và dùng `src/minidsv3/training/trainer.py` để huấn luyện. Dataset dùng memory-map và lấy chunk dài `seq_len + 1 + max_mtp_depth` token để hỗ trợ mục tiêu MTP. Trainer ghi vào một thư mục run có tên gồm experiment, seed và timestamp:

- `config.resolved.yaml`: cấu hình sau khi hợp nhất base/experiment/CLI;
- `env.json`: môi trường, Git commit/dirty state và hash dữ liệu/tokenizer;
- `metrics.jsonl`: log loss, learning rate, tốc độ, bộ nhớ, chỉ số cân bằng expert và validation metrics;
- `best.pt`, `last.pt`: checkpoint tốt nhất theo validation loss và checkpoint cuối;
- `summary.json`: tổng số step/token, thời gian, throughput, loss, perplexity, chỉ số mất cân bằng và thông tin checkpoint.

Trainer đánh giá validation theo `eval_every`, lưu `best.pt` khi validation loss cải thiện và dừng khi đủ step hoặc chạm giới hạn thời gian. Nếu resume, trạng thái optimizer/scheduler/balancer và RNG được khôi phục từ checkpoint; do logger tạo thư mục run mới theo timestamp khi không truyền `--run-dir`, kết quả tiếp tục sẽ được ghi sang thư mục mới.

### Các lưu ý quan trọng

- Notebook này **không** chạy `scripts/evaluate.py` trên test split. Theo [README.md](../README.md), đánh giá test là bước riêng cần chạy một lần sau khi hoàn tất mỗi run; kết quả mặc định được ghi cạnh checkpoint thành `eval_test.json`.
- Run được lưu trong `/kaggle/working/runs`, còn notebook phân tích mặc định tìm dưới `results/runs`. Cần tải/copy các thư mục run sang vị trí `results/runs` (hoặc sửa tham số notebook phân tích) trước khi tổng hợp.
- Notebook không tự publish các file nằm trong `/kaggle/working`; cần lưu hoặc tải artifact về sau khi run để tránh mất dữ liệu khi phiên Kaggle kết thúc.
- `--synthetic-data` là tùy chọn dành cho smoke test, nhưng notebook không bật cờ này. Không dùng dữ liệu synthetic thay cho dữ liệu TinyStories trong thí nghiệm chính.

## 5. Tổng hợp và biểu đồ — `20_analysis.ipynb`

Notebook chạy hai script:

```text
python scripts/aggregate_results.py --runs-dir results/runs --out results/summary.csv
python scripts/plot_results.py --runs-dir results/runs --out-dir results/figures
```

### Bảng tổng hợp

`scripts/aggregate_results.py` tìm đệ quy `summary.json` trong thư mục run, tạo một hàng mỗi run với experiment, seed, steps/tokens, thời gian, throughput, train/validation loss, perplexity, chỉ số MaxVio và VRAM. Nếu thư mục run có `eval_test.json`, script bổ sung test loss/perplexity. Nó ghi:

- `results/summary.csv`: chi tiết theo từng run;
- `results/summary_grouped.csv`: trung bình, độ lệch chuẩn và số lượng run theo `exp_id`.

Nếu không tìm thấy `summary.json`, script chỉ in thông báo và không sinh CSV. File [run_registry.csv](../results/run_registry.csv) là registry thủ công riêng; notebook/script tổng hợp không cập nhật file này.

### Biểu đồ

`scripts/plot_results.py` đọc `metrics.jsonl` và lưu vào `results/figures`:

- `val_loss_vs_tokens.png`: validation loss theo số token đã thấy;
- `B_val_loss_vs_wallclock.png`: validation loss theo thời gian;
- `A_maxvio_over_steps.png`: MaxVio trung bình qua các lớp theo step;
- `A_load_heatmap_<run>.png`: heatmap tỷ lệ tải expert của record cuối có load fraction cho từng run.

Do script chỉ đọc log training, test metrics không được vẽ trong các biểu đồ này. Trước khi chạy cần bảo đảm log từ Kaggle đã được đưa vào thư mục `results/runs` đúng cấu trúc.

## Các file mã nguồn liên quan

| File | Trách nhiệm trong quy trình |
|---|---|
| [scripts/prepare_data.py](../scripts/prepare_data.py) | Entry point chuẩn bị dữ liệu, tokenizer, split và metadata. |
| [src/minidsv3/data/prepare_tinystories.py](../src/minidsv3/data/prepare_tinystories.py) | Tải TinyStories, chuẩn hóa/khử trùng lặp và chia train/val/test theo truyện. |
| [src/minidsv3/data/tokenizer.py](../src/minidsv3/data/tokenizer.py) | Huấn luyện BPE, lưu/load tokenizer và tính hash/round-trip. |
| [src/minidsv3/data/dataset.py](../src/minidsv3/data/dataset.py) | Ghi token binary `uint16`, tạo dataset memmap và loader có thể resume. |
| [scripts/benchmark_step.py](../scripts/benchmark_step.py) | Đo throughput và VRAM cho một config. |
| [scripts/train.py](../scripts/train.py) | Khởi tạo lần chạy và kết nối config, dữ liệu, model, logger, trainer. |
| [src/minidsv3/training/trainer.py](../src/minidsv3/training/trainer.py) | Vòng lặp train/eval, checkpoint, giới hạn thời gian và summary. |
| [src/minidsv3/utils/logging.py](../src/minidsv3/utils/logging.py) | Ghi config, môi trường, log JSONL và summary theo run. |
| [scripts/evaluate.py](../scripts/evaluate.py) | Đánh giá checkpoint riêng trên validation hoặc test. |
| [scripts/aggregate_results.py](../scripts/aggregate_results.py) | Tổng hợp summary thành CSV theo run và theo experiment. |
| [scripts/plot_results.py](../scripts/plot_results.py) | Vẽ đường cong training và heatmap tải expert. |
| [configs/base.yaml](../configs/base.yaml), [configs/exp01_aux_ntp.yaml](../configs/exp01_aux_ntp.yaml), [configs/exp02_free_ntp.yaml](../configs/exp02_free_ntp.yaml), [configs/exp03_aux_mtp.yaml](../configs/exp03_aux_mtp.yaml), [configs/exp04_free_mtp.yaml](../configs/exp04_free_mtp.yaml) | Cấu hình chung và bốn nhánh thí nghiệm 2×2. |

## Checklist trước khi chạy đầy đủ

1. Cập nhật URL repository placeholder trong notebook 01 và 10; chọn Git ref ổn định cho thí nghiệm.
2. Chạy notebook 00 để xác nhận GPU, VRAM, dung lượng đĩa và phiên bản PyTorch/CUDA.
3. Chạy notebook 01 một lần, kiểm tra `meta.json` và upload dữ liệu/tokenizer thành dataset có phiên bản.
4. Chạy notebook 02 để đo mức tiêu thụ tài nguyên trước các run dài.
5. Chọn dataset đúng trong notebook 10; lưu/copy từng thư mục run khỏi vùng làm việc tạm Kaggle.
6. Chạy `scripts/evaluate.py` trên test sau khi hoàn tất run, rồi đưa `eval_test.json` vào đúng thư mục run.
7. Đặt/copy các run dưới `results/runs`, sau đó mới chạy notebook 20; xác nhận các CSV/PNG được sinh ra.
