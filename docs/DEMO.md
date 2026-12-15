# Hướng dẫn demo so sánh 4 cấu hình Mini DeepSeek-V3

Tài liệu này mô tả cách demo và so sánh 4 model đã huấn luyện (EXP-01..04, seed 42, 10.000 bước trên TinyStories).

| Model | Cân bằng tải | Dự đoán | Checkpoint (trên Kaggle) |
|---|---|---|---|
| EXP-01 | Aux loss (α = 0.01) | NTP | `runs/exp01_aux_ntp_s42/best.pt` |
| EXP-02 | Aux-loss-free (γ = 1e-3, α = 1e-4) | NTP | `runs/exp02_free_ntp_s42/best.pt` |
| EXP-03 | Aux loss (α = 0.01) | MTP, D = 2 | `runs/exp03_aux_mtp_s42/best.pt` |
| EXP-04 | Aux-loss-free | MTP, D = 2 | `runs/exp04_free_mtp_s42/best.pt` |

## 1. Nguyên tắc chọn prompt

Model được huấn luyện **chỉ trên TinyStories**: truyện ngắn tiếng Anh cho trẻ em, từ vựng đơn giản, tokenizer BPE 8.192 token. Vì vậy:

- Prompt phải là **câu mở đầu truyện bằng tiếng Anh đơn giản**, đúng văn phong của dữ liệu.
- **Không dùng** prompt tiếng Việt, câu hỏi kiến thức, toán hay code. Các prompt này nằm ngoài phân phối dữ liệu, nên cả 4 model đều sinh ra văn bản vô nghĩa và không so sánh được.
- Prompt nên ngắn (1–2 câu) và để model viết tiếp khoảng 100–150 token.

## 2. Bộ prompt đề xuất

### 2.1. Mở đầu truyện chuẩn (độ trôi chảy, mạch lạc)
- `Once upon a time, there was a little girl named Lily.`
- `One day, a little dog named Max went to the park.`
- `Tom and his mom went to the store. Tom saw a big red ball.`

### 2.2. Ghi nhớ nhân vật và chi tiết (tính nhất quán, nơi MTP có thể tạo khác biệt)
- `Lily had a blue cat and a yellow bird. One day, the cat`
- `Ben lost his toy car. He looked under the bed, but`

Cần quan sát: model có giữ đúng tên nhân vật, màu sắc và đồ vật ở các câu sau không.

### 2.3. Nguyên nhân và kết quả, cảm xúc
- `Sara was sad because her balloon flew away. Her friend said,`
- `The sun was hot, so the children wanted to`

### 2.4. Hội thoại
- `"Can I play with you?" asked the little bunny. The bear said,`

### 2.5. Kết truyện và bài học
- `...and from that day on, Tim learned that`

## 3. Giao thức so sánh công bằng

1. **Cùng điều kiện cho cả 4 model:** cùng prompt, cùng số token sinh, cùng cách giải mã.
   - Greedy decoding: kết quả tất định, dễ so sánh.
   - Hoặc sampling với `temperature = 0.7`, `top_k = 50` và **cùng seed** cho cả 4 model.
2. **Chỉ dùng head chính (depth 0) để sinh văn bản.** Các module MTP bị gỡ khi suy luận, nên cả 4 model đều có 19,41M tham số suy luận.
3. **Router ở chế độ eval:** bias vẫn tham gia chọn chuyên gia nhưng được đóng băng.
4. Ghi lại toàn bộ đầu ra vào bảng (prompt × model) để đưa vào slide hoặc phụ lục.

## 4. Kỳ vọng thực tế

- Chênh lệch test loss giữa các model chỉ khoảng 0,004–0,017 nats (PPL 5,33–5,42). Vì vậy văn bản sinh ra sẽ **trông gần như nhau**.
- Không trình bày như thể có model "viết hay hơn hẳn". Demo sinh văn bản chủ yếu để cho thấy model hoạt động. Khác biệt thật nằm ở số liệu (loss, MaxVio, CV) trong báo cáo.
- Kết quả mới có **1 seed**, nên không rút ra kết luận từ một vài mẫu văn bản.

## 5. Demo trực quan cho từng kỹ thuật

### 5.1. Cân bằng tải (EXP-01 so với EXP-02)
- Đưa một câu vào model, rồi hiển thị **expert được router chọn cho từng token** ở mỗi lớp MoE (Top-2 trong 8 expert).
- Vẽ tỉ lệ tải của 8 expert trên đoạn văn đó. Giá trị lý tưởng là 12,5% mỗi expert.
- Với EXP-02/04, hiển thị thêm vector bias `b_0..b_7` của từng lớp. Bias chỉ ảnh hưởng việc chọn expert, không ảnh hưởng trọng số kết hợp.

### 5.2. Multi-Token Prediction (EXP-03/04)
- Tại mỗi vị trí, hiển thị song song:
  - head chính: dự đoán token +1;
  - MTP depth 1: dự đoán token +2;
  - MTP depth 2: dự đoán token +3.
- Đối chiếu với token thật. Độ chính xác trên tập test của EXP-03 là 58,3% / 55,1% / 54,9% ở depth 0 / 1 / 2.

## 6. Chuẩn bị

1. **Tải checkpoint:** lấy `best.pt` của 4 run từ tab Output của notebook trên Kaggle. Thư mục `results/output_light` không chứa checkpoint. Không commit file `.pt` lên Git (`.gitignore` đã chặn).
2. **Tokenizer:** `results/output_light/data/mini-dsv3-tinystories-v1/tokenizer.json`.
3. **Script sinh văn bản:** repo hiện **chưa có**. Script cần làm được các việc sau:
   - nạp config (`config.resolved.yaml`), checkpoint và tokenizer;
   - giải mã tự hồi quy với cửa sổ tối đa 256 token;
   - tùy chọn in expert được chọn cho từng token và dự đoán của các head MTP.
