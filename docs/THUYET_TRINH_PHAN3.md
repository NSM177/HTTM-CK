# Hướng dẫn thuyết trình — Phần 03: Kết quả thực nghiệm

Slide 11–16 trong `DeepSeek-V3.pptx (1).pdf`. Thời lượng gợi ý: **6–7 phút** (~1 phút/slide nội dung).

Mạch kể chuyện cho cả phần: **"MTP làm mô hình học tốt hơn trên mỗi token nhưng tốn thời gian; Aux-Loss-Free làm tải chia đều hơn gần như miễn phí; ghép cả hai cho cân bằng tốt nhất."** Mỗi slide chỉ cần chứng minh một vế của câu này.

---

## Cần sửa trên slide trước khi trình bày

| Slide | Vấn đề | Đề xuất |
|---|---|---|
| 12–16 | Đánh số mục nhảy 3.2 → 3.5 → 3.6 → 3.7 → 3.8 (thiếu 3.1, 3.3, 3.4); số hình nhảy Hình 2, 3, 4, 6 | Đánh lại 3.1 … 3.5 và Hình 1 … 5 (giám khảo dễ hỏi "các mục còn lại đâu?") |
| — | **Không có slide nào hiện bảng kết quả chính** (test loss, PPL, MaxVio của 4 run) | Nên thêm 1 slide "3.1. Kết quả tổng hợp" với bảng bên dưới, đặt trước slide đường cong loss |
| 12 | "MTP thấp hơn NTP từ khoảng 40M token trở đi" | Số liệu log cho thấy MTP đã thấp hơn ngay từ các lần đánh giá đầu (bước 500–1,000); khoảng cách rõ dần về cuối. Sửa thành "ngay từ đầu, rõ dần theo số token" |
| 13 | "Loss-free cao hơn **nhẹ** ở ~2,000 bước đầu" | Thực tế ~0.21–0.23 so với ~0.14, tức cao hơn khoảng 50% — nên nói "cao hơn rõ ở giai đoạn đầu" |
| 15 | "sát mốc 1/8 hơn **rõ rệt**"; "(Hình 5, Phụ lục D)" | Chênh lệch thật ra nhỏ (mọi ô đều trong 11.3–13.3%) → nói "đồng đều hơn". Hình 5/Phụ lục D không có trong slide → nói "xem thêm trong báo cáo" |
| 16 | "nhỉnh nhẹ ở NTP (+0.0039)" | Dễ hiểu ngược: +0.0039 nghĩa là Loss-Free **kém hơn** chút. Nói "Aux nhỉnh hơn 0.0039 nats ở NTP" |
| 16 | "Acc₀ +0.24–0.31%" | Đúng ra là **+0.24–0.31 điểm phần trăm** |

### Bảng kết quả chính (dùng cho slide 3.1 nếu thêm)

| Thí nghiệm | Val loss tốt nhất | Test loss | Test PPL | MaxVio_global | CV | Thời gian | Thông lượng |
|---|---|---|---|---|---|---|---|
| EXP-01 Aux + NTP | 1.6806 | 1.6863 | 5.399 | 0.0412 | 0.0309 | 30.0 phút | 91.1k tok/s |
| EXP-02 Free + NTP | 1.6863 | 1.6902 | 5.421 | 0.0301 | 0.0188 | 30.0 phút | 91.1k tok/s |
| EXP-03 Aux + MTP | 1.6671 | **1.6731** | **5.329** | 0.0442 | 0.0275 | 52.3 phút | 52.3k tok/s |
| EXP-04 Free + MTP | 1.6696 | 1.6736 | 5.331 | **0.0219** | **0.0147** | 52.3 phút | 52.2k tok/s |

Lời thoại (~30 giây): *"Đọc theo cột: hai run MTP có test loss thấp nhất; hai run Loss-Free có MaxVio và CV thấp nhất; EXP-04 vừa cân bằng nhất vừa có loss gần như bằng run tốt nhất. Các slide sau giải thích từng cột."*

---

## Slide 11 — Mở phần (5 giây)

> "Phần 3, nhóm em trình bày kết quả của 4 lần huấn luyện, mỗi lần 10,000 bước, 163.84 triệu token, cùng seed 42."

---

## Slide 12 — Đường cong loss: theo token vs theo thời gian (~1.5 phút)

**Cách đọc hình (nói trước khi nói kết luận):**
- Trục tung: validation loss của **head chính** (head dự đoán token kế tiếp — cái được giữ lại khi suy luận). Càng thấp càng tốt.
- (a) trục hoành là **số token đã học** → so sánh *hiệu quả dữ liệu*.
- (b) trục hoành là **thời gian thực** trên T4 → so sánh *hiệu quả tính toán*.

**Lời thoại gợi ý:**
> "Ở hình (a), với cùng lượng dữ liệu, hai đường MTP (xanh lá, đỏ) luôn nằm dưới hai đường NTP. Cuối cùng test loss giảm 0.0132 đến 0.0166 nats. Tức là MTP giúp mô hình học được nhiều hơn từ mỗi token, dù lúc suy luận ta bỏ hẳn module MTP.
> Nhưng hình (b) cho thấy cái giá: mỗi bước MTP chậm hơn, nên ở mốc 30 phút, NTP đã chạy xong và đạt ~1.681, còn MTP mới ở bước 5,500 với loss ~1.780. MTP cần ~52 phút để về đích.
> Kết luận: MTP có lợi khi **dữ liệu** là giới hạn; nếu **thời gian GPU** là giới hạn thì ở quy mô nhỏ này NTP lại hiệu quả hơn."

**Câu hỏi có thể gặp:** *"Vậy MTP có đáng không?"* → Ở DeepSeek-V3, phần MTP rất nhỏ so với mô hình 671B nên chi phí thêm không đáng kể; ở mô hình 19M của nhóm, 2 khối Transformer thêm chiếm tỉ trọng lớn nên chậm 74.5%. Đây là hiệu ứng quy mô.

---

## Slide 13 — Diễn biến MaxVio & theo từng lớp MoE (~1.5 phút)

**Cách đọc hình:**
- (a) MaxVio cấp batch theo bước huấn luyện, đã làm trơn (trung bình trượt). Nét liền = Aux, nét đứt = Loss-Free. Thấp = cân bằng hơn.
- (b) MaxVio toàn cục trên tập test, tách theo từng lớp MoE 0–3.

**Lời thoại gợi ý:**
> "Ở hình (a), đầu quá trình Loss-Free lệch tải nhiều hơn, vì bias khởi tạo bằng 0 và chỉ nhích từng bước γ = 0.001 — nó cần thời gian để 'học' được chuyên gia nào đang quá tải. Sau khoảng 2,000 bước, hai đường nét đứt xuống dưới và giữ ở dưới đến cuối: trung bình 10% bước cuối là 0.0428 so với 0.0490.
> Hình (b): đo trên toàn tập test, Loss-Free thấp hơn ở hầu hết các lớp. Đáng chú ý, EXP-03 (Aux + MTP, cột xanh lá) lệch nhiều nhất ở lớp 2 và 3 — sẽ nói ở slide sau."

**Câu hỏi có thể gặp:** *"Vì sao Loss-Free không có gradient mà vẫn cân bằng được?"* → Bias được cập nhật bằng quy tắc dấu: chuyên gia nhận nhiều token hơn trung bình thì bias giảm γ, ít hơn thì tăng γ. Bias chỉ ảnh hưởng việc *chọn* chuyên gia, không ảnh hưởng trọng số trộn đầu ra, nên không làm nhiễu loss ngôn ngữ.

---

## Slide 14 — Tương tác 2×2 và chi phí theo độ sâu (~1.5 phút)

**Cách đọc hình:**
- (a) Loss huấn luyện từng **depth**: Depth 0 = dự đoán token t+1 (head chính), Depth 1 = t+2, Depth 2 = t+3.
- (b) Cột xanh = thông lượng (nghìn token/giây), cột cam = VRAM đỉnh (GB).

**Lời thoại gợi ý:**
> "Hình (a): đoán càng xa càng khó — loss depth 1 và 2 cao hơn depth 0 khoảng 0.2. Điều này hợp lý và cho thấy các module MTP thực sự đang học, không bị suy biến.
> Hình (b) là cái giá của MTP: thông lượng giảm từ 91.1k xuống 52.3k token/giây, thời gian tăng 74.5%, VRAM tăng từ 3.76 lên 5.97 GB (+58.8%). Còn Aux-Loss-Free gần như không tốn gì: thời gian chỉ +0.03 đến 0.10%.
> Về tương tác: khi thêm MTP, cấu hình Aux bị lệch tải hơn (MaxVio 0.0412 → 0.0442), còn Loss-Free lại cân bằng hơn (0.0301 → 0.0219). EXP-04 cân bằng nhất mà test loss 1.6736 gần như bằng EXP-03. Tuy nhiên đây mới là 1 seed nên nhóm chỉ xem là xu hướng, cần thêm seed để khẳng định."

---

## Slide 15 — Phân bố token theo chuyên gia (heatmap) (~1 phút)

**Cách đọc hình:**
- Mỗi ô = % token của tập test mà một chuyên gia (cột E0–E7) nhận ở một lớp (hàng L0–L3).
- Có 8 chuyên gia nên lý tưởng mỗi ô = **12.5%** (màu trắng). Đỏ = nhận quá nhiều, xanh = quá ít.

**Lời thoại gợi ý:**
> "Ô càng trắng càng gần lý tưởng. Hai bảng bên phải (Loss-Free) nhạt màu, đồng đều hơn; EXP-04 nằm trong khoảng 12.0–12.9%. Bảng EXP-01 có ô đậm nhất là E3 lớp 3 chỉ nhận 11.3%. Cũng cần nói rõ: cả 4 cấu hình đều **không bị routing collapse** — mọi chuyên gia đều nhận từ 11% đến 13% token — nên khác biệt ở đây là tinh chỉnh, không phải khác biệt sống còn."

(Nói câu cuối giúp tránh bị bắt bẻ là phóng đại.)

---

## Slide 16 — Đối chiếu với bài báo DeepSeek-V3 gốc (~1.5 phút)

**Lời thoại gợi ý** — đọc theo cột "Đánh giá":
> "Nhóm đối chiếu **xu hướng**, không đối chiếu con số tuyệt đối.
> 1. Cân bằng tải: MaxVio toàn cục giảm 26.9% (NTP) và 50.4% (MTP) — khớp xu hướng bài báo.
> 2. Chất lượng ngôn ngữ của Aux-Loss-Free: bài báo thấy có cải thiện; ở quy mô nhỏ của nhóm thì chỉ tương đương, Aux còn nhỉnh hơn 0.0039 nats ở NTP — khác bài báo. Lý do có thể là mô hình nhỏ, dữ liệu đơn giản nên gradient của aux loss chưa gây hại đáng kể.
> 3. MTP: giảm test loss 0.0132–0.0166 nats, độ chính xác top-1 tăng 0.24–0.31 điểm phần trăm — khớp xu hướng.
> 4. Chi phí Aux-Loss-Free gần bằng 0 — khớp.
> 5. Loss tuyệt đối và benchmark thì không so được, vì mô hình gốc lớn hơn khoảng 35,000 lần và dùng dữ liệu, vocab khác."

**Chuyển sang phần 4:**
> "Những điểm khác biệt và giới hạn này sẽ được bàn ở phần Thảo luận."

---

## Câu hỏi phản biện thường gặp

| Câu hỏi | Gợi ý trả lời |
|---|---|
| Chỉ 1 seed thì kết luận được không? | Không kết luận chắc chắn các chênh lệch < 0.005 nats (vd. 1.6731 vs 1.6736). Chênh lệch MaxVio (−27% đến −50%) và loss của MTP (~0.015 nats) lớn hơn nhiều nên đáng tin hơn, nhưng vẫn cần seed 43–44. |
| Sao không so với α = 0 (không aux loss)? | Nhóm giữ α = 10⁻⁴ ở Loss-Free như DeepSeek-V3 (lớp bảo hiểm chống lệch cực đoan trong một chuỗi). Ablation α = 0 nằm trong hướng phát triển. |
| Vì sao D = 2 mà bài báo dùng D = 1? | Muốn quan sát rõ loss theo nhiều độ sâu; D = 1 là ablation tiếp theo. |
| PPL 5.3 có tốt không? | TinyStories là văn bản rất đơn giản, vocab 8,192 nên PPL thấp là bình thường; chỉ dùng để so sánh giữa 4 cấu hình, không so với mô hình khác. |
| Mô hình suy luận có dùng MTP không? | Không. Module MTP bị bỏ khi suy luận, cả 4 mô hình đều 19.41M tham số khi chạy. |

---

## Bảng thuật ngữ & viết tắt

### Kiến trúc mô hình
| Thuật ngữ | Giải thích ngắn |
|---|---|
| **MoE** (Mixture-of-Experts) | Kiến trúc "hỗn hợp chuyên gia": thay một mạng FFN bằng nhiều FFN nhỏ (chuyên gia), mỗi token chỉ đi qua vài chuyên gia → nhiều tham số nhưng tính toán ít. |
| **Expert / chuyên gia** | Một mạng FFN con trong lớp MoE. Mô hình nhóm có 8 chuyên gia định tuyến + 1 chuyên gia dùng chung. |
| **Shared expert** | Chuyên gia mà mọi token đều đi qua, học kiến thức chung. |
| **Router / bộ định tuyến** | Lớp nhỏ tính điểm token–chuyên gia và quyết định gửi token tới chuyên gia nào. |
| **Top-K (Top-2)** | Mỗi token chọn K chuyên gia có điểm cao nhất (ở đây K = 2). |
| **Sigmoid router** | Router dùng hàm sigmoid thay vì softmax để tính điểm (như DeepSeek-V3). |
| **DeepSeekMoE** | Thiết kế MoE của DeepSeek: nhiều chuyên gia nhỏ + chuyên gia dùng chung. |
| **Tham số tổng / kích hoạt** | 19.41M tổng; 9.97M thực sự được dùng cho mỗi token (vì chỉ 2/8 chuyên gia chạy). |
| **Head (chính)** | Lớp đầu ra biến vector ẩn thành xác suất trên từ vựng. Head chính dự đoán token kế tiếp. |
| **RoPE, RMSNorm, SwiGLU** | Mã hóa vị trí xoay / chuẩn hóa theo căn bậc hai trung bình bình phương / hàm kích hoạt có cổng — các thành phần Transformer hiện đại. |

### Hai kỹ thuật được đánh giá
| Thuật ngữ | Giải thích ngắn |
|---|---|
| **NTP** (Next-Token Prediction) | Dự đoán token kế tiếp — cách huấn luyện LLM thông thường. |
| **MTP** (Multi-Token Prediction) | Dự đoán thêm token t+2, t+3… bằng các module nối tiếp; chỉ dùng khi huấn luyện, bỏ khi suy luận. |
| **D (depth / độ sâu MTP)** | Số token dự đoán thêm. D = 2: dự đoán thêm t+2 và t+3. |
| **Depth 0 / 1 / 2** | Loss của head chính (t+1) / module MTP 1 (t+2) / module MTP 2 (t+3). |
| **λ (lambda)** | Trọng số của loss MTP khi cộng vào loss chính (0.3). |
| **Aux loss** (auxiliary loss, loss phụ) | Một hàm loss thêm vào để phạt việc chia tải không đều; tác động qua gradient. |
| **α (alpha)** | Hệ số của aux loss: 0.01 (Aux), 10⁻⁴ (Loss-Free). |
| **Sequence-wise** | Aux loss tính cân bằng trong từng chuỗi văn bản. |
| **Aux-Loss-Free / Loss-Free** | Cân bằng tải không cần aux loss: cộng một bias vào điểm router, bias được chỉnh theo tải thực tế. |
| **Bias (b)** | Số cộng vào điểm mỗi chuyên gia chỉ khi *chọn* chuyên gia; không nhận gradient. |
| **γ (gamma)** | Bước cập nhật bias mỗi lần (10⁻³). |
| **Load balancing / cân bằng tải** | Chia token đều cho các chuyên gia. |
| **Routing collapse** | Router dồn hết token vào vài chuyên gia, các chuyên gia khác "chết". |

### Chỉ số đánh giá
| Thuật ngữ | Giải thích ngắn |
|---|---|
| **Loss (cross-entropy)** | Độ sai của dự đoán; thấp hơn là tốt hơn. |
| **nats** | Đơn vị của loss khi dùng log tự nhiên. Chênh 0.015 nats ≈ PPL giảm ~1.5%. |
| **PPL** (perplexity) | = e^loss. Hiểu nôm na: mô hình đang phân vân giữa bao nhiêu token. 5.33 nghĩa là như chọn giữa ~5 khả năng. |
| **Val / Test** | Tập kiểm định (chọn checkpoint) / tập kiểm tra (báo cáo kết quả cuối). |
| **Acc₀** | Độ chính xác top-1 của head chính (tỉ lệ đoán đúng token kế tiếp). |
| **MaxVio** (Maximum Violation) | Mức vi phạm cân bằng lớn nhất: (tải của chuyên gia đông nhất − tải trung bình) / tải trung bình. 0 = hoàn toàn đều. |
| **MaxVio_batch** | MaxVio tính trên từng batch huấn luyện. |
| **MaxVio_global** | MaxVio tính trên toàn bộ tập test (4.51M token). |
| **CV** (Coefficient of Variation) | Hệ số biến thiên = độ lệch chuẩn / trung bình của tải các chuyên gia; đo mức đều của *tất cả* chuyên gia (MaxVio chỉ nhìn chuyên gia tệ nhất). |
| **Mốc lý tưởng 12.5%** | 1/8 — tỉ lệ token mỗi chuyên gia khi chia đều cho 8 chuyên gia. |
| **Heatmap** | Bản đồ nhiệt: dùng màu để thể hiện giá trị từng ô. |
| **Trung bình trượt** | Lấy trung bình trên một cửa sổ bước để đường cong mượt, dễ nhìn xu hướng. |

### Huấn luyện & phần cứng
| Thuật ngữ | Giải thích ngắn |
|---|---|
| **Token** | Đơn vị văn bản sau khi tách từ (thường là một phần của từ). |
| **BPE / vocab 8,192** | Thuật toán tách từ Byte-Pair Encoding; bộ từ vựng 8,192 token. |
| **Step / bước** | Một lần cập nhật trọng số. 1 bước = 64 chuỗi × 256 token = 16,384 token. |
| **Wall-clock** | Thời gian thực đo bằng đồng hồ (khác số bước hay số token). |
| **Hiệu quả mẫu** (sample efficiency) | Học được bao nhiêu trên mỗi token dữ liệu. |
| **Thông lượng** (throughput, tok/s) | Số token xử lý mỗi giây. |
| **VRAM đỉnh** | Bộ nhớ GPU dùng nhiều nhất trong lúc huấn luyện. |
| **Tesla T4** | GPU 16 GB của NVIDIA, Kaggle cấp miễn phí. |
| **fp16 AMP / fp32** | Huấn luyện độ chính xác hỗn hợp 16-bit để nhanh hơn; router vẫn tính ở 32-bit cho ổn định. |
| **AdamW, cosine lr** | Thuật toán tối ưu; lịch learning rate giảm dần theo hình cosin. |
| **Seed** | Hạt giống ngẫu nhiên; cùng seed → kết quả lặp lại được. Nhiều seed → ước lượng độ dao động. |
| **Baseline / mốc chuẩn** | Cấu hình để so sánh (EXP-01). |
| **Giai thừa 2×2** (2×2 factorial) | Thiết kế thí nghiệm bật/tắt 2 yếu tố → 4 tổ hợp, đo được tác động riêng và **tương tác**. |
| **Tương tác** | Tác động của yếu tố A thay đổi khi có yếu tố B (vd. MTP làm Aux lệch tải hơn nhưng làm Loss-Free cân bằng hơn). |
| **Ablation** | Thí nghiệm bỏ/đổi một thành phần để xem nó đóng góp gì. |
| **Benchmark downstream** | Bộ bài kiểm tra trên tác vụ thực (hỏi đáp, suy luận…) sau khi huấn luyện. |
| **Speculative decoding** | Giải mã suy đoán: dùng dự đoán nhiều token (như MTP) để sinh văn bản nhanh hơn. |
