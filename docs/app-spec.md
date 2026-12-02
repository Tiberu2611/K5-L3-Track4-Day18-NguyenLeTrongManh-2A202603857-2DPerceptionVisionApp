# TrapCount: spec sản phẩm

Đếm số lần ghi nhận động vật từ ảnh camera bẫy ảnh rừng Trường Sơn, theo ba nhóm: **Chim**, **Khỉ** và **Chồn** (gồm họ chồn, họ cầy và cầy lỏn).

## 1. Vấn đề

Sau mỗi đợt thu thẻ nhớ, nhà nghiên cứu cần biết mỗi camera ghi nhận nhóm động vật nào và nhiều hay ít. Chỉ số chuẩn cho việc này là **RAI (relative abundance index)**: số lần ghi nhận trên 100 ngày camera hoạt động. Hiện nay muốn có RAI thì phải xem và đếm tay từng ảnh. Trong bộ SWG gốc có khoảng 1/4 annotation là `empty` (ảnh không có con vật), và mỗi lần kích hoạt camera chụp 3 frame, nên đếm theo ảnh thì sai.

## 2. Người dùng

**Nhà nghiên cứu bảo tồn** gộp dữ liệu nhiều camera sau mỗi đợt thu thẻ. Họ làm việc trên laptop, không có GPU, và cần một bảng số đáng tin để đưa vào báo cáo hoặc phân tích tiếp trong R hay Excel.

## 3. App trả lời câu hỏi gì

1. **Mỗi camera ghi nhận mỗi nhóm bao nhiêu lần?** Đây là phần chính: số lần ghi nhận và RAI.
2. **Mỗi lần có nhiều nhất bao nhiêu con?** Hữu ích nhất với bầy khỉ.
3. **Nên làm gì tiếp?** App tự đưa ra 1–2 gợi ý từ bảng đếm (mục 6).

## 4. Luồng sử dụng

```
Thư mục ảnh ─► model (YOLO26n fine-tune) ─► gom sequence ─► luật đếm ─┬► bảng đếm theo camera × nhóm (CSV)
               ảnh → box, lớp, conf                                     ├► biểu đồ RAI và giờ hoạt động
                                                                        └► gợi ý
```

Ở MVP, app là trang Streamlit chạy cục bộ: chọn thư mục ảnh, bấm Đếm, xem bảng và biểu đồ, tải CSV. App chỉ chạy trên CPU và không cần mạng.

## 5. Giao tiếp giữa model và app

```python
detect(image_path) -> list[{"cls": 0|1|2, "conf": float, "xyxy": [x1, y1, x2, y2]}]
# 0 = chim, 1 = khi, 2 = chon. Ngưỡng conf đọc từ models/conf.txt (chọn trên val).
```

App chỉ phụ thuộc vào hàm này. Vì vậy có thể viết và kiểm tra app trước, dùng nhãn thật trong `data/swg_3class.json` thay cho dự đoán, rồi thay bằng model khi đã train xong. Chạy app bằng nhãn thật cũng cho ra **số đếm chuẩn** để so với số đếm của model.

## 6. Luật đếm

| Luật | Định nghĩa | Lý do |
|---|---|---|
| Phát hiện | Box có `conf ≥ t` | `t` chọn trên val |
| Lần ghi nhận | Một sequence (cùng `seq_id`) có lớp X. Với ảnh không có `seq_id`: cùng camera, cách nhau không quá 60 giây | Mỗi lần kích hoạt camera chụp 3 frame, nên một con vật xuất hiện ở cả 3 frame |
| Gộp lần ghi nhận | Các lần ghi nhận cùng camera, cùng lớp, cách nhau dưới **30 phút** được tính là một | Quy ước phổ biến trong nghiên cứu camera bẫy, để một con đứng lâu trước camera không bị đếm nhiều lần |
| Số con | Số box lớp X nhiều nhất trong 1 frame của lần ghi nhận | Không cộng dồn qua các frame, để không đếm một con nhiều lần |
| Ngày hoạt động | Từ ảnh đầu tiên đến ảnh cuối cùng của camera, tính bằng ngày | Tạm thời: dữ liệu không có ngày đặt và ngày gỡ camera. Nếu có nhật ký hiện trường thì thay bằng số liệu đó |
| RAI | `số lần ghi nhận / ngày hoạt động × 100` | Chỉ số chuẩn, so được giữa các camera chạy dài ngắn khác nhau |
| Gợi ý | Camera hoạt động ≥ 30 ngày mà không ghi nhận nhóm nào: "cân nhắc dời vị trí". Nhóm có ≥ 60% lần ghi nhận từ 18h đến 6h: "nhóm hoạt động đêm, kiểm tra đèn hồng ngoại" | Biến bảng số thành hành động. Ngưỡng là giá trị ban đầu, chỉnh sau khi xem dữ liệu |

## 7. Chỉ số thành công

Đếm thiếu làm RAI thấp hơn thực tế, và nhà nghiên cứu có thể kết luận sai rằng loài đang hiếm đi. Vì vậy **recall đặt trước precision**.

| Mức | Chỉ số | Mục tiêu | Đo ở đâu |
|---|---|---|---|
| Model | Recall theo từng lớp, cấp ảnh, tại ngưỡng `t` | **≥ 0.85 ở cả 3 lớp** | Test, sau khi đã chốt `t` trên val |
| Model | Precision theo từng lớp, mAP50 | Báo kèm | Test |
| App | Sai số số lần ghi nhận theo camera: `|đếm của app − đếm từ nhãn| / đếm từ nhãn`, gộp trên các camera của tập test | **≤ 15%** | Test |
| App | Tỷ lệ lần ghi nhận có số con đúng chính xác | Báo kèm | Test |
| Vận hành | Thời gian xử lý trên CPU laptop | ≤ 0.3 giây/ảnh ở imgsz 640 | Máy chạy demo |

Cách chọn ngưỡng `t` trên val: lấy ngưỡng cho sai số đếm nhỏ nhất, với điều kiện recall của mọi lớp ≥ 0.85.

## 8. Phạm vi

**Có trong MVP:** phát hiện 3 nhóm, gom sequence, gộp theo 30 phút, đếm số lần ghi nhận và số con, RAI, biểu đồ giờ hoạt động, gợi ý, xuất CSV.

**Không có trong MVP (và lý do):**
- **Lớp Người và cảnh báo:** không có tình huống nào trong dữ liệu 3 nhóm cần hành động ngay. Dữ liệu người lại ít (344 sequence) và có vấn đề riêng tư.
- **Phân tới mức loài:** 3 nhóm là đủ để so sánh giữa các camera. Mức loài cần nhiều dữ liệu hơn cho các loài hiếm.
- **Nhận dạng từng cá thể:** cần ảnh rõ vằn hoặc đốm, ngoài khả năng của dữ liệu này.
- **Chạy mô hình occupancy trong app:** nhà nghiên cứu làm trong R. App chỉ xuất dữ liệu sạch.

## 9. Dữ liệu

Đọc từ `data/swg_3class.json`, xem [src/download_data.py](../src/download_data.py).

- 6.000 ảnh, mỗi sequence 1 ảnh, 2.000 ảnh cho mỗi nhóm. Train / val / test = 4.200 / 900 / 900 (70 / 15 / 15), chia theo `location` nên không camera nào nằm ở hai split.
- 89% ảnh từ Lào, 11% từ Việt Nam, chụp trong các năm 2017–2020.
- Tỷ lệ ghi nhận ban đêm (18h–6h, theo nhãn gốc): Khỉ 1%, Chim 6%, Chồn 69%.

**Cần sửa trước khi đo đếm:** script hiện chỉ lấy **1 frame mỗi sequence** để train. Để đo được luật đếm (gom sequence, gộp 30 phút, số con), tập **val và test phải giữ đủ mọi frame** của các camera trong split đó, gồm cả ảnh trống. Train vẫn lấy 1 frame mỗi sequence.

## 10. Rủi ro

| Rủi ro | Bằng chứng | Cách xử lý |
|---|---|---|
| Con vật nhỏ trong khung hình | Diện tích box trung vị bằng 1,8% khung | Thử imgsz 640 và 960 trên val |
| Ảnh đêm hồng ngoại | Chồn 69% ban đêm | Tách recall ngày và đêm khi đo test |
| Lớp Chồn gộp nhiều họ | Gồm chồn bạc má, cầy lỏn, chồn họng vàng, cầy vòi… | Xem confusion matrix, ghi vào mục Hạn chế |
| Loài khác không có nhãn bị coi là nền | Lợn rừng, mang có trong ảnh nhưng không có box | Chấp nhận, vì app chỉ đếm 3 nhóm |
| "Ngày hoạt động" tính tạm | Không có ngày đặt và gỡ camera | Ghi rõ trong mục Hạn chế |
| Dataset tải về gần như nguyên vẹn | Rubric yêu cầu "phần của mình" | Tự soát tay nhãn của tập test, ghi thời gian soát và số nhãn đã sửa trong data card |

## 11. Kịch bản demo (30–40 giây)

1. **Vấn đề:** "300 ảnh từ 5 camera. Camera nào có Khỉ, bao nhiêu lần?"
2. **Ca đúng:** app ra bảng RAI, số khớp với số đếm từ nhãn.
3. **Ca khó:** một bầy khỉ 4 con, 3 frame. App đếm 1 lần ghi nhận, 4 con, chứ không đếm 12.
4. **Ca sai:** một con chồn nhỏ ban đêm bị bỏ sót, làm số đếm của camera đó thiếu 1. Giải thích ngắn.

## 12. Việc tiếp theo

| # | Việc | Phụ thuộc |
|---|---|---|
| 1 | Sửa script: val và test giữ đủ frame và ảnh trống | không |
| 2 | Viết app đếm theo mục 5 và 6, chạy bằng nhãn thật để có số đếm chuẩn | việc 1 |
| 3 | Soát tay nhãn tập test | việc 1 |
| 4 | Fine-tune YOLO26n, chọn `t` trên val | có máy hoặc Colab GPU |
| 5 | Đo test một lần: recall theo lớp và sai số đếm. Phân tích 3 lỗi, quay demo | việc 2, 3, 4 |
