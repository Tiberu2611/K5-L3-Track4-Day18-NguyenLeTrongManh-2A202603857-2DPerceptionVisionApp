# Cách tối ưu TrapCount

Các bước dưới đây xếp từ rẻ đến đắt. Số liệu hiện trạng lấy từ lần đo test đầu tiên (REPORT mục 4):

| Chỉ số | Hiện tại | Mục tiêu |
|---|---|---|
| Recall theo lớp | 0.855 / 0.941 / 0.914 | ≥ 0.85 (đạt) |
| Precision theo lớp | 0.60 / 0.71 / 0.63 | báo kèm |
| Sai số đếm theo camera | 58% | ≤ 15% (chưa đạt) |

Sai số đếm cao vì model báo nhầm trên nền quá nhiều: 29% đến 38% số box dự đoán nằm trên nền, trong khi nhầm lẫn giữa 3 lớp chỉ từ 1% đến 7%. Ngưỡng 0.05 giữ lại toàn bộ số box rác đó. Gốc của vấn đề là tập train không có ảnh trống hay ảnh loài khác.

Mọi quyết định tối ưu đều so trên val. Test chỉ chạy một lần cuối, và REPORT phải ghi rõ đó là lần đo test thứ hai cùng lý do.

## Bậc 1: không train lại (khoảng 15 phút)

Dự đoán trên val đã lưu sẵn ở `data/preds_val.json` trên Colab, nên mỗi lần quét chỉ mất vài giây.

| # | Cách | Vì sao giúp | Sửa ở đâu |
|---|---|---|---|
| 1.1 | Dùng ngưỡng riêng cho từng lớp thay vì một ngưỡng chung | Khỉ đạt recall 0.86 ngay ở conf 0.4, còn Chim cần conf thấp. Ngưỡng chung buộc cả 3 lớp hạ theo lớp khó nhất | `pick_threshold`: với mỗi lớp, chọn ngưỡng cao nhất mà recall vẫn ≥ 0.85; `models/conf.txt` lưu 3 số |
| 1.2 | Chỉ tính một lần ghi nhận khi lớp X có mặt ở ít nhất 2 frame của sequence | Box rác thường chỉ xuất hiện ở 1 frame, con vật thật thường có ở cả 3. Cách này giống luật "bật cảnh báo sau N frame" trong guide | `count_events`: đếm số frame có lớp X, bỏ sequence có ít hơn K frame; quét K ∈ {1, 2} trên val |
| 1.3 | Bỏ box quá nhỏ hoặc chạm mép ảnh | Trong ảnh lỗi, nhiều box rác nằm sát mép trái, trên thân cây | Lọc box có diện tích dưới 0,1% khung hoặc chạm mép, quét trên val |
| 1.4 | Đổi quy tắc chọn ngưỡng: lấy ngưỡng có sai số đếm nhỏ nhất, với điều kiện recall ≥ 0.80 | Theo quy tắc cũ không ngưỡng nào đạt, nên script lùi về 0.05, giá trị tệ nhất cho việc đếm | `pick_threshold` |

Ước tính (chưa đo): kết hợp 1.1 và 1.2 có thể đưa sai số đếm từ 58% xuống khoảng 25% đến 35%, trong khi recall vẫn gần 0.85. Đây là cách nhanh nhất để cải thiện kết quả trước hạn nộp.

## Bậc 2: train lại với dữ liệu tốt hơn (khoảng 2 giờ trên Colab)

| # | Cách | Vì sao giúp | Sửa ở đâu |
|---|---|---|---|
| 2.1 | Thêm ảnh âm vào train: 500 ảnh trống và 500 ảnh loài khác (lợn rừng, mang, sóc…) với file nhãn rỗng | Sửa đúng nguyên nhân gốc: model học được trường hợp ảnh không có Chim, Khỉ hay Chồn. Đây là thay đổi dự kiến có tác động lớn nhất | Đã làm: `python src/download_data.py --train-negatives 1000`, notebook `notebooks/experiment_negatives.ipynb` |
| 2.2 | Train lâu hơn: 100 epoch, `patience=20` | mAP val vẫn tăng ở epoch 50 (từ 0.685 lên 0.702 trong 10 epoch cuối) | Cell train trong notebook |
| 2.3 | Tăng imgsz lên 960 | Box trung vị chỉ bằng 1,8% khung hình, và con vật nhỏ ban đêm là chỗ hay bị bỏ sót | Cell train: `imgsz=960`, `batch=16`. App cũng phải chạy ở 960, chậm hơn khoảng 2 lần trên CPU |
| 2.4 | Giới hạn số sequence mỗi camera khi chọn mẫu train | Vài camera có rất nhiều ảnh có thể áp đảo phần còn lại | Bước chọn mẫu trong `download_data.py` |

Mỗi lần chỉ đổi một thứ và so trên val, ví dụ: (a) baseline hiện tại, (b) thêm ảnh âm, (c) thêm ảnh âm và train 100 epoch. Bảng so sánh này đưa vào mục 6 của REPORT, đúng loại "thí nghiệm cải tiến có so sánh công bằng" mà rubric cộng điểm bonus.

## Bậc 3: nếu còn thời gian

| # | Cách | Ghi chú |
|---|---|---|
| 3.1 | Dùng model lớn hơn, YOLO26s | Thường tăng mAP nhưng chậm khoảng 2,5 lần trên CPU. Chỉ đổi nếu val tăng rõ |
| 3.2 | Soát tay nhãn test (`python src/evaluate.py --split test --review`) | Số đo không đẹp hơn nhưng đáng tin hơn, và tính là phần tự làm cho mục Dữ liệu (20 điểm) |
| 3.3 | Làm hai bước: MegaDetector tìm "có động vật", rồi YOLO26n phân 3 nhóm trên vùng cắt | MegaDetector được train trên hàng triệu ảnh camera bẫy nên ít báo nhầm trên nền, nhưng tốn công tích hợp hơn |
| 3.4 | Export ONNX hoặc OpenVINO để app chạy nhanh hơn trên CPU | Không đổi độ chính xác |

## Đo lại sau khi tối ưu

```sh
# trên Colab, sau khi train lại hoặc đổi luật
python src/evaluate.py --split val --pick-threshold   # so với bảng val cũ
python src/evaluate.py --split test                    # MỘT lần, sau khi chốt
```

REPORT cần ghi kết quả test lần 1 (baseline) và lần 2 (sau tối ưu), nói rõ test đã được đo hai lần, và kèm bảng val trước và sau để cho thấy mọi thay đổi đều được quyết định dựa trên val.
