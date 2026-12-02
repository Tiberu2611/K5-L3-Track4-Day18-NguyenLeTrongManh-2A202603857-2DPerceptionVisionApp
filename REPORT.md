# TrapCount · Đếm Chim, Khỉ, Chồn từ ảnh camera bẫy rừng Trường Sơn

## 1. Ý tưởng

**Cho ai:** nhà nghiên cứu bảo tồn gộp ảnh từ nhiều camera bẫy ảnh sau mỗi đợt thu thẻ nhớ.

**Làm gì:** app nhận một thư mục ảnh và trả về bảng đếm số **lần ghi nhận** của ba nhóm Chim, Khỉ và Chồn (gồm cả họ cầy và cầy lỏn) cho từng camera, quy ra **RAI** (số lần ghi nhận trên 100 ngày camera hoạt động), kèm số con nhiều nhất trong một lần ghi nhận, biểu đồ giờ hoạt động và gợi ý hành động. Hiện nay việc này phải làm bằng cách xem và đếm tay từng ảnh. Đếm theo ảnh cũng sai, vì mỗi lần kích hoạt camera chụp 3 frame và khoảng 1/4 ảnh là ảnh trống.

**Con số cho biết app dùng được** (đo trên test, ngưỡng chọn trên val):
- **Recall ≥ 0.85 ở cả 3 lớp**, tính ở cấp ảnh. Đếm thiếu làm RAI thấp hơn thực tế, và nhà nghiên cứu có thể kết luận sai rằng loài đang hiếm đi, nên recall đặt trước precision.
- **Sai số đếm theo camera ≤ 15%**, so với số đếm tính từ nhãn thật bằng cùng luật đếm.

Spec đầy đủ: [docs/app-spec.md](docs/app-spec.md).

## 2. Dữ liệu (data card)

**Nguồn (tải về):** [SWG Camera Traps 2018–2020](https://lila.science/datasets/swg-camera-traps), LILA BC, của Saola Working Group. Ảnh camera bẫy ở dãy Trường Sơn (Lào, Việt Nam), dùng file bounding box có tên loài `swg_camera_traps.bounding_boxes.with_species.zip`. License **CDLA-Permissive-1.0**. Trích dẫn: *SWG (2021): Northern and Central Annamites Camera Traps 2.0. IUCN SSC Asian Wild Cattle Specialist Group's Saola Working Group. Dataset.* Riêng tư: LILA đã gỡ toàn bộ ảnh có người khỏi bản công khai, và lớp người không được dùng trong bài này.

**Phần tự làm:**
- Gom 120 nhãn loài gốc thành 3 nhóm theo sinh học (danh sách đầy đủ trong `src/download_data.py`). Chim gồm 48 nhãn chim. Khỉ gồm mọi loài macaque cùng voọc và vượn. Chồn gồm họ chồn (Mustelidae), họ cầy (Viverridae) và cầy lỏn. Nhãn trùng do lỗi chính tả (`chinese_serow` / `chinese serow`) không thuộc 3 nhóm nên không ảnh hưởng.
- Chọn mẫu: train lấy 1 frame ngẫu nhiên mỗi sequence, tối đa 2.000 sequence mỗi nhóm. Val và test giữ **đủ mọi frame** của sequence đã chọn và thêm khoảng 20% sequence **ảnh trống**, để đo được luật đếm và báo nhầm.
- Chia split và chuyển sang nhãn YOLO.
- TODO: soát tay nhãn của tập test bằng `python src/evaluate.py --split test --review` (vẽ nhãn lên ảnh vào `data/review/test/`). Ghi thời gian soát và số nhãn đã sửa vào đây.

**Số lượng** (`data/manifest.csv`, `data/swg_3class.json`):

| Split | Ảnh | Chim | Khỉ | Chồn | Trống |
|---|---:|---:|---:|---:|---:|
| train | 4.200 | 1.400 | 1.400 | 1.400 | 0 |
| val | 2.547 | 687 | 753 | 732 | 375 |
| test | 2.533 | 646 | 783 | 735 | 369 |

Cột nhóm đếm số ảnh thuộc sequence của nhóm đó. Test gồm 206 camera. 89% ảnh từ Lào, 11% từ Việt Nam, chụp trong các năm 2017–2020.

**Chia split không rò rỉ:** chia theo **camera (`location`)**: mọi ảnh của một camera nằm trọn trong một split (kiểm tra cho thấy 0 camera và 0 sequence nằm ở hai split). Tỷ lệ số sequence train / val / test là 70 / 15 / 15 cho từng nhóm. Thuật toán gán từng camera vào split đang thiếu nhiều nhất, với seed cố định nên chạy lại ra cùng kết quả.

## 3. Model và train

TODO (điền sau khi train trên Colab bằng [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)).

Kế hoạch: fine-tune **YOLO26n** cho bài toán detection 3 lớp, imgsz 640, 50 epoch, early stopping sau 15 epoch không cải thiện, batch 32, seed 0, trên GPU T4 của Colab. Ảnh được thu về cạnh dài 1280 khi tải. Chọn bản **n** vì app chạy trên laptop chỉ có CPU. Log ở `docs/train-log.csv`, weights ở `models/final.pt`.

## 4. Đo trung thực

TODO (điền sau khi đo test **một lần** bằng `python src/evaluate.py --split test`).

Quy trình: ngưỡng conf chọn trên val bằng `python src/evaluate.py --split val --pick-threshold`. Script lấy ngưỡng có sai số đếm nhỏ nhất trong các ngưỡng giữ recall mọi lớp ≥ 0.85, rồi ghi vào `models/conf.txt`; bảng quét ở `docs/val-threshold.csv`. Sau đó đo test một lần, ghi kết quả vào `docs/test-metrics.txt` và ảnh lỗi (xanh = nhãn thật, đỏ = dự đoán) vào `docs/errors/test/`. Phân tích ít nhất 3 lỗi thật, tách theo ngày và đêm, và theo kích thước con vật.

## 5. App

**Streamlit cục bộ, chạy trên CPU:** `streamlit run app.py`. Người dùng chọn nguồn ảnh (split của dataset, hoặc một thư mục ảnh mới với mỗi thư mục con là một camera và thời gian lấy từ EXIF), bấm **Đếm**, và nhận về:

- Số lần ghi nhận của mỗi nhóm, biểu đồ RAI của các camera cao nhất, biểu đồ giờ hoạt động 24 giờ.
- Bảng đếm theo camera, tải được dưới dạng CSV.
- Gợi ý tự sinh, ví dụ: "77% lần ghi nhận Chồn vào 18h–6h: kiểm tra đèn hồng ngoại", "camera hoạt động ≥ 30 ngày không ghi nhận nhóm nào: cân nhắc dời vị trí".

**Luật đếm**, phần app làm thêm ngoài việc vẽ box (`src/count.py`): 1 lần ghi nhận = 1 sequence có nhóm X; số con = số box nhiều nhất trong 1 frame (không cộng dồn 3 frame); các lần cùng camera, cùng nhóm cách nhau dưới 30 phút được gộp làm một; RAI tính trên số ngày camera hoạt động lấy từ toàn bộ metadata gốc. Khi chưa có model, app đếm bằng nhãn thật để kiểm tra luật và giao diện.

Demo: TODO `docs/demo.gif` (ca đúng, ca bầy khỉ nhiều con, ca bỏ sót chồn ban đêm).

## 6. Thử nghiệm thêm (tuỳ chọn)

Dự kiến: so imgsz 640 và 960 trên cùng tập val, vì diện tích box trung vị chỉ bằng 1,8% khung hình.

## 7. Hạn chế và bước tiếp

- **Ngày hoạt động là ước lượng:** dữ liệu không có ngày đặt và ngày gỡ camera, nên tạm lấy ảnh đầu và ảnh cuối của camera. Camera hỏng giữa chừng sẽ làm RAI thấp hơn thực tế.
- **Lớp Chồn gộp nhiều họ** với dáng khác nhau (chồn bạc má, cầy lỏn, chồn họng vàng, cầy vòi), nên model có thể lẫn trong lớp hoặc bỏ sót loài ít ảnh.
- **Loài khác không có nhãn** (lợn rừng, mang…) bị coi là nền khi train. Ngoài thực tế, model có thể báo nhầm chúng thành Chồn.
- **Lệch địa lý:** 89% ảnh từ Lào, nên kết quả trên camera ở Việt Nam có thể kém hơn.
- **Ảnh đêm hồng ngoại** chiếm phần lớn ảnh Chồn (69% ban đêm), và đây là nơi dễ bỏ sót nhất.
- **Nếu có thêm một tuần:** soát tay toàn bộ val và test; thêm ảnh của loài khác làm mẫu âm; tách Chồn thành họ chồn và họ cầy nếu confusion matrix cho thấy lẫn nhiều; nhận ngày đặt và gỡ camera từ nhật ký hiện trường.

## 8. Cách chạy lại

Chạy từ gốc repo với Python 3.10 trở lên.

```sh
python -m pip install -r requirements.txt

# 1. Dữ liệu: metadata gốc là swg_camera_traps.bounding_boxes.with_species.zip ở gốc repo
#    (hoặc tải từ https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/swg_camera_traps.bounding_boxes.with_species.zip)
python src/download_data.py --dry-run          # chỉ ghi manifest, JSON con và cameras.csv
python src/download_data.py                    # tải cả 3 split (~5,4 GB lưu lượng)
python src/download_data.py --splits test      # chỉ tải test, đủ để chạy app và đo

# 2. Train: chạy notebooks/train_colab.ipynb trên Colab GPU, rồi chép models/ và docs/ về repo

# 3. Chọn ngưỡng trên val, rồi đo test một lần
python src/evaluate.py --split val --pick-threshold
python src/evaluate.py --split test

# 4. App
streamlit run app.py

# Kiểm tra code (không cần model, không cần ảnh)
python -m unittest discover -s tests
python src/evaluate.py --split test --gt-as-pred
```

Weights: `models/final.pt`, ngưỡng: `models/conf.txt` (TODO: đưa lên repo sau khi train, file nhỏ hơn 50 MB).
