# TrapCount · Đếm Chim, Khỉ, Chồn từ ảnh camera bẫy rừng Trường Sơn

## 1. Ý tưởng

App dành cho nhà nghiên cứu bảo tồn, người phải gộp ảnh từ nhiều camera bẫy sau mỗi đợt thu thẻ nhớ. Hiện nay họ phải xem và đếm tay từng ảnh. Đếm theo ảnh cũng cho kết quả sai, vì mỗi lần kích hoạt camera chụp 3 frame và khoảng 1/4 số ảnh là ảnh trống.

TrapCount nhận một thư mục ảnh và trả về số lần ghi nhận của ba nhóm Chim, Khỉ và Chồn (Chồn gồm cả họ cầy và cầy lỏn) cho từng camera. Số này được quy ra RAI, tức số lần ghi nhận trên 100 ngày camera hoạt động. App còn cho biết số con nhiều nhất trong một lần ghi nhận, vẽ biểu đồ giờ hoạt động và đưa ra gợi ý hành động.

App được coi là dùng được khi đạt hai mục tiêu trên test, với ngưỡng chọn trên val:
- Recall ≥ 0.85 ở cả 3 lớp, tính ở cấp ảnh. Đếm thiếu làm RAI thấp hơn thực tế, và nhà nghiên cứu có thể kết luận nhầm rằng loài đang hiếm đi, nên recall được đặt trước precision.
- Sai số đếm theo camera ≤ 15%, so với số đếm tính từ nhãn thật bằng cùng luật đếm.

Spec đầy đủ ở [docs/app-spec.md](docs/app-spec.md).

## 2. Dữ liệu (data card)

Nguồn tải về là bộ [SWG Camera Traps 2018–2020](https://lila.science/datasets/swg-camera-traps) trên LILA BC, của Saola Working Group. Đây là ảnh camera bẫy ở dãy Trường Sơn (Lào, Việt Nam). Bài dùng file bounding box có tên loài `swg_camera_traps.bounding_boxes.with_species.zip`, license CDLA-Permissive-1.0. Trích dẫn: *SWG (2021): Northern and Central Annamites Camera Traps 2.0. IUCN SSC Asian Wild Cattle Specialist Group's Saola Working Group. Dataset.* Về riêng tư, LILA đã gỡ toàn bộ ảnh có người khỏi bản công khai, và bài này không dùng lớp người.

Phần tự làm:
- Gom 120 nhãn loài gốc thành 3 nhóm theo sinh học (danh sách đầy đủ trong `src/download_data.py`). Chim gồm 48 nhãn chim. Khỉ gồm mọi loài macaque cùng voọc và vượn. Chồn gồm họ chồn (Mustelidae), họ cầy (Viverridae) và cầy lỏn. Nhãn trùng do lỗi chính tả (`chinese_serow` / `chinese serow`) không thuộc 3 nhóm nên không ảnh hưởng.
- Chọn mẫu: train lấy 1 frame ngẫu nhiên mỗi sequence, tối đa 2.000 sequence mỗi nhóm. Val và test giữ đủ mọi frame của sequence đã chọn và có thêm khoảng 20% sequence ảnh trống, để đo được luật đếm và báo nhầm.
- Chia split và chuyển nhãn sang định dạng YOLO.
- TODO: soát tay nhãn của tập test bằng `python src/evaluate.py --split test --review` (lệnh này vẽ nhãn lên ảnh vào `data/review/test/`). Ghi thời gian soát và số nhãn đã sửa vào đây.

Số lượng (`data/manifest.csv`, `data/swg_3class.json`):

| Split | Ảnh | Chim | Khỉ | Chồn | Trống |
|---|---:|---:|---:|---:|---:|
| train | 4.200 | 1.400 | 1.400 | 1.400 | 0 |
| val | 2.547 | 687 | 753 | 732 | 375 |
| test | 2.533 | 646 | 783 | 735 | 369 |

Mỗi cột nhóm đếm số ảnh thuộc sequence của nhóm đó. Test có 206 camera. 89% ảnh đến từ Lào, 11% từ Việt Nam, chụp trong các năm 2017 đến 2020.

Dữ liệu được chia theo camera (`location`), nên mọi ảnh của một camera nằm trọn trong một split. Kiểm tra cho thấy không có camera hay sequence nào nằm ở hai split. Tỷ lệ số sequence train / val / test là 70 / 15 / 15 cho từng nhóm. Thuật toán gán từng camera vào split đang thiếu nhiều nhất, với seed cố định nên chạy lại ra cùng kết quả.

## 3. Model và train

Bài toán là object detection 3 lớp (`chim`, `khi`, `chon`). Box phát hiện được là đầu vào để app đếm số lần ghi nhận và số con.

Mô hình là YOLO26n pretrained (`yolo26n.pt`, Ultralytics), fine-tune trên `data/data.yaml`. Tôi chọn bản n vì app phải chạy trên laptop chỉ có CPU của nhà nghiên cứu. File weights `models/final.pt` nặng 5,4 MB.

Cấu hình: imgsz 640, 50 epoch, batch 32, `patience=15`, seed 0, augmentation mặc định của Ultralytics. Ảnh được thu về cạnh dài 1280 khi tải; nhãn YOLO đã chuẩn hoá nên không phải đổi. Model được train trên Colab với GPU T4, mất 93 phút ([notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)).

Log nằm ở [docs/train-log.csv](docs/train-log.csv), biểu đồ ở [docs/train/](docs/train/) (`results.png`, `confusion_matrix_normalized.png`, các đường PR). Checkpoint được giữ là `best.pt`, chọn theo val.

| Epoch | 10 | 20 | 30 | 40 | 50 |
|---|---:|---:|---:|---:|---:|
| val mAP50 | 0.566 | 0.626 | 0.660 | 0.685 | 0.702 |
| val mAP50-95 | 0.332 | 0.404 | 0.430 | 0.462 | 0.479 |

mAP vẫn tăng đến epoch cuối nên model chưa hội tụ. Train thêm epoch là cách cải thiện rẻ nhất (mục 7).

## 4. Đo trung thực

Kết quả test: Recall = 0.855 (lớp thấp nhất là Chim; Khỉ 0.941, Chồn 0.914)

Kết quả test: mAP50 = 0.732, mAP50-95 = 0.491

Tập test có 2.529 ảnh từ 206 camera không xuất hiện ở train hay val. Mỗi sequence có đủ mọi frame, kèm 369 ảnh trống. Test chỉ chạy một lần, sau khi đã chốt model và ngưỡng trên val. Log ở [docs/test-metrics-lan1.txt](docs/test-metrics-lan1.txt).

Ngưỡng được chọn trên val ([docs/val-threshold-lan1.csv](docs/val-threshold-lan1.csv)). Quy tắc đặt trước là lấy ngưỡng có sai số đếm nhỏ nhất trong các ngưỡng giữ recall mọi lớp ≥ 0.85. Trên val không ngưỡng nào đạt: recall Chim cao nhất là 0.844, ở conf 0.05. Script vì vậy dùng quy tắc dự phòng, chọn ngưỡng có recall nhỏ nhất cao nhất, tức conf = 0.05 (`models/conf.txt`).

| Lớp (test, conf 0.05) | Recall | Precision | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| Chim | 0.855 | 0.600 | 488 | 325 | 83 |
| Khỉ | 0.941 | 0.710 | 654 | 267 | 41 |
| Chồn | 0.914 | 0.625 | 543 | 326 | 51 |

Recall và precision tính ở cấp ảnh: ảnh được tính là có lớp X nếu có ít nhất 1 box lớp X.

So với mục tiêu ở mục 1:
- Recall ≥ 0.85 ở cả 3 lớp: đạt trên test (0.855 / 0.941 / 0.914).
- Sai số đếm theo camera ≤ 15%: không đạt, sai số là 58%. Ở conf 0.05 model sinh nhiều box conf thấp trên nền, và mỗi box sai tạo thêm một lần ghi nhận. Bảng quét trên val cho thấy sai số đếm nhỏ nhất là khoảng 29% ở conf 0.5, nhưng khi đó recall Chim chỉ còn 0.64. Với model hiện tại, không có ngưỡng nào vừa giữ recall cao vừa đếm đúng.

Nguyên nhân chính nằm trong confusion matrix (`docs/train/`): 29% đến 38% số box dự đoán của mỗi lớp rơi vào nền, trong khi nhầm lẫn giữa các lớp chỉ từ 1% đến 7%. Model ít khi nhầm Chim với Khỉ, nhưng hay "thấy" động vật ở chỗ không có gì. Lý do là tập train không có ảnh trống hay ảnh loài khác nào, nên model chưa từng học trường hợp trong ảnh không có Chim, Khỉ hay Chồn.

Phân tích lỗi thật (khung xanh lá là nhãn thật, khung đỏ là dự đoán):

1. Box rác ở conf thấp trên một ảnh đúng. Con gà lôi được bắt đúng với conf 0.90, nhưng model còn đặt vài box conf thấp trên lá và ở mép ảnh. Ở conf 0.05, mỗi box như vậy được tính là một lần ghi nhận, và đây là nguồn chính của sai số đếm.
   ![](docs/errors/test-lan1/bao_nham_public__lao__loc_0754__2018__11__image_00039.jpg)
2. Bỏ sót con chim nhỏ và báo nhầm trên cành cây. Con chim tối màu, nhỏ, nằm giữa các cành. Model không thấy nó, nhưng lại đặt box "khi" (0.56) trên một đoạn cành và vài box trên thân cây ở mép trái.
   ![](docs/errors/test-lan1/bao_nham_public__lao__loc_0021__2018__02__image_00066.jpg)
3. Ảnh phơi sáng quá trắng, hai con vật chồng lên nhau. Model bắt được khỉ (0.83) nhưng bỏ sót con chim nằm chồng một phần lên khỉ. Ảnh hồng ngoại bị cháy sáng làm mất chi tiết, và hai box chồng nhau dễ bị NMS gộp làm một.
   ![](docs/errors/test-lan1/bo_sot_public__lao__loc_0131__2019__02__image_00916.jpg)
4. Con vật ngụy trang trong bóng râm. Con chim nằm trong vùng tối, cùng màu với lá mục. Box duy nhất model đưa ra lại nằm trên một khúc gỗ ở chỗ khác.
   ![](docs/errors/test-lan1/bo_sot_public__lao__loc_0310__2020__07__image_00165.jpg)

12 ảnh lỗi do script xuất tự động nằm trong [docs/errors/test-lan1/](docs/errors/test-lan1/).

Giới hạn của phép đo:
- Recall và precision tính ở cấp ảnh, chưa xét IoU của từng box.
- Test có ảnh chứa loài khác không có nhãn (lợn rừng, mang). Một số "báo nhầm" có thể là con vật thật thuộc loài ngoài 3 nhóm, nên precision có thể đang bị đánh giá thấp hơn thực tế.
- Chưa tách được kết quả theo ngày và đêm, hay theo loài gốc, vì file dự đoán chi tiết chỉ nằm trên Colab.
- Nhãn test chưa được soát tay (mục 2).

## 5. App

App chạy cục bộ bằng Streamlit, chỉ cần CPU: `streamlit run app.py`. Người dùng chọn nguồn ảnh (một split của dataset, hoặc một thư mục ảnh mới, mỗi thư mục con là một camera và thời gian lấy từ EXIF), bấm Đếm, và nhận về:

- Số lần ghi nhận của mỗi nhóm, biểu đồ RAI của các camera cao nhất và biểu đồ giờ hoạt động 24 giờ.
- Bảng đếm theo camera, tải được dưới dạng CSV.
- Gợi ý tự sinh, ví dụ "77% lần ghi nhận Chồn vào 18h đến 6h: kiểm tra đèn hồng ngoại", hoặc "camera hoạt động ≥ 30 ngày không ghi nhận nhóm nào: cân nhắc dời vị trí".

Tab Bản đồ và tab Nhật ký dùng chung file `data/sightings.csv`, trong đó mỗi lần ghi nhận là một dòng (thời gian, camera, số con, ảnh, trạng thái). Chạy lại không tạo dòng trùng, và trạng thái người dùng đã xác nhận được giữ nguyên. Bản đồ có thanh trượt thời gian và bộ lọc theo nhóm. Camera có ghi nhận mới được khoanh vòng đỏ, lần chờ xác nhận (conf < ngưỡng + 0.2) tô màu cam. Người dùng xem ảnh và đổi trạng thái Đúng / Sai ngay trên bảng. Tọa độ camera là giả lập, sinh cố định từ mã camera, vì SWG không công bố vị trí thật để bảo vệ loài bị đe dọa. Giao diện luôn ghi rõ điều này.

Luật đếm (`src/count.py`) là phần app làm thêm ngoài việc vẽ box. Mỗi lần ghi nhận là một sequence có nhóm X. Số con là số box nhiều nhất trong một frame, không cộng dồn qua 3 frame. Các lần ghi nhận cùng camera, cùng nhóm cách nhau dưới 30 phút được gộp làm một. RAI tính trên số ngày camera hoạt động, lấy từ toàn bộ metadata gốc. Khi chưa có model, app đếm bằng nhãn thật để kiểm tra luật và giao diện.

Demo: TODO `docs/demo.gif` (ca đúng, ca bầy khỉ nhiều con, ca bỏ sót chồn ban đêm).

## 6. Thử nghiệm thêm (tuỳ chọn)

Thí nghiệm: thêm ảnh âm vào train để giảm báo nhầm trên nền, nguyên nhân chính của sai số đếm ở mục 4. Notebook: [notebooks/experiment_negatives.ipynb](notebooks/experiment_negatives.ipynb).

Val và test giữ giống hệt lần baseline. Script kiểm tra cho thấy manifest val và test trùng khớp từng dòng, và không camera nào nằm ở hai split. Train giữ nguyên 4.200 ảnh cũ và thêm 1.000 ảnh âm có nhãn rỗng, lấy từ các camera thuộc train: 500 ảnh trống và 500 ảnh loài khác (lợn rừng, mang, sóc…). Ảnh mang nhãn mơ hồ như `unidentified_animal` hay `unidentified_mammal` bị loại, vì con vật trong đó có thể thuộc Chim, Khỉ hoặc Chồn.

Mỗi cấu hình chỉ đổi một thứ so với cấu hình trước:

| Cấu hình | Thay đổi | Ngưỡng chọn trên val | Sai số đếm (val) | Recall nhỏ nhất (val) | Precision Chim / Khỉ / Chồn (val) |
|---|---|---:|---:|---:|---|
| `baseline` | 4.200 ảnh, 50 epoch | TODO | TODO | TODO | TODO |
| `neg50` | + 1.000 ảnh âm | TODO | TODO | TODO | TODO |
| `neg100` | + 1.000 ảnh âm, 100 epoch | TODO | TODO | TODO | TODO |

Cả ba cấu hình dùng cùng một quy tắc chọn ngưỡng: sai số đếm nhỏ nhất trong các ngưỡng giữ recall mọi lớp ≥ 0.85, nếu không có thì ≥ 0.80. Quy tắc này thay cho quy tắc ở lần 1, vốn lùi về conf 0.05 khi không ngưỡng nào đạt 0.85. Việc đổi quy tắc dựa trên bảng val của lần 1 (sai số đếm 67% ở conf 0.05), không dựa trên kết quả test. Bảng đầy đủ: `docs/experiment-val.csv`, `docs/val-threshold-<cấu hình>.csv`.

Cấu hình tốt nhất trên val trở thành `models/final.pt`. Test được đo lần thứ hai với cấu hình này: TODO (`docs/test-metrics-lan2.txt`).

## 7. Hạn chế và bước tiếp

- Ngày hoạt động chỉ là ước lượng. Dữ liệu không có ngày đặt và ngày gỡ camera, nên tạm lấy ảnh đầu và ảnh cuối của camera. Camera hỏng giữa chừng sẽ làm RAI thấp hơn thực tế.
- Lớp Chồn gộp nhiều họ có dáng khác nhau (chồn bạc má, cầy lỏn, chồn họng vàng, cầy vòi), nên model có thể lẫn trong lớp hoặc bỏ sót loài ít ảnh.
- Loài khác không có nhãn (lợn rừng, mang…) bị coi là nền khi train. Ngoài thực tế, model có thể báo nhầm chúng thành Chồn.
- 89% ảnh đến từ Lào, nên kết quả trên camera ở Việt Nam có thể kém hơn.
- Ảnh đêm hồng ngoại chiếm phần lớn ảnh Chồn (69% ghi nhận ban đêm), và đây là chỗ dễ bỏ sót nhất.
- App chưa đạt mục tiêu đếm: sai số 58% ở ngưỡng hiện tại (mục 4). Hiện tại số đếm của app chỉ nên dùng để khoanh vùng ảnh cần xem, chưa nên dùng thẳng làm RAI.
- Nếu có thêm một tuần: thêm khoảng 1.000 ảnh trống và ảnh loài khác vào train để giảm báo nhầm trên nền, nguyên nhân chính của sai số đếm; train thêm epoch vì mAP vẫn tăng ở epoch 50; chọn lại ngưỡng trên val theo sai số đếm; soát tay toàn bộ val và test; tách Chồn thành họ chồn và họ cầy nếu confusion matrix cho thấy lẫn nhiều; lấy ngày đặt và gỡ camera từ nhật ký hiện trường.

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
python src/evaluate.py --split val --pick-threshold --weights models/final.pt
python src/evaluate.py --split test --weights models/final.pt --tag lan2

# Thí nghiệm mục 6: notebooks/experiment_negatives.ipynb (dữ liệu: --train-negatives 1000)

# 4. App
streamlit run app.py

# Kiểm tra code (không cần model, không cần ảnh)
python -m unittest discover -s tests
python src/evaluate.py --split test --gt-as-pred
```

Weights: `models/final.pt` (5,4 MB, có trong repo). Ngưỡng: `models/conf.txt` (0.05, chọn trên val). Kết quả đo: `docs/test-metrics-lan1.txt`, `docs/val-threshold-lan1.csv`. Log train: `docs/train-log.csv`, `docs/train/`.
