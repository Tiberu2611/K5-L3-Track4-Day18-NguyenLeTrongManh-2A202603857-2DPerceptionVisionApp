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

Thư mục `data/review/test/` có đủ 2.529 ảnh test mở được. Mỗi ảnh giữ tên của ảnh gốc trong `data/images/test/` để dễ đối chiếu. Có thể tạo lại bộ ảnh bằng `python src/evaluate.py --split test --review`. Lệnh này vẽ khung theo nhãn SWG và giữ cả những ảnh không có khung để người xem tìm con vật bị bỏ sót.

Bốn ảnh còn lại trong manifest không mở được. Bản sao Azure trả về HTTP 404 cho ba ảnh `private/lao/loc_0131/2018/11/image_00000–00002.jpg`. File `public/lao/loc_0008/2017/11/image_00734.jpg` tải được nhưng thiếu một phần dữ liệu JPEG.

Trong 2.188 box của tập test, hai box lấn ra ngoài mép trái khoảng 2 pixel ở kích thước gốc. Trợ lý AI đã xem lại hai ảnh này. Ở `loc_0898/2018/05/image_00165.jpg`, con vật hiện rõ sát mép trái. Ở `loc_0254/2019/05/image_00002.jpg`, ảnh hồng ngoại chỉ chụp được một phần thân con vật.

Số lượng cho lần train baseline (bản dữ liệu thí nghiệm bổ sung 1.000 ảnh âm ở train, xem mục 6):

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

Manifest test có 2.533 ảnh, gồm 369 ảnh thuộc sequence trống. Lần đo baseline dùng 2.529 ảnh tải được từ 206 camera tách riêng. Bốn ảnh thiếu bị loại khỏi phép đo. Nếu tải đủ ảnh khi chạy lại, mẫu số và metric có thể thay đổi. Model và ngưỡng được chốt trên val trước lượt đo này. [Log test lần 1](docs/test-metrics-lan1.txt).

Ngưỡng được chọn trên val ([docs/val-threshold-lan1.csv](docs/val-threshold-lan1.csv)). Quy tắc đặt trước là lấy ngưỡng có sai số đếm nhỏ nhất trong các ngưỡng giữ recall mọi lớp ≥ 0.85. Trên val không ngưỡng nào đạt: recall Chim cao nhất là 0.844, ở conf 0.05. Script vì vậy dùng quy tắc dự phòng, chọn ngưỡng có recall nhỏ nhất cao nhất, tức conf = 0.05 (`models/conf.txt`).

| Lớp (test, conf 0.05) | Recall | Precision | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| Chim | 0.855 | 0.600 | 488 | 325 | 83 |
| Khỉ | 0.941 | 0.710 | 654 | 267 | 41 |
| Chồn | 0.914 | 0.625 | 543 | 326 | 51 |

Recall và precision tính ở cấp ảnh: ảnh được tính là có lớp X nếu có ít nhất 1 box lớp X.

So với mục tiêu ở mục 1:
- Recall ≥ 0.85 ở cả 3 lớp: đạt trên test (0.855 / 0.941 / 0.914).
- Sai số đếm theo camera là 58,1%, vượt mục tiêu 15%. Ở conf 0.05, một box báo nhầm có thể tạo thêm một lần ghi nhận nếu nhóm đó chưa xuất hiện trong cùng camera và khoảng gộp. Bảng quét trên val cho thấy sai số đếm nhỏ nhất là khoảng 29% ở conf 0.5, nhưng khi đó recall Chim chỉ còn 0.64.

Nguyên nhân chính nằm trong confusion matrix (`docs/train/`): 29% đến 38% số box dự đoán của mỗi lớp rơi vào nền, trong khi nhầm lẫn giữa các lớp chỉ từ 1% đến 7%. Model ít khi nhầm Chim với Khỉ, nhưng hay "thấy" động vật ở chỗ không có gì. Lý do là tập train không có ảnh trống hay ảnh loài khác nào, nên model chưa từng học trường hợp trong ảnh không có Chim, Khỉ hay Chồn.

Phân tích lỗi thật (khung xanh lá là nhãn thật, khung đỏ là dự đoán):

1. Con gà lôi được bắt đúng với conf 0.90, nhưng model còn đặt vài box conf thấp trên lá và ở mép ảnh. Box thừa cùng lớp có thể làm tăng số con tối đa trong frame. Box thuộc lớp khác có thể tạo một lần ghi nhận sai cho lớp đó.
   ![](docs/errors/test-lan1/bao_nham_public__lao__loc_0754__2018__11__image_00039.jpg)
2. Bỏ sót con chim nhỏ và báo nhầm trên cành cây. Con chim tối màu, nhỏ, nằm giữa các cành. Model không thấy nó, nhưng lại đặt box "khi" (0.56) trên một đoạn cành và vài box trên thân cây ở mép trái.
   ![](docs/errors/test-lan1/bao_nham_public__lao__loc_0021__2018__02__image_00066.jpg)
3. Ảnh phơi sáng quá trắng, hai con vật chồng lên nhau. Model bắt được khỉ (0.83) nhưng bỏ sót con chim nằm chồng một phần lên khỉ. Vùng cháy sáng làm mất chi tiết cần để phân biệt hai con vật.
   ![](docs/errors/test-lan1/bo_sot_public__lao__loc_0131__2019__02__image_00916.jpg)
4. Con vật ngụy trang trong bóng râm. Con chim nằm trong vùng tối, cùng màu với lá mục. Box duy nhất model đưa ra lại nằm trên một khúc gỗ ở chỗ khác.
   ![](docs/errors/test-lan1/bo_sot_public__lao__loc_0310__2020__07__image_00165.jpg)

12 ảnh lỗi do script xuất tự động nằm trong [docs/errors/test-lan1/](docs/errors/test-lan1/).

Giới hạn của phép đo:
- Recall và precision tính ở cấp ảnh, chưa xét IoU của từng box.
- Với mục tiêu ba nhóm, nếu model gán Khỉ hoặc Chồn cho một loài ngoài ba nhóm thì đó vẫn là báo nhầm. Rà nhãn giúp phân biệt lỗi này với trường hợp ảnh thật sự có loài mục tiêu nhưng thiếu nhãn.
- Chưa tách được kết quả theo ngày và đêm, hay theo loài gốc, vì file dự đoán chi tiết chỉ nằm trên Colab.
- Baseline dùng nhãn gốc của SWG sau khi gom loài thành Chim, Khỉ và Chồn. Đối chiếu cả 2.533 bản ghi test trong JSON với dữ liệu nguồn cho thấy số lượng và tọa độ box đều khớp. Mỗi box cũng mang đúng nhóm tương ứng với nhãn loài gốc.

## 5. App

App chạy cục bộ bằng Streamlit, chỉ cần CPU: `streamlit run app.py`. Người dùng chọn nguồn ảnh (một split của dataset, hoặc một thư mục ảnh mới, mỗi thư mục con là một camera và thời gian lấy từ EXIF), bấm Đếm, và nhận về:

- Số lần ghi nhận của mỗi nhóm, biểu đồ RAI của các camera cao nhất và biểu đồ giờ hoạt động 24 giờ.
- Bảng đếm theo camera, tải được dưới dạng CSV.
- Gợi ý tự sinh, ví dụ "77% lần ghi nhận Chồn vào 18h đến 6h: kiểm tra đèn hồng ngoại", hoặc "camera hoạt động ≥ 30 ngày không ghi nhận nhóm nào: cân nhắc dời vị trí".

Tab Bản đồ và tab Nhật ký dùng chung file `data/sightings.csv`, trong đó mỗi lần ghi nhận là một dòng (thời gian, camera, số con, ảnh, trạng thái). Chạy lại không tạo dòng trùng, và trạng thái người dùng đã xác nhận được giữ nguyên. Bản đồ có thanh trượt thời gian và bộ lọc theo nhóm. Camera có ghi nhận mới được khoanh vòng đỏ, lần chờ xác nhận (conf < ngưỡng + 0.2) tô màu cam. Người dùng xem ảnh và đổi trạng thái Đúng / Sai ngay trên bảng. Tọa độ camera là giả lập, sinh cố định từ mã camera, vì SWG không công bố vị trí thật để bảo vệ loài bị đe dọa. Giao diện luôn ghi rõ điều này.

Luật đếm (`src/count.py`) là phần app làm thêm ngoài việc vẽ box. Mỗi lần ghi nhận là một sequence có nhóm X. Số con là số box nhiều nhất trong một frame, không cộng dồn qua 3 frame. Các lần ghi nhận cùng camera, cùng nhóm cách nhau dưới 30 phút được gộp làm một. RAI tính trên số ngày camera hoạt động, lấy từ toàn bộ metadata gốc. Khi chưa có model, app đếm bằng nhãn thật để kiểm tra luật và giao diện.

Demo: [Bảng đếm trên 9 ảnh val](docs/demo/dem.png) · [Nhật ký và ảnh để đối chiếu](docs/demo/nhat-ky.png).

Để chạy lại demo, chọn **Thư mục ảnh mới**, nhập `examples/cameras`, dùng model baseline tại conf 0.05 và bấm **Đếm**. Chín ảnh mẫu lấy từ ba sequence val của SWG (nguồn và giấy phép ở mục 2). Ảnh được thu nhỏ về cạnh dài tối đa 1.280 pixel và ghi giờ chụp từ manifest vào EXIF để việc sao chép thư mục giữa các máy vẫn giữ đúng sequence.

| Camera | Nhãn SWG trên ba frame | Kết quả app trong demo |
|---|---|---|
| `loc_0013` | Một Chồn trong từng frame lúc 01:32 | Gộp đúng thành một lần Chồn. Conf cao nhất 0.199 nên lần này chờ xác nhận. |
| `loc_0166` | Một lần Khỉ, nhiều nhất 4 con trong một frame | Đúng một lần Khỉ nhưng chỉ thấy tối đa 1 con. App còn báo thêm một lần Chim. |
| `loc_0193` | Một lần Chim | App ghi thành Khỉ với conf 0.897. Dù tổng số lần Chim của cả ba camera trùng với nhãn, vị trí ghi nhận bị sai. |

## 6. Thử nghiệm thêm (tuỳ chọn)

Thí nghiệm: thêm ảnh âm vào train để giảm báo nhầm trên nền, nguyên nhân chính của sai số đếm ở mục 4. Notebook: [notebooks/experiment_negatives.ipynb](notebooks/experiment_negatives.ipynb).

Val và test giữ giống hệt lần baseline. Script kiểm tra cho thấy manifest val và test trùng khớp từng dòng, và không camera nào nằm ở hai split. Train giữ nguyên 4.200 ảnh cũ và thêm 1.000 ảnh âm có nhãn rỗng, lấy từ các camera thuộc train: 500 ảnh trống và 500 ảnh loài khác (lợn rừng, mang, sóc…). Ảnh mang nhãn mơ hồ như `unidentified_animal` hay `unidentified_mammal` bị loại, vì con vật trong đó có thể thuộc Chim, Khỉ hoặc Chồn.

| Cấu hình | Train | Ngưỡng chọn trên val | Sai số đếm (val) | Recall nhỏ nhất (val) | Precision Chim / Khỉ / Chồn (val) |
|---|---|---:|---:|---:|---|
| `baseline` | 4.200 ảnh, 50 epoch | 0.10 | 54.10% | 0.8179 | 0.6319 / 0.6882 / 0.6841 |
| `neg30` | + 1.000 ảnh âm, 30 epoch | Chờ log val | — | — | — |

`neg30` thay đổi cả dữ liệu train và số epoch. Chênh lệch trên val sẽ phản ánh tác động kết hợp của hai thay đổi. Muốn tách riêng tác động của ảnh âm, cần thêm một lượt baseline 30 epoch với cùng cấu hình train.

Thí nghiệm dùng cùng quy tắc chọn ngưỡng cho cả hai cấu hình. Trước hết chọn sai số đếm nhỏ nhất trong các ngưỡng giữ recall mọi lớp ≥ 0.85. Nếu không có ngưỡng đạt, hạ sàn xuống 0.80. Bảng val lần 1 cho thấy conf 0.05 cho sai số đếm 67,06%. Sau khi có đủ hai cấu hình, notebook sẽ ghi bảng so sánh vào `docs/experiment-val.csv`.

Dòng baseline ở trên được tính bằng cách áp dụng quy tắc mới cho [bảng quét val đã lưu](docs/val-threshold-lan1.csv). Model và ngưỡng dùng cho kết quả test mục 4 vẫn là baseline ở conf 0.05. Việc chọn cấu hình cuối của thí nghiệm và báo cáo test lần hai cần log val của `neg30`.

## 7. Hạn chế và bước tiếp

- Ngày hoạt động chỉ là ước lượng. Dữ liệu không có ngày đặt và ngày gỡ camera, nên tạm lấy ảnh đầu và ảnh cuối của camera. Camera hỏng giữa chừng sẽ làm RAI thấp hơn thực tế.
- Các split chỉ giữ những sequence đã tuyển chọn. RAI trong demo và trên các split minh họa phép tính. Để ước tính RAI ngoài thực địa cần toàn bộ lần ghi nhận và thời gian camera thực sự hoạt động trong cùng đợt khảo sát.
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
# Có thể thêm --image-source azure để tải từ bản sao SWG khi kết nối GCP chậm.

# 2. Train: chạy notebooks/train_colab.ipynb trên Colab GPU, rồi chép models/ và docs/ về repo

# 3. Tái lập quy tắc baseline ở mục 4 khi đã có ảnh val và test
python src/evaluate.py --split val --pick-threshold --baseline-rule --weights models/baseline.pt --tag replay
python src/evaluate.py --split test --weights models/baseline.pt --conf-file models/conf-replay.txt --tag replay

# Thí nghiệm mục 6: notebooks/experiment_negatives.ipynb (dữ liệu: --train-negatives 1000)

# 4. App
python -m streamlit run app.py

# Kiểm tra code (không cần model, không cần ảnh)
python -m unittest discover -s tests
python src/evaluate.py --split test --gt-as-pred
```

Weights: `models/final.pt` (5,4 MB, có trong repo). Ngưỡng: `models/conf.txt` (0.05, chọn trên val). Kết quả đo: `docs/test-metrics-lan1.txt`, `docs/val-threshold-lan1.csv`. Log train: `docs/train-log.csv`, `docs/train/`.
