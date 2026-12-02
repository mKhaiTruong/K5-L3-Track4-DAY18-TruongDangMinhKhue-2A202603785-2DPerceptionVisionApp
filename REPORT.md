# DroneCount: đếm xe và cảnh báo ùn tắc từ ảnh góc cao

## 1. Ý tưởng

**App làm gì:** nhận ảnh chụp từ drone hoặc camera đặt cao, phát hiện và đếm phương tiện theo 3 nhóm
(`motor`, `car`, `large` = bus/truck), rồi **cảnh báo ùn tắc** khi tổng số xe trong khung hình vượt ngưỡng N.
Trên video, cảnh báo chỉ bật khi vượt ngưỡng liên tục nhiều frame để tránh chớp tắt.

**Cho ai, ở đâu:** người điều phối giao thông hoặc ban quản lý khu vực đông xe (cổng trường, ngã tư, bãi xe),
dùng ảnh drone hoặc camera giám sát góc cao để biết lúc nào cần cử người phân luồng.

**Con số cho biết app dùng được (đo trên test chưa thấy):**
- Recall lớp `motor` ≥ 0.7 tại ngưỡng confidence đã chọn trên val. Ưu tiên recall vì bỏ sót xe làm cảnh báo kẹt xe bật trễ.
- Sai số đếm tương đối |đếm − thật| / thật ≤ 20% trung bình mỗi ảnh, vì quyết định cảnh báo dựa trên số đếm.

## 2. Dữ liệu (data card)

**Nguồn:** VisDrone2019-DET (AISKYEYE, Đại học Thiên Tân), tải qua Ultralytics `VisDrone.yaml` bằng `src/download_visdrone.py`
(log: `docs/visdrone-download.txt`). Ảnh chụp từ drone ở nhiều thành phố Trung Quốc, nhãn box do nhóm tác giả gán tay.
License: đã kiểm tra ngày 02/12/2026 trên [README chính thức](https://github.com/VisDrone/VisDrone-Dataset) và
[aiskyeye.com](http://aiskyeye.com/): **không có license ghi rõ** (repo GitHub cũng không có file LICENSE). Câu duy nhất
liên quan là "Researchers can use test-dev to publish papers". Vì vậy bài này coi VisDrone là dữ liệu **chỉ dùng cho
nghiên cứu / học tập, phi thương mại**: không phân phối lại dataset (repo chỉ có vài ảnh demo/lỗi để minh hoạ), và
trích dẫn đúng bài báo tác giả yêu cầu: Zhu et al., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI 44(11),
2021. Muốn dùng thương mại thì phải liên hệ nhóm tác giả.

**Phần tải về:** toàn bộ ảnh và nhãn gốc (train 6471 · val 548 · test-dev 1610 ảnh, 10 lớp).

**Phần tự làm** (`src/build_dataset.py`, chạy lại ra cùng kết quả với `seed=0`):
- Gộp lớp cho bài toán đếm xe: 10 lớp → 3 lớp `motor` = motor + bicycle + tricycle + awning-tricycle,
  `car` = car + van, `large` = bus + truck; bỏ pedestrian/people vì app chỉ đếm phương tiện.
- Tuyển chọn: chỉ giữ ảnh có ≥ 10 phương tiện (cảnh giao thông có ý nghĩa cho cảnh báo ùn tắc);
  để train nhanh trên Kaggle, lấy ngẫu nhiên 2000 ảnh train (`--max-train 2000`).
- Chia lại theo nguồn (xem dưới), kiểm tra tự động không có cảnh nào nằm ở hai split (`check_disjoint`, có unit test).
- Danh sách ảnh và split từng ảnh: `docs/manifest.csv`; thống kê: `docs/data-stats.txt`.
- **Soát nhãn** (`docs/label-review.csv`): rà tay **80/80 ảnh test (2547 box)** trên ảnh đã vẽ nhãn. Lỗi thấy rõ chỉ
  **10 box (0.4%)**: 6 thiếu nhãn, 4 box không khoanh vật gì, 0 sai lớp. Nhãn test **giữ nguyên** để kết quả so sánh
  được với nhãn gốc. Tuy vậy **647 box (25%) không kiểm được bằng mắt** trên 1 frame, do ba nguyên nhân chính:
  (1) xe ở xa hoặc kẹt dày, nặng nhất là motor; (2) ánh sáng: ban đêm, bóng râm, xe sáng màu bị đèn neon làm chói;
  (3) góc nhìn thẳng từ trên xuống, khi đó large gần như chỉ phân biệt với car qua chiều dài xe (3 ảnh có box large
  trông như car, khớp với lỗi 6 ở mục 4). Xe đạp, xe ba bánh gán `motor` là đúng theo cách gộp lớp ở trên, không phải lỗi.

| Split | Ảnh | Cảnh (scene) | Box motor / car / large |
|---|---:|---:|---|
| train | 2000 | 188 | 18519 / 64706 / 6979 |
| val | 1120 | 33 | 9790 / 25685 / 2987 |
| test | 80 | 17 | 449 / 1861 / 237 |

**Chia train / val / test theo nguồn:** prefix tên file VisDrone (vd `0000074` trong `0000074_16210_d_0000032.jpg`)
là id cảnh/video. Train và val lấy từ pool VisDrone train+val, chia theo hash của id cảnh (15% cảnh vào val),
nên frame cùng một cảnh luôn nằm chung một tập. Test lấy từ VisDrone test-dev, loại mọi cảnh đã xuất hiện trong
train/val, rồi lấy ngẫu nhiên 80 ảnh để có thể rà tay. Test chỉ được dùng một lần sau khi chốt model và ngưỡng.

**Riêng tư:** ảnh chụp từ drone ở độ cao lớn, mặt người và biển số gần như không nhận diện được; repo chỉ chứa
vài ảnh demo/lỗi đã thu nhỏ, không chứa dataset.

## 3. Model và train

- **Bài toán:** object detection 3 lớp, đếm số box mỗi lớp.
- **Model:** YOLO26n (bản nhỏ nhất, mới nhất của Ultralytics, 2.4M tham số), fine-tune từ trọng số COCO.
  Chọn bản nano để train nhanh trên GPU miễn phí và chạy app được cả trên CPU.
- **Cấu hình:** 20 epoch, `imgsz=640`, `batch=16`, augmentation mặc định của Ultralytics (mosaic, flip, HSV),
  `seed=0`, `deterministic=True`. Đầy đủ: `docs/train-args.yaml`.
- **Nơi train:** Kaggle Notebook, GPU Tesla T4; khoảng 23 giây/epoch, tổng ~11 phút.
- **Log:** `docs/train-log.csv` (loss và metric val theo từng epoch). Epoch 20 trên val: mAP50 = 0.479,
  mAP50-95 = 0.282; theo lớp mAP50 motor 0.308 · car 0.748 · large 0.381.
- **Chọn ngưỡng trên val** (`src/select_conf.py`, kết quả `docs/val-conf-sweep.csv`): quét conf 0.05 → 0.70,
  chọn ngưỡng có sai số đếm thấp nhất trong các ngưỡng đạt recall motor ≥ 0.7. Không ngưỡng nào đạt 0.7
  (ở conf 0.05 recall motor chỉ 0.47 nhưng sai số đếm 1.01 do quá nhiều box sai), nên chọn ngưỡng có sai số đếm
  thấp nhất: **conf = 0.2** (val: recall motor 0.284, sai số đếm 0.243). Ngưỡng lưu ở `models/conf.txt`,
  trọng số ở `models/final.pt`.

## 4. Đo trung thực

Kết quả test: Recall motor = 0.265

Kết quả test: Count error = 0.243

- 80 ảnh test (17 cảnh chưa từng thấy), conf = 0.2 chốt trên val, box đúng khi IoU ≥ 0.5 cùng lớp.
- Theo lớp: motor recall 0.265 / precision 0.484 · car 0.642 / 0.657 · large 0.392 / 0.560.
  mAP50 (Ultralytics) = 0.429, mAP50-95 = 0.241.
- Log: `docs/test-metrics.txt`, từng ảnh: `docs/test-per-image.csv`. Chạy bằng `src/evaluate.py`.
- **Kết luận:** chưa đạt mục tiêu ở mục 1 (recall motor ≥ 0.7, sai số đếm ≤ 20%). Model đếm ô tô tương đối ổn
  nhưng bỏ sót phần lớn xe máy.

**Phân tích lỗi** (5 ảnh có sai số đếm lớn nhất, lưu trong `docs/errors/`; xanh lá = nhãn, xanh dương = dự đoán đúng,
đỏ = dự đoán sai). Cả 5 ảnh đều **đếm thiếu**, không có ảnh nào đếm thừa nhiều (chỉ lác đác vài box đỏ). Lỗi 6
lấy từ video demo, vì đây là lỗi lớp mà tổng số đếm không nhìn thấy được.

1. **Vật ở xa, quá nhỏ sau khi resize** — `docs/errors/9999941_00000_d_0000031.jpg` (thật 28, đếm 10).
   ![](docs/errors/9999941_00000_d_0000031.jpg)
   Hàng xe trên cây cầu xa chỉ rộng ~10–15 px ở ảnh gốc, còn ~4 px sau khi thu về 640; model bỏ sót gần hết.
   Có một box sai ở mép phải (cửa sổ toà nhà bị nhận là xe).
2. **Góc nhìn thẳng từ trên xuống + cây che** — `docs/errors/9999947_00000_d_0000026.jpg` (thật 31, đếm 9).
   ![](docs/errors/9999947_00000_d_0000026.jpg)
   Xe máy, xe đạp đỗ dưới tán cây và trong bóng râm ở hai mép ảnh; nhìn thẳng xuống nên chỉ thấy mặt trên rất nhỏ.
   Phần lớn ảnh train là góc nghiêng nên model ít gặp kiểu nhìn này.
3. **Ban đêm, đèn neon, xe đỗ sát nhau** — `docs/errors/0000074_16210_d_0000032.jpg` (thật 11, đếm 3).
   ![](docs/errors/0000074_16210_d_0000032.jpg)
   Hàng xe máy/xe đạp đỗ sát nhau trước cửa hàng, thiếu sáng và bị người đi bộ che; cảnh đêm ít trong train
   vì bộ lọc ≥ 10 xe ưu tiên cảnh ban ngày đông xe.
4. **Nhãn khó / mơ hồ + vật bị cắt mép** — `docs/errors/0000370_00000_d_0000250.jpg` (thật 12, đếm 2).
   ![](docs/errors/0000370_00000_d_0000250.jpg)
   Xe ba bánh chở trên thùng xe tải được gán nhãn riêng từng chiếc, đầu kéo và rơ-moóc là hai box chồng nhau;
   xe tải góc phải bị cột đèn che và cắt ở mép ảnh. Ảnh ngược sáng, mờ hơi nước. Một phần "lỗi" ở đây là do cách
   gán nhãn, cho thấy sai số đếm cũng phụ thuộc định nghĩa thế nào là "một xe".
5. **Cảnh nông thôn: sót cả xe nhìn rõ + nhãn khó kiểm** — `docs/errors/9999973_00000_d_0000145.jpg` (thật 13, đếm 4).
   ![](docs/errors/9999973_00000_d_0000145.jpg)
   13 nhãn gồm 6 car, 4 large, 3 motor. Model chỉ bắt đúng xe khách lớn màu trắng, trong khi khoảng 8 xe nhìn rõ bằng mắt thường
   vẫn bị sót, kể cả chiếc bán tải trong bóng râm dù đầu xe lộ ra ngoài. Có 2–3 nhãn là xe ở xa, mờ, khó nhận ra kể cả
   bằng mắt, và 1 box không rõ đang khoanh vật gì (có thể là nhãn lỗi). Ngược lại, chiếc xe con trắng mới lộ khoảng 1/5
   ở mép ảnh được model đoán ra nhưng không có nhãn, nên bị tính là box sai (đỏ). Lỗi này cho thấy hai việc: model yếu
   ở cảnh nông thôn thưa xe, và nhãn test cũng có chỗ đáng ngờ. Vì vậy một phần sai số đếm có thể đến từ nhãn chứ
   không chỉ từ model, và cần rà tay nhãn test trước khi tin hoàn toàn vào con số 0.243.
6. **Lẫn large ↔ car giữa các frame (video demo)** — `docs/demo/traffic_counts.csv`, `docs/demo/traffic_demo.mp4`.
   Cảnh vòng xuyến gần như tĩnh, nên số xe mỗi lớp lẽ ra phải ít thay đổi giữa hai frame liền nhau. Thực tế, trong 467
   bước chuyển frame có **303 bước** số `large` thay đổi (dao động 0–8). Ngoài ra có **46 bước** là đổi chỗ thuần:
   `large` tăng k thì `car` giảm đúng k, còn `motor` không đổi. Tức là cùng một chiếc xe bị gọi là car ở frame này
   và large ở frame sau. Lý do có thể là: `van` trong VisDrone được gộp vào `car` còn `truck`/`bus` vào `large`, mà
   nhìn từ trên cao xe van, bán tải và xe tải nhỏ rất giống nhau. Hệ quả là tổng số xe (dùng cho cảnh báo) khá ổn định,
   nhưng số đếm **theo lớp** thì không dùng được. Tính lại bằng lệnh:
   ```
   python -c "import csv;r=[[int(x[k]) for k in ('motor','car','large')] for x in csv.DictReader(open('docs/demo/traffic_counts.csv'))];d=[[b-a for a,b in zip(u,v)] for u,v in zip(r,r[1:])];print(sum(x[2]!=0 for x in d),sum(x[2]!=0 and x[2]==-x[1] and x[0]==0 for x in d))"
   # in ra: 303 46
   ```

**Giới hạn của phép đo:** test chỉ 80 ảnh từ 17 cảnh, toàn bộ là ảnh drone ở Trung Quốc, chưa có ảnh giao thông
Việt Nam; nhãn test là nhãn gốc VisDrone, đã rà tay (mục 2) nhưng 25% box không kiểm được bằng mắt; sai số đếm tính trên tổng số xe nên đếm thừa và đếm thiếu
ở hai lớp khác nhau có thể bù trừ nhau.

## 5. App

`src/app.py` nhận một ảnh, một thư mục ảnh hoặc một video:
- Chạy model với ngưỡng `models/conf.txt`, **đếm số xe theo từng lớp** và tổng mỗi frame.
- **Cảnh báo ùn tắc** khi tổng ≥ N xe (mặc định 40). Class `CongestionAlert` có debounce: chỉ bật sau `--min-frames`
  frame liên tiếp vượt ngưỡng và chỉ tắt sau `--min-frames` frame liên tiếp dưới ngưỡng, nên cảnh báo trên video không
  chớp theo từng frame (có unit test trong `tests/test_app.py`).
- Đầu ra: ảnh/video có vẽ box, dòng đếm theo lớp và băng đỏ `CONGESTION ALERT`, kèm CSV đếm theo frame.

Demo: chạy app trên 80 ảnh test, cảnh báo bật ở 15 ảnh. Lưu trong `docs/demo/`: 2 ảnh có cảnh báo
(`9999979_00000_d_0000017_out.jpg`, `9999947_00000_d_0000007_out.jpg`), 2 ảnh không cảnh báo
(`9999938_00000_d_0000044_out.jpg`, `9999938_00000_d_0000013_out.jpg`) và bảng đếm `docs/demo/test_counts.csv`.

Tiêu chí chọn 4 ảnh demo: **chọn tay** để minh hoạ đủ hai trạng thái (có / không cảnh báo), không phải mẫu ngẫu nhiên.
Kết quả đầy đủ của cả 80 ảnh nằm trong `docs/demo/test_counts.csv`, nên người đọc có thể tự kiểm tra các ảnh còn lại.

![](docs/demo/9999979_00000_d_0000017_out.jpg)

**Demo video** ([`docs/demo/traffic_demo.mp4`](docs/demo/traffic_demo.mp4), H.264, 3 MB): đây là video drone quay một
vòng xuyến, nằm **ngoài** VisDrone (model chưa từng thấy cảnh này). Lệnh chạy:

```
python src/app.py --source traffic.mp4 --vid-stride 2 --min-frames 10 --threshold 70
```

- Video 4K dọc được thu nhỏ về 540×960 rồi mới vẽ. Với `--vid-stride 2`, app xử lý 1 frame trong 2 và ghi ra ở 25 fps,
  nên video demo chạy **nhanh gấp 2 lần** thực tế.
- Kết quả trên 468 frame (`docs/demo/traffic_counts.csv`): tổng số xe mỗi frame từ 54 đến 78 (trung bình 65.7). Cảnh báo
  bật ở 141 frame và đổi trạng thái 4 lần (bật ở frame 9, tắt ở frame 112, bật ở frame 209, tắt ở frame 247). Nhờ debounce
  10 frame, cảnh báo không chớp dù số đếm dao động quanh ngưỡng.
- Ngưỡng 70 được **chọn tay cho riêng video này**: cảnh vòng xuyến lúc nào cũng có khoảng 55 xe trở lên, nên dùng ngưỡng
  40 thì cảnh báo sẽ bật suốt video. Ngưỡng này chưa được hiệu chỉnh trên dữ liệu có nhãn, nên chỉ dùng để minh hoạ
  cơ chế cảnh báo.
- Số đếm trên video **không có nhãn thật** để so, nên không dùng làm số đo chính. Số đo chính nằm ở mục 4 (đo trên tập
  test). Trên video cũng thấy lớp large↔car bị lẫn nhau giữa các frame (xem mục 4).

Nguồn video: [An aerial view of a roundabout with cars](https://www.pexels.com/video/an-aerial-view-of-a-roundabout-with-cars-19735712/)
của **AltafShah** trên Pexels ("An aerial shot showcasing traffic flow at a bustling roundabout"), dùng theo
[Pexels License](https://www.pexels.com/license/) (miễn phí, không bắt buộc ghi nguồn, nhưng vẫn ghi ở đây).
File gốc `traffic.mp4` không commit vào repo (nặng), bạn tải lại từ link trên.

## 6. Thử nghiệm thêm (tuỳ chọn)

**Train lại với `imgsz=1280`**, vì lỗi chính hiện tại là xe nhỏ mất chi tiết khi resize về 640 (lỗi 1, và 25% nhãn
test khó nhìn do xe ở xa, xem mục 2). Mọi thứ khác giữ nguyên: cùng dữ liệu, 20 epoch, `batch=16`, `seed=0`, Kaggle T4.
So sánh **chỉ trên val** (1120 ảnh), cùng cách match IoU ≥ 0.5 của `src/select_conf.py`; **test không được chạy** cho
bản 1280.

| Val, conf = 0.2 | 640 (model chính) | 1280 |
|---|---:|---:|
| Recall motor | 0.284 | **0.568** |
| Recall car / large | 0.738 / 0.322 | **0.851 / 0.537** |
| Sai số đếm | 0.243 | **0.191** |
| mAP50 (epoch 20) | 0.479 | **0.669** |
| Thời gian train | ~11 phút | ~37 phút (3.3×) |

- Bản 1280 tốt hơn ở **mọi** ngưỡng (quét 0.05 → 0.70; log: `docs/val-conf-sweep-1280.csv`, `docs/train-log-1280.csv`). Recall motor tăng gấp đôi, đúng
  với giả thuyết "xe nhỏ bị mất khi resize".
- Nếu áp đúng luật chọn ngưỡng ở mục 3 (ưu tiên recall motor ≥ 0.7) thì luật sẽ chọn conf 0.05 (recall motor 0.732),
  nhưng sai số đếm lên tới 0.891. Không ngưỡng nào đạt cả hai mục tiêu. Ngưỡng cân bằng nhất là conf 0.25
  (recall motor 0.518, sai số đếm 0.182 ≤ 0.2).
- **Không đổi model chính**, vì hai lý do: (1) hết thời gian để chạy test một lần và làm lại video demo cho đúng quy trình;
  (2) app chạy trên CPU sẽ chậm khoảng 4 lần với ảnh 1280. Số liệu ở mục 3–5 vẫn là của bản 640.
- Chạy lại: giống mục 8 nhưng dùng `python src/train.py --epochs 20 --imgsz 1280 --device 0` và
  `python src/select_conf.py --imgsz 1280` (script này ghi đè `models/conf.txt` và `docs/val-conf-sweep.csv`, nên hãy chạy
  trên một bản clone riêng).

## 7. Hạn chế và bước tiếp

- **Sẽ hỏng ở đâu ngoài đời:** xe máy dày đặc kiểu Việt Nam (recall motor hiện chỉ ~0.27, nên số đếm thấp hơn thực
  tế và cảnh báo bật trễ); ban đêm, mưa, ngược sáng; drone bay cao hoặc nhìn thẳng xuống; camera cố định ở góc khác
  góc drone. Ngưỡng N = 40 chọn tạm, chưa hiệu chỉnh theo từng điểm giám sát.
- **Nếu có thêm một tuần:** chuyển sang bản 1280 (đã thắng trên val, mục 6), chạy test một lần, rồi thử thêm cắt ảnh
  thành tile (SAHI) cho xe rất nhỏ; dùng toàn bộ 6471 ảnh train và nhiều epoch hơn; thu thêm ảnh/video giao thông Việt
  Nam từ góc cao, auto-label bằng model hiện tại rồi sửa tay; chọn N theo dữ liệu lịch sử của từng điểm giám sát;
  tách lớp `motor` thành 2 bánh / 3 bánh, và xem lại ranh giới van/large (mục 2, lỗi 6). Với ban đêm: dùng drone
  gắn camera nhiệt, vì động cơ xe nóng nên nổi rõ trên nền đường mà không cần ánh sáng.

## 8. Cách chạy lại

Trên Kaggle Notebook (GPU T4, bật Internet), từ gốc repo:

```sh
git clone https://github.com/mKhaiTruong/K5-L3-Track4-DAY18-TruongDangMinhKhue-2A202603785-2DPerceptionVisionApp.git repo
cd repo
pip install -q ultralytics          # không dùng -U để giữ bản torch có sẵn của Kaggle
python src/download_visdrone.py     # tải VisDrone vào datasets/VisDrone (git-ignored)
python src/build_dataset.py --max-train 2000   # gộp lớp, lọc, chia theo cảnh -> datasets/drone3/data.yaml
python src/train.py --epochs 20 --imgsz 640 --device 0   # -> models/final.pt, docs/train-log.csv
python src/select_conf.py           # chỉ dùng val -> models/conf.txt, docs/val-conf-sweep.csv
python src/evaluate.py              # đo test một lần -> docs/test-metrics.txt, docs/errors/
python src/app.py --source datasets/drone3/images/test --threshold 40   # -> docs/demo/
```

Chạy app trên máy khác với trọng số có sẵn trong repo (`models/final.pt`, `models/conf.txt`):

```sh
pip install ultralytics
python src/app.py --source path/to/anh_hoac_video --threshold 40 --min-frames 15
```

Unit test (không cần GPU): `pip install pytest numpy` rồi `python -m pytest tests`.
