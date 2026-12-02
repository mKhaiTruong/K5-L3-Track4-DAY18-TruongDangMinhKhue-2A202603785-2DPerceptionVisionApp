# DroneCount: đếm xe và cảnh báo ùn tắc từ ảnh góc cao

> Giữ đủ 8 tiêu đề. Viết ít nhất 10 từ ở mỗi mục bắt buộc, rồi xóa các dòng gợi ý. Mục 6 có thể để trống nội dung.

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

**Nguồn:** dựa trên VisDrone2019-DET (tải qua Ultralytics, `VisDrone.yaml`). License: TODO (xác nhận trên trang VisDrone).
Phần tải về và phần tự làm được ghi tách riêng bên dưới.

**Phần tự làm:**
- Tuyển chọn: TODO tiêu chí lọc, số ảnh trước → sau khi lọc.
- Gộp lớp: 10 lớp gốc → 3 lớp (`motor` = motor + bicycle + tricycle + awning-tricycle?, `car` = car + van, `large` = bus + truck); bỏ pedestrian/people.
- Soát và sửa nhãn: TODO số ảnh đã rà, số box đã sửa theo loại (thiếu box, sai lớp, box lệch); toàn bộ ảnh test được rà tay.

**Chia train / val / test:** gom ảnh theo prefix tên file (id cảnh/video của VisDrone) rồi chia theo nhóm, nên ảnh cùng cảnh
không nằm ở hai split. TODO số ảnh mỗi split.

**Riêng tư:** ảnh chụp từ độ cao lớn, mặt người và biển số không nhận diện được. TODO kiểm lại khi rà ảnh test.

## 3. Model và train
> Ghi bài toán, mô hình, cấu hình và lý do chọn. Ghi nơi train, thời gian và đường dẫn log Coach mở được, chẳng hạn `docs/train-log.csv`.

## 4. Đo trung thực
> Ghi một dòng theo mẫu `Kết quả test: Accuracy = 0.87`. Dùng chỉ số và giá trị của bạn. Ghi số ảnh test, ngưỡng nếu có và đường dẫn log, chẳng hạn `docs/test-metrics.txt`.
>
> Kèm ảnh và giải thích cho ít nhất ba lỗi thật nếu tập test có đủ. Nếu có dưới ba lỗi, ghi số lỗi và phân tích toàn bộ lỗi thấy được. Nếu không có lỗi, ghi rõ và nêu giới hạn của tập test.

## 5. App
> Mô tả cách app dùng kết quả model để đếm, cảnh báo hoặc đo. Dùng tên như `docs/demo.gif` hoặc lưu nhiều tệp trong `docs/demo/`. Nếu dùng tên file khác hoặc link, khai báo ở mục này, ví dụ `Demo: docs/man-hinh-app.png` hoặc `Demo: https://…`.

## 6. Thử nghiệm thêm (tuỳ chọn)
> Ghi điều đã thay đổi và kết quả trên cùng tập val. Nếu báo thêm baseline zero-shot, ghi cấu hình của cả hai đã chốt trên val và kết quả đo trên cùng tập test.

## 7. Hạn chế và bước tiếp
> App sẽ hỏng ở đâu ngoài đời? Nếu có thêm một tuần, bạn làm gì?

## 8. Cách chạy lại
> Ghi lệnh cài, train, đo và chạy app từ gốc repo. Ghi đường dẫn dữ liệu, trọng số và cấu hình ngưỡng theo gốc repo. Nếu tệp lưu ở ngoài Git, ghi link và vị trí cần đặt sau khi tải.
