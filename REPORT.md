# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603113
Link fork GitHub: https://github.com/quanghunh/K5-L2-DAY18-HuynhNhatQuang-2A202603113-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4 (15 GB)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 101 | 24 | 112 | 6 | 7 | 25 |
| real_train (30 ảnh) | 144 | 15 | 140 | 3 | 16 | 34 |

Lỗi gặp nhiều nhất của YOLO26x là gán nắp capô của chính xe ghi hình (dải sát mép dưới ảnh, y khoảng 268–300) thành `car`. Lỗi này lặp lại ở gần như mọi ảnh train, ví dụ r045, r047, r050, r054, r061, r064, và cũng có trong test ở r019, r030, nên tôi xóa hết các box đó. Lỗi thứ hai là box thừa hoặc trùng: ở r077 có một box chỉ ôm phần kính sau của xe phía trước, nằm chồng lên box của cả chiếc xe, và ở r067, r056 có box car bị lệch so với xe thật nên tôi xóa rồi vẽ lại. Model cũng hay bỏ sót vật nhỏ ở xa hoặc bị che: tôi thêm các xe nhỏ ở cuối đường trong r012, r029, r034, thêm ba người đứng trên vỉa hè trong r058, và thêm một người nhỏ trong r011. Một số box person được xóa vì đó là người đi xe đạp, không phải người đi bộ. Trường hợp khó quyết định là r029: một người đứng cạnh xe đạp ở rìa vỉa hè, khó nhìn ra đang dắt xe hay đang ngồi trên xe. Theo quy tắc "người đang đi xe đạp thì bỏ", tôi xóa box này.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 43.5 | 69.2 | 17.9 | 83.5 |
| synth_only | 30.9 | 40.8 | 21.0 | 95.5 |

Model chỉ học 448 ảnh mô phỏng đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ còn 30.9 trên 24 ảnh thật, mất 64.6 điểm khi đổi domain. Lỗi chính là bỏ sót: ở ngưỡng tin cậy 0.25, synth_only chỉ tìm được 28/101 xe và 5/24 người, recall 26.4% so với 56.8% của real_only, dù precision cao hơn (78.6% so với 68.9%). Những box nó tìm được vẫn khớp sát nhãn (IoU trung bình khoảng 0.81), nên vấn đề không nằm ở vị trí box mà ở việc model không nhận ra vật thật. Trong `results/synth_only_misses.jpg`, ảnh r028 cho thấy cả dãy ô tô đỗ san sát dọc lề trái đều bị bỏ sót, kể cả chiếc bán tải trắng lớn sát camera bị cắt ở mép phải. Ở r020, các xe nhỏ ở xa cũng bị bỏ sót hết, model chỉ thấy hai xe giữa đường và một người cạnh cột đèn. Khác biệt rõ nhất giữa hai domain là ảnh thật có ánh sáng ngược, bóng cây, vết bẩn và phản chiếu trên kính lái, có nhiều kiểu xe thật (bán tải, SUV) đỗ che lấp nhau, trong khi ảnh CARLA sạch, ánh sáng đều và ít mẫu xe hơn. Điểm car tụt mạnh nhất (69.2 xuống 40.8), còn person ở cả hai baseline đều thấp vì tập thật chỉ có 15 người trong ảnh train.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

**thu1: thêm 200 ảnh mô phỏng.** Giả thuyết: 30 ảnh thật quá ít, nhất là với person (15 box), nên trộn thêm ảnh mô phỏng sẽ giúp model học thêm hình dạng người và xe. Thay đổi so với real_only: `synth.count = 200`, chọn ngẫu nhiên và chưa lọc theo điều kiện, không augmentation (train 30 thật + 200 synth = 230 ảnh, xem `datasets/thu1/train.txt`). Kết quả: AP50 thật tăng từ 43.5 lên 51.1 (+7.6), car tăng nhẹ từ 69.2 lên 71.0, person tăng mạnh từ 17.9 lên 31.3, precision tăng từ 68.9 lên 77.5, recall gần như giữ nguyên (55.2). Như vậy synth chủ yếu giúp lớp person. Quyết định: thử `thu2` với 100 ảnh synth để xem lượng synth ít hơn, khi ảnh thật chiếm tỉ lệ lớn hơn, có tốt hơn không.

…

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

…
