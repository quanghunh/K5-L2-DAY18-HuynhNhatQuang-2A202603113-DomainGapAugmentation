# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603113
Link fork GitHub: https://github.com/quanghunh/K5-L2-DAY18-HuynhNhatQuang-2A202603113-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): GPU Tesla T4 — Google Colab cho real_only, synth_only, thu1; Kaggle cho thu2 đến thu7 (thu2 chạy trên cả hai nơi cho cùng 53.2 AP50 với seed 0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 101 | 24 | 112 | 6 | 7 | 25 |
| real_train (30 ảnh) | 144 | 15 | 140 | 3 | 16 | 34 |

Lỗi gặp nhiều nhất của YOLO26x là gán nắp capô của chính xe ghi hình (dải sát mép dưới ảnh, y khoảng 268–300) thành `car`. Lỗi này lặp lại ở gần như mọi ảnh train, ví dụ r045, r047, r050, r054, r061, r064, và cũng có trong test ở r019, r030, nên tôi xóa hết các box đó. Lỗi thứ hai là box thừa hoặc trùng: ở r077 có một box chỉ ôm phần kính sau của xe phía trước, nằm chồng lên box của cả chiếc xe, và ở r067 có box car bị lệch so với xe thật nên tôi xóa rồi vẽ lại. Model cũng hay bỏ sót vật nhỏ ở xa hoặc bị che: tôi thêm các xe nhỏ ở cuối đường trong r012, r029, r034, thêm ba người đứng trên vỉa hè trong r058, và thêm một người nhỏ trong r011. Một số box person được xóa vì đó là người đi xe đạp, không phải người đi bộ. Trường hợp khó quyết định là r029: một người đứng cạnh xe đạp ở rìa vỉa hè, khó nhìn ra đang dắt xe hay đang ngồi trên xe. Theo quy tắc "người đang đi xe đạp thì bỏ", tôi xóa box này.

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

**thu2: giảm còn 100 ảnh mô phỏng.** Giả thuyết: với 200 ảnh synth, ảnh thật chỉ chiếm 30/230 nên model có thể bị kéo về domain mô phỏng. Giảm còn 100 ảnh để ảnh thật chiếm tỉ lệ lớn hơn. Kết quả: AP50 thật đạt 53.2, tăng 2.1 so với thu1 và 9.7 so với real_only. Car giữ nguyên 71.0, person tăng từ 31.3 lên 35.5, precision 78.7. Mức chênh với thu1 nhỏ và có thể nằm trong dao động do lấy mẫu, nhưng cho thấy không cần nhiều synth. Quyết định: lấy thu2 làm nền và đo riêng tác động của lật ngang.

**thu3: thu2 + lật ngang (augmentation đơn giản, `fliplr: 0.5`).** Giả thuyết: lật ngang giúp model thấy xe và người ở cả hai phía đường, kỳ vọng AP50 tăng, nhất là person. Trong `results/thu3_batch.jpg`, một số ảnh synth đã bị lật (chữ CARLA trên thân xe buýt bị ngược ở `train-s-01-0030`), và box người vẫn ôm đúng vật sau khi lật. Kết quả: AP50 thật 50.8, giảm 2.4 so với thu2. Car tăng nhẹ lên 72.8, nhưng person giảm còn 28.9 và precision giảm từ 78.7 xuống 71.4. Số box đúng không đổi (63 car, 7 person), còn số dự đoán sai tăng (car từ 11 lên 18), tức lật ngang làm model đoán thừa nhiều hơn chứ không tìm thêm được vật. Quyết định: bỏ lật ngang, quay lại thu2.

**thu4: thu2 + lọc synth `min_person: 1`.** Giả thuyết: person là lớp yếu nhất, chỉ lấy ảnh synth có người sẽ giúp lớp này. Kết quả giống hệt thu2 đến từng con số (53.2). Kiểm tra `data/synth.csv` cho thấy cả 448 ảnh synth đều có ít nhất một người (437 ảnh có 1 người, 11 ảnh có 2 người), nên bộ lọc không loại ảnh nào và 100 ảnh chọn theo seed 0 trùng với thu2. Quyết định: muốn chọn lọc có tác dụng phải lọc theo điều kiện khác, ví dụ thời tiết.

**thu5: thu2 + chỉ lấy synth ban ngày, không mưa, không sương (`night: 0, rain: 0, fog: 0`).** Giả thuyết: 24 ảnh test thật đều chụp ban ngày, trời khô, trong khi một nửa ảnh synth là ban đêm và một nửa có mưa, nên chọn synth giống điều kiện thật sẽ giảm domain gap. Chỉ còn 112 ảnh thỏa điều kiện, lấy 100. Kết quả: AP50 thật giảm mạnh còn 46.1 (−7.1 so với thu2), car 67.3, person 25.0. Theo `data/synth.csv`, 76/112 ảnh ban ngày trời quang thuộc cùng bản đồ Town10HD và không có ảnh nào của Town04, còn `results/thu5_batch.jpg` cho thấy các ảnh rất giống nhau (cùng xe buýt trắng, cùng kiểu phố, một người băng qua đường). Tôi cho rằng việc lọc làm mất sự đa dạng: ảnh đêm, mưa, sương đóng vai trò như augmentation giúp model chịu được ánh sáng ngược, bóng cây và phản chiếu kính lái của ảnh thật. Quyết định: giữ cách chọn ngẫu nhiên từ cả 448 ảnh như thu2.

**thu6: thu2 + mosaic (augmentation nâng cao, `mosaic: 1.0`).** Giả thuyết: model hay bỏ sót xe nhỏ ở xa và xe bị cắt ở mép ảnh (r028, r020), nên ghép 4 ảnh thành 1 sẽ tạo thêm vật nhỏ và vật bị cắt, kỳ vọng recall tăng. Trong `results/thu6_batch.jpg`, mỗi ô là ảnh ghép từ nhiều mảnh, ảnh thật r046 chỉ chiếm một phần, các box ở đường ghép bị cắt theo mảnh nhưng vẫn nằm đúng vật. Kết quả: AP50 thật 50.0 (−3.2 so với thu2), car 72.0, person 28.0, recall giữ nguyên 56.0, precision giảm còn 70.7 vì số dự đoán sai tăng (person từ 8 lên 14). Giống thu3, augmentation không giúp tìm thêm vật mà làm model đoán thừa nhiều hơn. Có thể với chỉ 400 bước và 30 ảnh thật, dữ liệu khó hơn khiến model chưa kịp hội tụ, và người vốn đã nhỏ trong ảnh thật còn nhỏ hơn khi ghép. Quyết định: không dùng mosaic. Vì augmentation đơn giản trên toàn bộ ảnh không giúp, lượt sau thử thêm đúng vật đang thiếu là người, vào ảnh thật.

**thu7: thu2 + dán người vào ảnh thật (augmentation nâng cao offline, `offline: {copies: 1, apply_to: real, paste_person: 3}`).** Giả thuyết: 30 ảnh thật chỉ có 15 người nên model học quá ít người thật, vậy tạo một bản sao cho mỗi ảnh thật và dán thêm 0–3 người cắt từ simulator sẽ giúp lớp person. Lượt này train 30 ảnh thật + 30 bản sao đã dán người + 100 synth (`datasets/thu7/images/*_c1.jpg`). Trong `results/thu7_augmented.jpg` (trái là gốc, phải là bản sao), ảnh đầu tiên được dán một người đang băng qua giữa đường với kích thước và ánh sáng khá khớp cảnh thật, ảnh thứ ba có một người rất nhỏ dán ở vỉa hè phải, còn ảnh thứ hai không được dán người nào vì số người dán là ngẫu nhiên từ 0. Người dán vẫn có viền hơi rõ và ánh sáng không hoàn toàn khớp với ảnh. Kết quả: AP50 thật đạt 55.6, cao nhất trong các lượt, hơn thu2 2.4 điểm và hơn real_only 12.1 điểm. Person tăng lên 38.7, car lên 72.4, recall tăng từ 56.0 lên 64.0. Số người tìm đúng tăng từ 7 lên 13 trên 24 và số xe đúng từ 63 lên 67, nhưng số dự đoán sai cũng tăng (car 17, person 14) nên precision giảm còn 72.1. Đây là lượt augmentation duy nhất giúp model tìm thêm vật thay vì chỉ tăng dự đoán sai. Quyết định: chọn thu7 làm cấu hình cuối.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 43.5 | 69.2 | 17.9 | 56.8 | 68.9 | 83.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.9 | 40.8 | 21.0 | 26.4 | 78.6 | 95.5 |
| thu7 | 30+100+30 | 400 | 480 | 10 | 55.6 | 72.4 | 38.7 | 64.0 | 72.1 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.2 | 71.0 | 35.5 | 56.0 | 78.7 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 53.2 | 71.0 | 35.5 | 56.0 | 78.7 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.1 | 71.0 | 31.3 | 55.2 | 77.5 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 50.8 | 72.8 | 28.9 | 56.0 | 71.4 | 99.8 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 50.0 | 72.0 | 28.0 | 56.0 | 70.7 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 46.1 | 67.3 | 25.0 | 55.2 | 74.2 | 98.1 |

Cấu hình đã chọn: **thu7** (30 ảnh thật + 30 bản sao ảnh thật có dán người từ simulator + 100 ảnh synth chọn ngẫu nhiên). Trên 24 ảnh thật, thu7 đạt 55.6 AP50, hơn real_only 12.1 điểm (car +3.2, person +20.8, recall +7.2), và khoảng cách AP50 synth − thật còn 44.4 so với 64.6 của synth_only. Hai yếu tố giúp nhiều nhất là trộn một lượng vừa phải ảnh mô phỏng đa dạng (thu2, +9.7) và dán thêm người vào ảnh thật (thu7, thêm +2.4), cả hai đều chủ yếu giúp lớp person vốn rất ít trong 30 ảnh thật. Thêm nhiều synth hơn (200 ảnh), lọc synth cho giống ảnh thật, lật ngang và mosaic đều không giúp: hai phép augmentation online giữ nguyên số vật tìm đúng nhưng tăng số dự đoán sai. thu4 trùng thu2 vì bộ lọc không loại ảnh nào, nên không tính là bằng chứng độc lập.

Giới hạn: cùng 24 ảnh test được dùng để so và chọn giữa 9 lượt, nên cấu hình được chọn có thể chỉ hợp với đúng 24 ảnh này, và con số 55.6 nhiều khả năng lạc quan hơn kết quả trên ảnh mới. Tập test chỉ có 24 người, nên đúng hoặc sai thêm 1–2 người đã đổi AP person vài điểm. Các mức chênh 2–3 điểm giữa thu1, thu2, thu3, thu6, thu7 có thể chỉ do dao động. Mỗi lượt mới chạy một seed (0), nên muốn kết luận chắc hơn cần chạy lại với vài seed khác và đánh giá trên một tập ảnh thật riêng chưa dùng để chọn cấu hình.
