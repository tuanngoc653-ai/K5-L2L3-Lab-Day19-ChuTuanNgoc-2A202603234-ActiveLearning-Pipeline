# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), giữ nguyên cho mọi vòng. Train trên GPU local (RTX 3050) bằng `tools/train.py` với cấu hình mặc định, riêng `workers=0` vì DataLoader nhiều worker bị crash trên Windows.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh · car 84, truck 6, pedestrian 8.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tạo danh sách bằng `python3 tools/al.py init --seed 42` và giữ nguyên, không đổi ảnh nào. Danh sách đã rải đều 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh. Hai ảnh gần nhau nhất trong cùng một đoạn cách nhau 3,25 giây (R07: 36,75 s và 40,00 s), vẫn đạt ngưỡng 3 giây. Danh sách cũng đủ đa dạng: có đường đông xe (064, 180), người đi bộ (116, 180, 249), xe tải (007, 047, 137, 234, 249) và 4 ảnh không có vật đạt tiêu chí (039, 155, 195, 278). Nhờ vậy model học được cả trường hợp không có vật. Vì vậy tôi không cần chọn tay thêm.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - Pickup thùng thấp, kể cả có giá nóc hay thanh chở thang, gán `car` (test 037, 084, 184, 220). Pickup lắp thùng dụng cụ cao hơn cabin (service body) gán `truck` (test 070, 272).
  - Van chở hàng thân kín, có logo, không có kính dọc thân gán `truck` (round2 008).
  - Xe công trình có bảng mũi tên trên nóc gán `truck` vì tôi thấy được thân xe, không phải rơ-moóc đứng riêng (round0 137).
  - Xe shuttle hay minibus có dãy cửa sổ hành khách xem là xe buýt nên bỏ, không đổi sang `truck` (test 084, 184; round0 156).
  - Người ngồi trong cabin bỏ (test 037, 070). Người ngồi trên yên xe đạp bỏ (test 253).
  - Khối mờ trên kính chắn gió và cột nhà ở mép ảnh không phải xe, nên xóa dù model gợi ý (round2 101, 082).
  - Xe nhìn rõ nhưng cao dưới 16 px vẫn bỏ. Vì vậy một số ảnh có 0 box (test 035, 068, 139, 267; round0 039, 155, 195, 278).
  - Hai người đứng sát nhau được gán hai box chồng nhau nếu thấy được thân từng người (test 253; round0 249). Nếu chỉ thấy một mảng áo sau cột thì bỏ.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.689 | 0.806 | 0.806 | 0.806 | 0.894 | 0.425 | 0.748 |
| round0 | 20 | 0.791 | 0.798 | 0.847 | 0.822 | 0.920 | 0.700 | 0.753 |
| round1 | 35 | 0.795 | 0.833 | 0.867 | 0.850 | 0.920 | 0.736 | 0.728 |
| round2 | 50 | 0.863 | 0.848 | 0.908 | 0.877 | 0.945 | 0.931 | 0.713 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 66 / 0 / 1 / 0 / 3 | **d19_029** (0,946): model ra hai box khác lớp chồng lên cùng một vật, `car` và `truck` cho xe lớn sát mép trái, `truck` và `car` cho xe thùng trắng phía sau. Model chưa phân biệt được car với truck ở xe cỡ lớn. Tôi giữ một box đúng lớp cho mỗi vật. **d19_089** (0,927): 5 xe con ở xa, cao 18–24 px, sát ngưỡng kích thước nên độ tin cậy quanh 0,5. |
| round2 | 15 / 15 | 39 / 2 / 0 / 7 / 4 | **d19_127** (0,711): có xe tải thùng trắng và xe tải sàn chở khung giá đi trước. Model phân vân car/truck với xe chuyên dụng. **d19_129** (0,691): dãy xe đỗ ngược sáng trong bóng tối, có pickup cỡ lớn (model cho cả `car` lẫn `truck`) và các xe đỗ chồng lên nhau. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có)
  - mAP50 tăng từ 0,689 (baseline) lên 0,863 (round2), tức +0,174. Recall tăng từ 0,806 lên 0,908, precision từ 0,806 lên 0,848.
  - Theo lớp: `car` tăng từ 0,894 lên 0,945, `truck` từ 0,425 lên 0,931, `pedestrian` giảm nhẹ từ 0,748 xuống 0,713.
  - Mức tăng không đều giữa các vòng: round0 +0,102 với 20 ảnh, round1 chỉ +0,004 với 15 ảnh, round2 +0,068 với 15 ảnh.
  - Round1 gần như không giúp vì nhãn vòng đó chủ yếu là dự đoán của chính model được giữ nguyên (66 trên 70 box). Model gần như học lại điều nó đã biết.
  - Round2 cần sửa nhiều hơn (thêm 7, xóa 4, chỉnh 2). Các sửa này chủ yếu là xe tải bị sót và box sai trên vật không phải xe, nên mang thông tin mới hơn.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **`truck` cải thiện nhiều nhất (+0,506 AP50).** Model COCO gọi pickup là truck. Còn guideline của bài gọi pickup thùng thấp là `car`. Vì vậy baseline có 10 FP truck, phần lớn là pickup ở test 037, 084, 184, 220. Sau fine-tune, model học theo quy ước này: FP truck giảm còn 4 và recall đạt 6/6.
  - Bộ test chỉ có 6 box truck, nên đúng hay sai một box làm recall truck đổi khoảng 17 điểm. Con số 0,931 vì vậy dao động mạnh.
  - **`pedestrian` kém nhất và không cải thiện.** Cả 4 model đều chỉ bắt đúng 5/8 người. Dữ liệu train chỉ có 11 box người (5 + 5 + 1), so với 132 box car. Cấu hình `freeze=23` chỉ train đầu phát hiện, nên model khó học thêm tư thế người mới từ chừng ấy mẫu.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi). Các ví dụ dưới đây lấy từ model round2.
  - **Bỏ sót, d19_266:** người đang cúi vào cốp sau của SUV mở cốp (box 278,145,299,190). Model không dự đoán người ở đây dù vẫn bắt được 2 người đứng thẳng bên cạnh. Giả thuyết: người cúi người chồng lên thân xe nên mất dáng đứng thẳng quen thuộc. Tư thế này cũng không có trong dữ liệu train.
  - **Bỏ sót thêm, d19_170:** 3 xe đỗ chồng nhau ở xa (282,145; 366,150; 456,137), xe thì bị xe khác che, xe thì bị cắt ở mép ảnh.
  - **Nhận nhầm, d19_253:** model dự đoán `pedestrian` (độ tin cậy 0,64) cho người đang đạp xe đạp vàng ở mép phải. Theo guideline, người đang đạp xe thì bỏ. Giả thuyết: model COCO đã quen gọi mọi hình người là person, mà dữ liệu train gần như không có ví dụ người đạp xe được để trống để dạy ngược lại.
  - **Nhận nhầm thêm, d19_267:** model dự đoán `truck` (0,54) cho dãy thùng rác lớn bên phải đường. Khối hộp tối màu có thể giống thùng xe tải.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ảnh vòng 0 chọn ngẫu nhiên, rải đều 7 đoạn ghi. Trung bình 2,3 box mỗi ảnh và 4/20 ảnh không có vật.
  - Model chọn ảnh đông vật hơn: round1 trung bình 4,5 box mỗi ảnh. Đó là ảnh nhiều xe nhỏ ở xa, xe đỗ chồng nhau, hoặc xe mà model phân vân car/truck (029, 127, 129).
  - Model còn dồn vào các đoạn ghi dài: round1 lấy toàn ảnh từ R01, R03, R07, R08. Ngoài ra, theo quy tắc điểm 0,5, nó cố ý lấy 2 ảnh không có box (round2: 057, 069) để kiểm tra trường hợp model không thấy gì.
  - Hệ quả: ảnh model chọn tốn công soát hơn nhưng nhắm đúng chỗ model yếu. Riêng round1, prelabel đã gần đúng nên công gán ít mà mức tăng cũng ít.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Bộ test lấy từ R04–R06, còn pool train lấy từ R01–R03 và R07–R10. Hai bộ không trùng đoạn ghi, nên kết quả đo khả năng chạy trên đoạn ghi mới.
  - Tuy vậy, chỉ có 3 đoạn ghi và các ảnh trong cùng một đoạn giống nhau (cùng tuyến đường, cùng ánh sáng). Số mẫu độc lập thực tế ít hơn 30 nhiều.
  - Bộ test chỉ có 6 truck và 8 pedestrian, nên AP50 của hai lớp này đổi mạnh khi chỉ một box đúng hoặc sai. Tôi chỉ chạy một seed và không có khoảng tin cậy.
  - Vì vậy, các chênh lệch nhỏ như round0 → round1 (+0,004 mAP50) hay pedestrian giảm 0,035 nằm trong mức nhiễu. Tôi không kết luận gì từ chúng. Chỉ các xu hướng lớn là đáng tin: truck tăng mạnh, tổng mAP50 tăng khoảng 0,17.
  - Nhãn test do một mình tôi gán, nên các ca biên có thể lệch, ví dụ người đứng sau xe ở d19_084 hay xe sát ngưỡng 16 px. Kết quả cũng chỉ áp dụng cho ảnh ban ngày ở vùng ngoại ô giống tập Udacity.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở round2, là số vòng bắt buộc. Vòng 3 là tùy chọn và rubric không cộng điểm.
  - Nếu có thêm hai giờ, tôi sẽ làm round3 nhưng bổ sung ảnh có người đi bộ trong pool. Pedestrian là lớp yếu nhất, mà cách chọn theo độ bất định gần như không chọn ảnh có người (round2 chỉ có 1 box người).
  - Tôi cũng sẽ train lại mỗi vòng với 2–3 seed để biết mức nhiễu của mAP50. Ngoài ra, tôi sẽ thử ít lớp freeze hơn như một thí nghiệm riêng, không dùng điểm test để chọn cấu hình.
  - Bộ test giữ nguyên như đã chốt.
