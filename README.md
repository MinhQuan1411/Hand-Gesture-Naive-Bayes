# Hand Gesture Classification with Gaussian Naive Bayes (+ PCA)

Bài tập môn **Xử lý ảnh số / Thị giác máy tính**: phân loại hai cử chỉ tay tĩnh là **"A" (nắm tay)** và **"Five" (xoè 5 ngón)** bằng **Gaussian Naive Bayes** trên điểm ảnh xám. Chương trình thử nghiệm **15 bộ tham số** (kích thước ảnh, `var_smoothing`, có hoặc không giảm chiều bằng **PCA**), ghi kết quả ra CSV, vẽ lưới ảnh dự đoán và ma trận nhầm lẫn.

---

## 👥 Sinh viên thực hiện

| STT | Họ và tên | GitHub |
|:-:|---|---|
| 1 | Lại Đỗ Minh Quân | [@MinhQuan1411](https://github.com/MinhQuan1411) |
| 2 | Nguyễn Vũ Thanh | [@JustStarbon112](https://github.com/JustStarbon112) |
| 3 | Hồ Ấn Triệu | [@HoAnTrieu](https://github.com/HoAnTrieu) |
| 4 | Nguyễn Thị Thủy Tiên | [@ohgum998-max](https://github.com/ohgum998-max) |

## 1. 📊 Dữ liệu & tiền xử lý

### 1.1 Bộ dữ liệu

| Mục | Giá trị |
|---|---|
| Nguồn | Bộ ảnh cử chỉ tay tĩnh 6 lớp **A, B, C, Five, Point, V**, định dạng trùng với *Static Hand Posture Database* của Sébastien Marcel (IDIAP) |
| Tổng | 7.033 ảnh `.bmp`, khoảng 231 MB |
| Tên file / nhãn | `<Lớp>-train0001.bmp`, `<Lớp>-uniform01.bmp`, `<Lớp>-complex01.bmp`. **Nhãn lấy từ tiền tố trước dấu `-`** |
| Tập test | 2 loại nền: **uniform** (đơn giản, 382 ảnh) và **complex** (phức tạp, 277 ảnh) |
| Dùng trong bài | Chỉ 2 lớp **A** (nắm tay) và **Five** (xoè 5 ngón) |
| Sau cân bằng | Train **654 + 654 = 1.308** ảnh · Test **97 + 97 = 194** ảnh (theo `results/ket_qua_thi_nghiem.csv`) |
| Có trong repo? | **Không** (dữ liệu bên thứ ba). Tải về rồi đặt theo cấu trúc bên dưới |

```
big_hand_gesture/
├── train/  A-train0001.bmp, Five-train0001.bmp, ...
└── test/   A-complex01.bmp, A-uniform01.bmp, Five-..., ...
```

### 1.2 Các bước tiền xử lý

```mermaid
flowchart LR
    subgraph RAW["📥 Ảnh gốc"]
        I["🖐️ Ảnh .bmp cử chỉ tay<br/>6 lớp · nhãn = tiền tố tên file"]
    end
    subgraph SEL["① Chọn & cân bằng · distribute_images_to_classes"]
        F["🔎 Lọc 2 lớp<br/>A (nắm) · Five (xoè)"] --> BAL["⚖️ Xáo trộn seed 42<br/>cắt về lớp ít hơn"] --> CP["📂 Chép vào class_0 / class_1"]
    end
    subgraph PRE["② Tiền xử lý · preprocess_image"]
        G["⚫ Đọc xám"] --> RS["📐 Resize IMG×IMG<br/>32 · 64 · 128"] --> N["➗ ÷ 255"] --> FL["🔢 flatten<br/>IMG² chiều"]
    end
    subgraph RED["③ Giảm chiều (tuỳ chọn)"]
        P["🧮 PCA 50 / 100<br/>fit trên train"]
    end
    M["🧠 GaussianNB"]
    Y["🎯 0 = A · 1 = Five"]
    I --> F
    CP --> G
    FL --> P --> M
    FL -->|"không PCA"| M
    M --> Y
    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class I input
    class F,BAL,CP,G,RS,N,FL comm
    class P,M proc
    class Y out
    style RAW fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style SEL fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style PRE fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style RED fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Dữ liệu vào · 🟨 Tiền xử lý · 🟪 Trích đặc trưng / mô hình · 🩵 Lưu trữ · 🟥 Đầu ra</sub>

| # | Việc làm | Code | Lý do | Kết quả |
|:-:|---|---|---|---|
| 1 | Lọc ảnh theo **tiền tố tên file** (`A-…`, `Five-…`) và đuôi ảnh | `f.split("-")[0] == CLASS_0_NAME` | Bộ dữ liệu không chia thư mục theo lớp; bài chỉ cần 2 lớp | Danh sách ảnh của A và Five |
| 2 | **Cân bằng lớp**: xáo trộn (seed 42) rồi cắt cả 2 lớp về số lượng của lớp ít hơn | `distribute_images_to_classes()` | Tránh mô hình thiên về lớp đông; accuracy 50 % đúng nghĩa "đoán ngẫu nhiên" | Train 654/654 · Test 97/97 |
| 3 | Chép ảnh vào `class_0/` (A) và `class_1/` (Five) | `shutil.copy2` | Tạo cấu trúc thư mục theo lớp để đọc nhãn | 2 thư mục mỗi tập |
| 4 | Đọc ảnh **xám** | `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` | Hình dạng bàn tay không cần màu; giảm 3 kênh → 1 | Ma trận H×W |
| 5 | **Resize** về hình vuông IMG×IMG | `cv2.resize(img, (IMG, IMG))` | Mọi ảnh phải có cùng số đặc trưng | IMG ∈ (32, 64, 128) |
| 6 | **Chuẩn hoá ÷ 255** | `img / 255.0` | Đưa về [0, 1] | float trong [0, 1] |
| 7 | **Làm phẳng** thành vector | `img.flatten()` | GaussianNB nhận vector đặc trưng 1 chiều | **IMG²** chiều: 1.024 / 4.096 / 16.384 |
| 8 | (Tuỳ chọn) **PCA** | `PCA(n_components=50/100)`, `fit_transform` train, `transform` test | Giảm hàng nghìn điểm ảnh tương quan mạnh xuống vài chục thành phần chính, gần với giả định "độc lập" của Naive Bayes hơn | 50 hoặc 100 chiều |

### 1.3 🎯 Đầu vào → đầu ra của mô hình

| Thành phần | Không PCA | Có PCA |
|---|---|---|
| **Đầu vào** | IMG² giá trị độ sáng (1.024 – 16.384 số) | 50 hoặc 100 thành phần chính |
| **Mô hình** | `GaussianNB(var_smoothing)`: mỗi đặc trưng là một phân phối chuẩn riêng cho từng lớp | như trên |
| **Đầu ra** | 1 nhãn: **0 = A** (nắm tay) · **1 = Five** (xoè 5 ngón) | như trên |

**Vì sao số chiều giảm như vậy:**
- Naive Bayes cần mọi ảnh có **cùng số đặc trưng**, nên ảnh phải được đưa về cùng kích thước rồi làm phẳng.
- Với 1.308 ảnh train mà có tới 16.384 đặc trưng (IMG 128), mỗi phân phối chuẩn được ước lượng từ rất ít mẫu so với số chiều. **PCA nén xuống 50–100 chiều** giữ phần biến thiên lớn nhất và loại bớt tương quan giữa các điểm ảnh lân cận.
- Đầu ra chỉ có **2 lớp** vì bài toán là phân loại nhị phân "nắm tay" và "xoè tay". 4 lớp còn lại (B, C, Point, V) không được dùng.

## 2. Quy trình (`NativeBayes.py`)

```mermaid
flowchart TB
    S1["① Lọc ảnh lớp A và Five<br/>cân bằng số lượng · random.seed 42<br/>→ train / test · class_0 / class_1"]
    subgraph S2["② Thí nghiệm 15 cấu hình"]
        direction LR
        R["Ảnh xám → resize IMG×IMG<br/>/255 → vector IMG² chiều"] --> P["PCA 50 / 100<br/>tuỳ chọn · fit trên train"] --> NB["🧠 GaussianNB<br/>var_smoothing"] --> MET["Accuracy · P / R / F1<br/>TP · TN · FP · FN"]
    end
    S3["③ Lưu results/ket_qua_thi_nghiem.csv"]
    S4["④ Chọn cấu hình accuracy cao nhất"]
    S5["⑤ Huấn luyện lại<br/>lưới 24 ảnh dự đoán · ket_qua_du_doan.png"]
    S6["⑥ Ma trận nhầm lẫn<br/>ma_tran_nham_lan.png"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6

    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class S1 input
    class R,P,NB,MET,S4 proc
    class S3 store
    class S5,S6 out
    style S2 fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Đầu vào / cảm biến · 🟩 Vi điều khiển / bộ điều khiển · 🟨 Truyền thông · 🟪 Xử lý / AI · 🩵 Lưu trữ / Cloud · 🟥 Đầu ra / cơ cấu chấp hành</sub>

**Gaussian Naive Bayes** giả định mỗi đặc trưng (mỗi điểm ảnh hoặc mỗi thành phần PCA) **độc lập có điều kiện** theo lớp và tuân theo phân phối chuẩn. Lớp được dự đoán là lớp có `log P(lớp) + Σ log N(xᵢ | μᵢ,lớp, σ²ᵢ,lớp)` lớn nhất. Tham số `var_smoothing` cộng thêm một phần của phương sai lớn nhất vào mọi phương sai để tránh chia cho 0.

## 3. Kết quả (`results/ket_qua_thi_nghiem.csv`)

| Cấu hình | Accuracy | F1 (A) | F1 (Five) |
|---|---|---|---|
| IMG 32 / 64 / 128, var 1e-9 / 1e-6 / 1e-3, **không PCA** (9 cấu hình) | **52.06 %** (giống hệt nhau) | 0.571 | 0.456 |
| IMG 64, PCA 50 | 47.94 % | 0.471 | 0.487 |
| IMG 64, PCA 100 | 48.45 % | 0.462 | 0.505 |
| IMG 128, PCA 50 | 46.39 % | 0.447 | 0.480 |
| IMG 128, PCA 100 | 50.52 % | 0.478 | 0.529 |
| IMG 128, var 1e-6, PCA 100 | 49.48 % | 0.462 | 0.524 |

Cấu hình "tốt nhất" (IMG 32, không PCA) có ma trận nhầm lẫn như sau: A đúng 62, A→Five 35, Five→A 58, Five đúng 39.

**Kết luận thẳng thắn:** độ chính xác chỉ khoảng **50 %**, tức **ngang mức đoán ngẫu nhiên** với 2 lớp cân bằng. Naive Bayes trên điểm ảnh thô **không học được** sự khác biệt giữa hai cử chỉ trên bộ dữ liệu này, nhất là khi tập test có nhiều ảnh nền phức tạp. Đây là kết quả thực nghiệm có giá trị: nó cho thấy giới hạn của mô hình đơn giản (xem mục 5).

## 4. Cài đặt và chạy

```bash
pip install -r requirements.txt
# sửa DATA_DIR, CSV_OUTPUT và 2 đường dẫn ảnh trong NativeBayes.py thành thư mục dữ liệu của bạn
python NativeBayes.py
```

## 5. Ưu điểm
- Có **thực nghiệm có hệ thống**: quét 15 tổ hợp tham số, lưu đầy đủ chỉ số (accuracy, precision, recall, F1 từng lớp, TP/TN/FP/FN) ra CSV để so sánh và tái lập (`random.seed(42)`).
- **Cân bằng lớp** trước khi huấn luyện, nên accuracy không bị lệch về lớp đông hơn.
- PCA được **fit chỉ trên tập train**, rồi biến đổi tập test, nên không rò rỉ dữ liệu.
- Naive Bayes rất nhanh và nhẹ, là mốc so sánh (baseline) tốt. Có trực quan hoá ảnh dự đoán và ma trận nhầm lẫn.

## 6. Nhược điểm / hạn chế
1. **Độ chính xác ≈ 50 %**, mô hình gần như không phân biệt được hai cử chỉ.
2. **Đặc trưng là điểm ảnh thô**: nhạy với vị trí tay, tỷ lệ, ánh sáng và nền. Giả định "các điểm ảnh độc lập" của Naive Bayes sai hoàn toàn với ảnh, vì các điểm lân cận tương quan rất mạnh.
3. 9 cấu hình không dùng PCA cho **kết quả giống hệt nhau đến từng ảnh**, bất kể kích thước ảnh và `var_smoothing`. Đây là dấu hiệu mô hình bị chi phối bởi một yếu tố thô như độ sáng/nền chung, chứ không phải hình dạng bàn tay. Chương trình chưa phân tích nguyên nhân.
4. **Lệch miền dữ liệu (domain shift)**: tập test có 42 % ảnh nền phức tạp (`complex`), khác với điều kiện ảnh train.
5. **Chọn cấu hình tốt nhất dựa trên tập test** (không có tập validation), nên con số "tốt nhất" bị lạc quan.
6. **Hình `ket_qua_du_doan.png` gây hiểu lầm**: chương trình nạp toàn bộ ảnh lớp 0 trước, nên 24 ảnh đầu đều là lớp A. Hình không hề có mẫu nào của lớp Five.
7. Trên hình ma trận nhầm lẫn, ô có giá trị 35 được tô chữ trắng trên nền nhạt nên khó đọc (ngưỡng đổi màu chữ là `max/2`).
8. Đường dẫn tuyệt đối `C:\code.python\...`. Bước 1 **chép thêm một bản ảnh** vào `class_0/` và `class_1/`, làm tốn dung lượng. Dữ liệu bị nạp lại từ đĩa ở mỗi cấu hình, nên chạy chậm.
9. **Resize thẳng về hình vuông** (`cv2.resize(img, (IMG, IMG))`) mà không giữ tỷ lệ khung, nên bàn tay bị **kéo méo** khác nhau giữa các ảnh. Kết hợp với việc không cắt vùng bàn tay, vị trí và kích thước tay thay đổi trực tiếp giá trị từng điểm ảnh.
10. **Chỉ chuẩn hoá ÷ 255**, không cân bằng độ sáng hay trừ nền. Ảnh nền `complex` và `uniform` có độ sáng trung bình rất khác nhau, nên đặc trưng điểm ảnh phản ánh **nền và ánh sáng** nhiều hơn hình dạng bàn tay. Điều này góp phần làm 9 cấu hình không PCA cho kết quả giống hệt nhau (mục 3).

## 7. Hướng khắc phục & tối ưu
- **Đặc trưng tốt hơn**:
  - **HOG** (Histogram of Oriented Gradients), Dense SIFT + Bag of Visual Words, LBP, hoặc mô men Hu trên mặt nạ bàn tay;
  - kết hợp **tách nền / phân đoạn da** (YCrCb, Otsu), cắt theo hộp bao quanh bàn tay trước khi resize;
  - đặc trưng hình học từ **MediaPipe Hands** (21 điểm mốc) cho độ chính xác rất cao và không phụ thuộc nền.
- **Mô hình mạnh hơn**: SVM (RBF) hoặc KNN trên HOG; CNN nhỏ hoặc transfer learning (MobileNetV2) với tăng cường dữ liệu (xoay, lật, đổi độ sáng).
- Chia **train/validation/test**, chọn tham số bằng `GridSearchCV` + `StratifiedKFold`. Báo cáo riêng kết quả trên test nền `uniform` và `complex`.
- Sửa phần hiển thị: xáo trộn hoặc lấy mẫu đều cả 2 lớp, tô màu đúng/sai, sửa ngưỡng màu chữ trên ma trận nhầm lẫn.
- Dùng đường dẫn tương đối hoặc `argparse`. Đọc ảnh và resize một lần rồi cache (`np.save`). Không chép trùng ảnh mà dùng danh sách đường dẫn.

## 🔐 Lỗ hổng còn tồn tại & hướng khắc phục (dành cho người tải về sử dụng)

> Đánh giá tĩnh mã nguồn ngày 13/12/2026. Dự án phục vụ **học tập**, chưa được kiểm thử bảo mật để dùng trong môi trường thật. Nếu tải về sử dụng, hãy đọc bảng dưới và khắc phục các mục 🔴 trước khi triển khai.

| # | Lỗ hổng | Vị trí | Mức | Rủi ro | Cách khắc phục |
|:-:|---|---|:-:|---|---|
| 1 | Đường dẫn tuyệt đối viết cứng (`C:\…`) | `NativeBayes.py` (`DATA_DIR`, `CSV_OUTPUT`, `img_output`, `cm_output`) | 🟡 Thấp | Chạy trên máy khác sẽ lỗi, hoặc ghi/ghi đè file vào thư mục ngoài ý muốn nếu thư mục đó tồn tại | Đổi sang đường dẫn tương đối theo thư mục dự án (`pathlib.Path(__file__).parent`) hoặc tham số dòng lệnh |
| 2 | Nạp toàn bộ ảnh của bộ dữ liệu vào RAM | `NativeBayes.py` | 🟡 Thấp | Bộ dữ liệu lớn có thể làm tràn RAM, máy treo (code đã bỏ qua ảnh đọc lỗi) | Giới hạn số ảnh mỗi lớp hoặc trích đặc trưng theo lô |
| 3 | Thư viện không ghim phiên bản | `requirements.txt` | 🟡 Thấp | Cài vào thời điểm khác có thể kéo bản mới không tương thích hoặc bản đã bị lỗi bảo mật | Tạo môi trường ảo (`python -m venv .venv`), cài rồi `pip freeze > requirements.lock`; kiểm tra bằng `pip-audit` |

### ✅ Checklist trước khi chạy

- [ ] Sửa `DATA_DIR` trỏ tới bộ dữ liệu của bạn.
- [ ] Dùng môi trường ảo và ghim phiên bản thư viện.

---
*Bài tập Xử lý ảnh số – Thị giác máy tính · Python, OpenCV, scikit-learn (GaussianNB, PCA), matplotlib.*
