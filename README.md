# Vietnamese Traffic Sign Visual Question Answering (VQA)

Hệ thống hỏi đáp về biển báo giao thông Việt Nam: người dùng cung cấp **ảnh giao thông/biển báo** và **câu hỏi bằng tiếng Việt**, hệ thống phân tích vùng biển báo, hiểu câu hỏi và sinh câu trả lời phù hợp.

> **Trạng thái:** README mô tả hướng triển khai YOLO11n + PhoBERT. Chỉ đánh dấu một thành phần là đã hoàn thành khi notebook/mã nguồn và checkpoint tương ứng đã được kiểm thử.

## 1. Mục tiêu

- Phát hiện và định vị biển báo giao thông trong ảnh.
- Hiểu câu hỏi tiếng Việt liên quan đến biển báo.
- Kết hợp thông tin hình ảnh và ngôn ngữ để dự đoán câu trả lời.
- Xây dựng nền tảng cho demo hỏi đáp ảnh biển báo.

**Đầu vào**
1. Một ảnh có thể chứa một hoặc nhiều biển báo.
2. Một câu hỏi tiếng Việt, ví dụ: “Biển báo này có ý nghĩa gì?”

**Đầu ra**
- Vùng biển báo được phát hiện (bounding box).
- Câu trả lời dự đoán cho câu hỏi.

## 2. Kiến trúc tổng quan

```text
Ảnh giao thông
     |
     v
YOLO11n - phát hiện biển báo
     |
     v
Vùng biển báo / đặc trưng hình ảnh --------+
                                           |
Câu hỏi tiếng Việt                         |
     |                                     |
     v                                     |
PhoBERT - mã hóa câu hỏi                   |
     |                                     |
     +---------- Kết hợp đặc trưng --------+
                         |
                         v
                Mô hình dự đoán câu trả lời
                         |
                         v
                  Câu trả lời tiếng Việt
```

### Vai trò các thành phần

| Thành phần | Vai trò |
|---|---|
| YOLO11n | Phát hiện vị trí và lớp biển báo trong ảnh |
| PhoBERT | Biểu diễn câu hỏi tiếng Việt thành vector ngữ nghĩa |
| Fusion / Answer head | Kết hợp thông tin hình ảnh và câu hỏi để dự đoán đáp án |
| OpenCV / Pillow | Đọc, tiền xử lý và hiển thị ảnh |
| PyTorch | Xây dựng và huấn luyện các thành phần học sâu |
| Ultralytics | Huấn luyện và suy luận YOLO |
| Transformers | Tải và sử dụng PhoBERT |

**Lưu ý:** YOLO thực hiện nhiệm vụ phát hiện đối tượng; PhoBERT xử lý ngôn ngữ. Hai thành phần không tự động tạo thành mô hình VQA nếu chưa có bước kết hợp đặc trưng và mô hình dự đoán câu trả lời.

## 3. Dữ liệu

Dự án sử dụng các nguồn dữ liệu phục vụ hai nhiệm vụ riêng:

### 3.1. Dữ liệu phát hiện biển báo

- Nguồn: bộ dữ liệu `Traffic-sign-detection-VietNam` (bộ ảnh phát hiện biển báo được sử dụng trong quá trình chuẩn bị dự án).
- Quy mô đã ghi nhận: khoảng **10.157 ảnh**.
- Nhãn: bounding box và lớp đối tượng theo định dạng YOLO.
- Mục đích: huấn luyện/đánh giá YOLO phát hiện biển báo.

### 3.2. Dữ liệu hỏi đáp VQA

- Nguồn VQA lớn: `Anakonkai/vietnamese-traffic-sign-vqa`.
- Quy mô đã ghi nhận: **2.736 ảnh** và **130.056 cặp câu hỏi–trả lời**.
  - Train: 104.146 QA / 2.193 ảnh.
  - Validation: 12.944 QA / 272 ảnh.
  - Test: 12.966 QA / 271 ảnh.
- Có 12 loại câu hỏi.
- Annotation câu hỏi–trả lời ở dạng JSONL; thông tin đối tượng/bounding box nằm trong metadata riêng (ví dụ `objects.jsonl`), có trường `original_image`.

**Lưu ý về dữ liệu:** đã ghi nhận nguy cơ ảnh/frame gần trùng giữa các tập. Cần kiểm tra trùng lặp theo ảnh gốc hoặc video trước khi chia tập và báo cáo kết quả, tránh data leakage.

### 3.3. Bộ dữ liệu nhỏ dùng thử

` t ungitachi/vietnamese-traffic-sign-vqa-dedup-1k ` (bỏ khoảng trắng khi tìm trên Hugging Face):

- 1.000 cặp QA: 800 train và 200 test.
- 359 ảnh.
- 7 loại câu hỏi.
- Được deduplicate để thuận tiện thử nghiệm và so sánh ban đầu.

## 4. Quy trình xử lý

1. Đọc ảnh đầu vào và kiểm tra kích thước/định dạng.
2. Chạy YOLO để phát hiện các biển báo.
3. Lấy vùng biển báo (crop) hoặc đặc trưng hình ảnh tương ứng.
4. Tokenize câu hỏi tiếng Việt bằng tokenizer PhoBERT.
5. Mã hóa câu hỏi bằng PhoBERT.
6. Kết hợp đặc trưng ảnh và đặc trưng câu hỏi.
7. Đưa vector kết hợp qua answer head để dự đoán câu trả lời.
8. Trả kết quả và hiển thị bounding box trên ảnh.

Nếu ảnh không phát hiện được biển báo, hệ thống cần có nhánh xử lý phù hợp (thông báo không tìm thấy biển báo hoặc yêu cầu ảnh khác).

## 5. Công nghệ

- Python
- PyTorch
- Ultralytics YOLO (YOLO11n)
- PhoBERT (`vinai/phobert-base-v2`)
- Hugging Face Transformers / Datasets
- OpenCV
- Pillow
- Google Colab và GPU NVIDIA (môi trường huấn luyện đã sử dụng Tesla T4)

Phiên bản thư viện nên được cố định theo notebook hoặc file `requirements.txt` thực tế của dự án để đảm bảo khả năng tái lập.

## 6. Cấu trúc thư mục tham khảo

Tên file có thể khác tùy notebook và phiên bản mã nguồn hiện tại.

```text
Vietnamese-Traffic-Sign-VQA/
├── README.md
├── notebooks/
│   └── VQA_YOLO_PhoBERT.ipynb
├── data/
│   ├── detection/
│   └── vqa/
├── models/
│   ├── yolo/
│   └── vqa/
├── src/
│   ├── detection/
│   ├── language/
│   ├── fusion/
│   └── inference/
├── app/
├── requirements.txt
└── .gitignore
```

Không đưa dataset dung lượng lớn, checkpoint hoặc thông tin xác thực lên Git nếu chưa cần thiết. Có thể hướng dẫn tải dữ liệu và model bằng liên kết riêng.

## 7. Cài đặt và chạy

### 7.1. Tạo môi trường

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 7.2. Cài thư viện

Nếu dự án có `requirements.txt`:

```bash
pip install -r requirements.txt
```

Các thư viện chính (chỉ dùng để tham khảo khi chưa có file requirements):

```bash
pip install torch torchvision
pip install ultralytics transformers datasets
pip install opencv-python pillow numpy
```

### 7.3. Huấn luyện và suy luận

Notebook chính dự kiến:

```text
notebooks/VQA_YOLO_PhoBERT.ipynb
```

Mở notebook trong Google Colab, chọn GPU phù hợp, cấu hình đường dẫn dữ liệu và chạy các cell theo thứ tự:

1. Kiểm tra môi trường.
2. Tải/đọc dữ liệu và kiểm tra annotation.
3. Huấn luyện hoặc tải checkpoint YOLO.
4. Tiền xử lý câu hỏi và huấn luyện PhoBERT/VQA.
5. Đánh giá trên validation/test.
6. Chạy thử với ảnh và câu hỏi mới.

Đường dẫn checkpoint và tên hàm suy luận phải được cập nhật theo mã nguồn thực tế.

## 8. Đánh giá

Nên báo cáo riêng từng nhiệm vụ:

- **Object Detection:** Precision, Recall, mAP@0.5 và mAP@0.5:0.95.
- **Question Answering:** Accuracy / Exact Match; có thể bổ sung phân tích theo loại câu hỏi.
- **End-to-end:** tỷ lệ trả lời đúng khi đầu vào là ảnh mới, không chỉ ảnh đã xuất hiện trong tập huấn luyện.

Khi đánh giá, cần:
- Dùng test set độc lập.
- Loại bỏ ảnh trùng hoặc gần trùng giữa train/validation/test.
- Ghi rõ checkpoint, cấu hình, số epoch và phiên bản dữ liệu.
- Không dùng kết quả của thử nghiệm ResNet-50 + PhoBERT trước đây làm kết quả của mô hình YOLO11n + PhoBERT hiện tại.

## 9. Demo

Một phiên demo có thể thực hiện theo trình tự:

1. Người dùng tải ảnh giao thông.
2. Người dùng nhập câu hỏi, ví dụ: “Biển báo trong ảnh là biển gì?”
3. YOLO xác định vùng biển báo.
4. PhoBERT mã hóa câu hỏi.
5. Mô hình VQA dự đoán và hiển thị câu trả lời.
6. Giao diện hiển thị ảnh cùng bounding box.

Giao diện Streamlit có thể được bổ sung sau khi hàm suy luận end-to-end hoạt động ổn định.

## 10. Hạn chế và hướng phát triển

- Cần kiểm tra độ chính xác khi ảnh có nhiều biển báo hoặc biển báo nhỏ.
- Chất lượng câu trả lời phụ thuộc vào độ đa dạng và độ sạch của dữ liệu QA.
- Cần xử lý trường hợp YOLO không phát hiện được đối tượng.
- Cần đánh giá nguy cơ data leakage từ ảnh/frame gần trùng.
- Có thể cải thiện fusion, answer head, augmentation và khả năng trả lời câu hỏi chưa gặp.

## 11. Tác giả

- Dự án học tập: Vietnamese Traffic Sign Visual Question Answering.
- Chủ đề: nhận diện và hỏi đáp về biển báo giao thông Việt Nam.
