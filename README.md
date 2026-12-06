# OralScan AI — Oral Pattern Recognition

**Môn học:** Phân tích và nhận dạng mẫu  
**Đề tài:** Nhận dạng bệnh lý và tình trạng răng miệng từ ảnh RGB bằng học sâu.
**Phiên bản:** V2 — Group-based Dataset & ResNet50 Deployment

OralScan AI là nguyên mẫu học thuật phân loại ảnh răng miệng thành sáu lớp. Đồ án kết hợp nghiên cứu chất lượng dữ liệu, so sánh ba mô hình học sâu trên hai phiên bản dataset và triển khai mô hình được chọn qua REST API và giao diện web.

**Mô hình triển khai: ResNet50 V2** — Validation Macro F1: **92,55%**; Test Accuracy: **96,18%**; Test Macro F1: **91,22%** trên 523 ảnh Test nội bộ.

> **Giới hạn sử dụng:** Không phải công cụ chẩn đoán y khoa. Hệ thống chỉ phân loại đơn nhãn vào sáu lớp đã học, không có lớp khỏe mạnh hoặc không xác định. Điểm Softmax chưa được hiệu chuẩn và không phải xác suất mắc bệnh.

## 1. Kiến trúc hệ thống

| Thành phần | Công nghệ | Chức năng |
| --- | --- | --- |
| Project 1 — Backend | FastAPI, PyTorch | Kiểm tra ảnh, xác thực checkpoint và metadata, tiền xử lý, inference và trả JSON. |
| Project 2 — Frontend | Streamlit, Requests | OralScan AI: tải ảnh, xem trước ảnh, gửi request, hiển thị kết quả và xử lý lỗi kết nối. |
| Project 3 — Research & Experiments | Jupyter, PyTorch, torchvision, timm, ImageHash, scikit-learn | Chuẩn bị dataset, kiểm tra nguy cơ rò rỉ, huấn luyện, đánh giá, so sánh và xuất mô hình. |

```mermaid
flowchart LR
    A[Ảnh đầu vào] --> B[OralScan AI]
    B -->|POST /predict| C[FastAPI]
    C --> D[Kiểm tra và tiền xử lý ảnh]
    D --> E[ResNet50 V2]
    E --> F[Softmax và xếp hạng]
    F -->|JSON| B
    B --> G[Kết quả nhận dạng]
```

Frontend không trực tiếp tải trọng số hoặc chạy PyTorch; mô hình được khởi tạo một lần khi Backend khởi động.

## 2. Pipeline nghiên cứu

```mermaid
flowchart TD
    A[Raw dataset: 5563 ảnh] --> B[Kiểm tra và loại trùng chính xác]
    B --> C[Dataset V1: 3506 ảnh]
    C --> D[Huấn luyện và đánh giá 3 mô hình V1]
    C --> E[Dataset quality audit]
    E --> F[pHash, dHash, Hamming distance]
    F --> G[Union-Find và group-based split]
    G --> H[Dataset V2: 3499 ảnh]
    H --> I[Huấn luyện lại 3 mô hình]
    D --> J[So sánh V1 và V2]
    I --> J
    I --> K[Chọn theo Validation Macro F1]
    K --> L[ResNet50 V2]
    L --> M[FastAPI và Streamlit]
    M --> N[Kiểm thử hệ thống]
```

## 3. Cấu trúc repository

```text
ORAL_PATTERN_PRJ/
├── .streamlit/
│   └── config.toml
├── Project1_Backend/
│   ├── main.py
│   ├── inference.py
│   └── models/
│       ├── selected_model.pth              # Chuẩn bị riêng
│       └── selected_model_metadata.json
├── Project2_Frontend/
│   └── app.py
├── Project3_Notebooks/
│   ├── data/
│   │   ├── raw/                           # Chuẩn bị riêng
│   │   └── processed/
│   │       ├── manifest.csv               # V1
│   │       ├── manifest_v2.csv
│   │       └── duplicate_groups_v2.csv
│   ├── notebooks/                         # Notebook 01–08
│   ├── src/
│   │   ├── data_pipeline.py
│   │   ├── modeling.py
│   │   └── training.py
│   ├── models/                            # Trọng số V1 và v2/ (lưu riêng)
│   ├── results/
│   │   ├── dataset_quality_audit/
│   │   ├── dataset_v2_preparation/
│   │   └── v2/                            # Kết quả V2; V1 giữ riêng theo tên mô hình
│   └── final_model_v2/
│       ├── selected_model.pth              # Chuẩn bị riêng
│       └── selected_model_metadata.json
├── tests/
│   └── test_project.py
├── docs/
├── experiment_summary.json
├── experiment_summary.md
├── export_manifest.json
├── requirements.txt
├── requirements-tested.txt
├── .gitignore
└── README.md
```

Cây thư mục mô tả các thành phần chính, không liệt kê mọi file kết quả. Dataset gốc, trọng số, bản sao lưu local và gói ZIP không đưa lên Git. Giữ nguyên cấu trúc tương đối giữa ba Project vì Backend dùng chung `modeling.py`.

## 4. Dataset và phương pháp xử lý

- Nguồn: [Oral Diseases — Kaggle](https://www.kaggle.com/datasets/salmansajid05/oral-diseases).
- Notebook tham khảo: [Oral Detection — CrossViT Transformer](https://www.kaggle.com/code/priyanshumalaviya228/oral-detection-crossvit-transformer).
- Chọn các nhánh dữ liệu original, không sử dụng nhánh Object Detection hoặc thư mục augmented có sẵn. Chưa xác minh độc lập rằng mọi ảnh original đều chưa được biến đổi trước đó.

### 4.1. Dataset V1

Kiểm tra khả năng giải mã, hiệu chỉnh EXIF, chuyển RGB và tính SHA-256 từ kích thước cùng nội dung pixel. Loại toàn bộ nhóm trùng chính xác khác nhãn, sau đó giữ một đại diện cho mỗi nhóm trùng cùng nhãn còn lại. Chia dữ liệu theo lớp với tỷ lệ gần 70/15/15, seed 42.

| Thống kê | Số lượng |
| --- | ---: |
| Ảnh ban đầu | 5.563 |
| Ảnh không giải mã được | 0 |
| Nhóm trùng chính xác có nhãn xung đột | 392 |
| Ảnh thuộc nhóm xung đột bị loại | 1.510 |
| Ảnh trùng cùng nhãn bị loại thêm | 547 |
| Tổng ảnh bị loại khỏi manifest | 2.057 |
| Dataset V1 | 3.506 |

### 4.2. Kiểm tra chất lượng dữ liệu

Notebook 06 sử dụng pHash và dHash 64 bit cùng Hamming distance để sàng lọc ảnh gần trùng. Tổng cộng 6.144.265 cặp ảnh được kiểm tra. Điều kiện ứng viên rộng là pHash distance ≤ 8 **hoặc** dHash distance ≤ 8; phát hiện 4.259 cặp ứng viên, trong đó 2.056 cặp nằm khác split.

Notebook 07 tiếp tục rà soát các ứng viên, có hỗ trợ AI trong kiểm tra trực quan; tổng cộng 66 cặp được rà soát (62 xác nhận trùng/gần trùng, 4 false positives). Kết quả rà soát không phải xác nhận độc lập của chuyên gia lâm sàng.

### 4.3. Dataset V2 — Group-based splitting

1. Chọn điều kiện gom nhóm: cả pHash distance và dHash distance ≤ 8.
2. Xây dựng đồ thị ảnh gần trùng, dùng Union-Find để xác định các thành phần liên thông.
3. Loại một nhóm xung đột nhãn gồm 7 ảnh khỏi manifest V2; giữ nguyên dữ liệu gốc và manifest V1.
4. Chia tập theo nhóm kết hợp phân tầng theo lớp, seed 42; các ảnh cùng nhóm không được phân bổ vào nhiều split.
5. Lưu `manifest_v2.csv` và `duplicate_groups_v2.csv` để dùng chung cho ba thực nghiệm V2.

| Lớp | Tên tiếng Việt | Raw | V1 tổng | V2 Train | V2 Val | V2 Test | V2 tổng |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| calculus | Cao răng | 1.296 | 448 | 310 | 67 | 66 | 443 |
| caries | Sâu răng | 219 | 191 | 134 | 29 | 28 | 191 |
| gingivitis | Viêm nướu | 2.349 | 1.236 | 865 | 186 | 185 | 1.236 |
| hypodontia | Thiếu răng bẩm sinh | 1.251 | 1.215 | 851 | 182 | 182 | 1.215 |
| toothDiscoloration | Đổi màu răng | 183 | 173 | 120 | 25 | 26 | 171 |
| ulcers | Loét miệng | 265 | 243 | 170 | 37 | 36 | 243 |
| **Tổng** | | **5.563** | **3.506** | **2.450** | **526** | **523** | **3.499** |

| Độ đo kiểm tra | V1 | V2 |
| --- | ---: | ---: |
| Train / Validation / Test | 2454 / 526 / 526 | 2450 / 526 / 523 |
| Cross-split candidates (điều kiện OR, trên tập ảnh giữ lại) | 2.056 | 578 |
| Cross-split candidates theo điều kiện gom nhóm AND (trên tập giữ lại) | 1.325 | 0 |
| Tỷ lệ ảnh Test có ứng viên gần trùng ở split khác, loại false positives đã biết | 56,84% | 21,03% |
| Số nhóm V2 giao nhau giữa các split | — | 0 |

V2 có 2.218 nhóm và giảm 71,89% số cặp ứng viên cross-split theo điều kiện OR. Sau khi bỏ các false positives đã biết, còn 574 cặp cross-split chưa xác minh. Không được diễn giải các ứng viên này là số cặp rò rỉ đã xác nhận, cũng không được kết luận dataset hoàn toàn độc lập hoặc không còn rò rỉ.

### 4.4. Tiền xử lý ảnh

```text
EXIF correction → RGB → Resize(256) → CenterCrop(224)
→ ToTensor → ImageNet Normalize → Tensor 3 × 224 × 224
```

Mean `[0.485, 0.456, 0.406]`, standard deviation `[0.229, 0.224, 0.225]`. Pipeline xác định dùng chung cho train, validation, test và inference. Không bổ sung augmentation ngẫu nhiên trong V2.

## 5. Phương pháp thực nghiệm

| Mô hình | Chiến lược | Số tham số |
| --- | --- | ---: |
| Custom CNN | Huấn luyện từ đầu: 4 khối Conv–BN–ReLU–MaxPool, Adaptive Average Pooling, Dropout 0,3, Linear 6 | 390.438 |
| ResNet50 | Pretrained weights, thay classification head, fine-tune toàn bộ | 23.520.326 |
| CrossViT (`crossvit_9_240`) | Pretrained weights từ timm, fine-tune toàn bộ | 8.169.612 |

Cấu hình chung V1 và V2:

| Thông số | Giá trị |
| --- | --- |
| Epochs | 10 |
| Batch size | 16 |
| Learning rate | 1e-4 |
| Seed | 42 |
| Optimizer | AdamW, weight decay 1e-4 |
| Loss | CrossEntropyLoss, không trọng số lớp |
| Scheduler | ReduceLROnPlateau, mode=max, patience=2, factor=0,5 |
| Early stopping | Không |
| Checkpoint/model selection | Validation Macro F1 cao nhất |

Custom CNN không dùng pretrained weights; hai mô hình còn lại có dùng. Kết quả so sánh phản ánh cả kiến trúc và chiến lược huấn luyện, không cô lập riêng ảnh hưởng kiến trúc. Cấu hình huấn luyện được giữ nhất quán giữa V1 và V2; không khẳng định môi trường phần cứng/thư viện giống hệt nhau.

## 6. Kết quả thực nghiệm

### 6.1. Baseline V1

| Mô hình | Best epoch | Val Macro F1 (%) | Test Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 10 | 46,71 | 71,67 | 54,83 | 48,08 | 49,13 |
| **ResNet50** | **8** | **92,53** | **96,39** | **96,02** | **92,39** | **94,05** |
| CrossViT | 4 | 91,83 | 94,30 | 91,47 | 87,11 | 89,06 |

### 6.2. Baseline V2

| Mô hình | Best epoch | Val Macro F1 (%) | Test Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 10 | 48,66 | 71,89 | 67,89 | 52,28 | 52,75 |
| **ResNet50** | **9** | **92,55** | **96,18** | **93,87** | **89,51** | **91,22** |
| CrossViT | 9 | 89,71 | 92,54 | 88,75 | 84,44 | 85,91 |

| Mô hình | Thay đổi Accuracy (điểm %) | Thay đổi Macro F1 (điểm %) | Thời gian V2 (giây) |
| --- | ---: | ---: | ---: |
| Custom CNN | +0,22 | +3,62 | 219,38 |
| ResNet50 | −0,21 | −2,83 | 463,82 |
| CrossViT | −1,75 | −3,15 | 314,17 |

Thời gian bao gồm huấn luyện, validation, lưu checkpoint và đánh giá cuối, không phải độ trễ inference. Hai tập Test V1/V2 chỉ có 76 ảnh chung (526 và 523 ảnh tương ứng). Các chênh lệch là so sánh mô tả, không phải phép đo nhân quả của data leakage hoặc so sánh trên cùng tập Test.

### 6.3. Mô hình cuối cùng — ResNet50 V2

ResNet50 được chọn theo Validation Macro F1 92,5469%, cao hơn CrossViT 2,8324 điểm phần trăm. Best checkpoint ở epoch 9. Test metrics không được dùng cho quyết định lựa chọn. Kết quả Test: 503/523 ảnh đúng, 20 ảnh sai.

| Lớp | Precision (%) | Recall (%) | F1 (%) | Support |
| --- | ---: | ---: | ---: | ---: |
| Calculus | 92,96 | 100,00 | 96,35 | 66 |
| Caries | 85,00 | 60,71 | 70,83 | 28 |
| Gingivitis | 98,38 | 98,38 | 98,38 | 185 |
| Hypodontia | 96,81 | 100,00 | 98,38 | 182 |
| Tooth Discoloration | 95,45 | 80,77 | 87,50 | 26 |
| Ulcers | 94,59 | 97,22 | 95,89 | 36 |

Caries là lớp yếu nhất về recall (17/28 ảnh đúng). Kết quả chi tiết, confusion matrices, learning curves, test predictions và bảng so sánh nằm trong `Project3_Notebooks/results/` và `Project3_Notebooks/results/v2/`.

## 7. Cài đặt và chuẩn bị mô hình

### 7.1. Môi trường

Môi trường đã kiểm thử local: Windows, Python 3.13.5, PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu, timm 1.0.25, FastAPI 0.143.0 và Streamlit 1.65.0. Huấn luyện V2 thực hiện trên Google Colab với Tesla T4. Môi trường Colab chi tiết được lưu trong `results/v2/environment.json`.

```powershell
git clone https://github.com/bibo0610/ORAL_PATTERN_PRJ.git
cd ORAL_PATTERN_PRJ
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

`requirements-tested.txt` ghi nhận phiên bản trực tiếp đã kiểm thử, không phải lock file đầy đủ. Có thể dùng nó thay cho `requirements.txt` khi cần bám sát phiên bản local. Chọn cặp torch/torchvision phù hợp CPU hoặc CUDA theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/). Không cần GPU cho inference.

### 7.2. Checkpoint triển khai

Nếu chỉ chạy ứng dụng, không cần tải dataset hay huấn luyện lại. Cần lấy gói `ORAL_PATTERN_V2_EXPORT.zip` từ bản sao lưu riêng của đồ án (chưa có đường dẫn tải công khai được xác nhận), giải nén vào thư mục riêng và lấy hai file từ `Project3_Notebooks/final_model_v2/`:

- `selected_model.pth` (~90,03 MiB)
- `selected_model_metadata.json`

Đặt cả hai vào `Project1_Backend/models/`. Metadata có thể đã có trong repository; dùng bản khớp với checkpoint V2. Không thay bằng checkpoint V1 hoặc gọi `export_best()` của baseline V1 để triển khai V2.

Kiểm tra SHA-256 tại thư mục gốc:

```powershell
(Get-FileHash .\Project1_Backend\models\selected_model.pth -Algorithm SHA256).Hash
```

Giá trị checkpoint V2 chính thức:

```text
f0e01e792a06417d3540ffa03ea6cebe571cd29425d6250d39116bb67585fcaf
```

Gói ZIP ban đầu gồm 58 file (57 file được liệt kê trong export manifest và chính manifest), dung lượng 200,49 MiB; SHA-256:

```text
d41cc332dcdb17186aaad59d4837e58459e056aa3e3ea2c12c5af5586d46300a
```

Backend mặc định yêu cầu metadata V2, kiểm tra hash checkpoint, kiến trúc, thứ tự lớp và fingerprint dataset. `ORAL_MODEL_PATH` cho phép kiểm thử với checkpoint tùy chỉnh; nếu không có metadata tương ứng thì phiên bản được ghi nhận là `unknown`. Chỉ tải checkpoint từ nguồn đáng tin cậy.

## 8. Chạy ứng dụng

Mở hai terminal tại thư mục gốc repository, kích hoạt cùng môi trường Python.

**Terminal 1 — FastAPI**

```powershell
Remove-Item Env:ORAL_MODEL_PATH -ErrorAction SilentlyContinue
python -m uvicorn main:app --app-dir Project1_Backend --host 127.0.0.1 --port 8000
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>
- Model information: <http://127.0.0.1:8000/model-info>

Chờ Backend khởi động hoàn tất và giữ terminal đang chạy.

**Terminal 2 — OralScan AI**

```powershell
python -m streamlit run .\Project2_Frontend\app.py --server.port 8501
```

Truy cập <http://localhost:8501>. Tải ảnh và nhấn **Phân tích hình ảnh**. Giao diện hiển thị nhóm dự đoán, điểm Softmax và phân bố điểm sáu lớp; các chỉ số thực nghiệm chi tiết được giữ ở API và tài liệu thay vì hiển thị trên màn hình chính. Có thể đổi địa chỉ Backend bằng `ORAL_API_URL`.

## 9. REST API (v2.0.0)

| Method | Endpoint | Chức năng |
| --- | --- | --- |
| GET | `/health` | Trạng thái, phiên bản model/dataset, metadata verification và thiết bị |
| GET | `/classes` | Class ID, nhãn và tên tiếng Việt |
| GET | `/model-info` | Fingerprints, số tham số, tiêu chí lựa chọn và số liệu đánh giá đã lưu |
| POST | `/predict` | Nhận ảnh multipart/form-data (`file`) và trả JSON |

Ảnh hỗ trợ JPEG, PNG, WEBP; giới hạn 10 MiB và 25 megapixel. HTTP 400: ảnh không hợp lệ; 413: vượt giới hạn file/pixel khi mở được ảnh; 415: định dạng không hỗ trợ; 422: thiếu trường bắt buộc hoặc request không hợp lệ.

Ví dụ gọi API từ PowerShell:

```powershell
curl.exe -F "file=@D:\path\to\image.jpg" http://127.0.0.1:8000/predict
```

Response gồm `model`, `model_source`, `model_version`, `dataset_version`, `prediction`, `scores`, `disclaimer`. Mỗi mục điểm có `class_id`, `label`, `label_vi`, `score`. Sáu điểm được sắp xếp giảm dần và tổng xấp xỉ 1. Một lần kiểm thử ảnh Calculus V2 cho điểm Softmax 99,3749%; đây chỉ là ví dụ kiểm thử chức năng, không phải độ chính xác lâm sàng.

## 10. Notebook và khả năng tái lập

| Notebook | Nội dung |
| --- | --- |
| `01_data_preparation.ipynb` | Kiểm tra, EDA, làm sạch và chia V1 |
| `02_custom_cnn.ipynb` | Custom CNN V1 |
| `03_resnet50.ipynb` | ResNet50 V1 |
| `04_crossvit.ipynb` | CrossViT V1 |
| `05_model_evaluation.ipynb` | So sánh và lựa chọn baseline V1 |
| `06_dataset_quality_audit.ipynb` | Kiểm tra ảnh gần trùng và nguy cơ leakage |
| `07_group_based_dataset_split.ipynb` | Gom nhóm, chia tập và đóng băng V2 |
| `08_baseline_retraining_v2.ipynb` | Huấn luyện lại, đánh giá, lựa chọn và export V2 |

Để tái lập, tải dữ liệu Kaggle, chuẩn bị đúng các ảnh đã lựa chọn trong `Project3_Notebooks/data/raw/` theo đường dẫn tương đối của manifest. Không dùng các nhánh augmented hoặc Object Detection. Kiểm tra file ảnh thực tế và fingerprint trước khi chạy. Dùng GPU Colab cho huấn luyện chính thức; điều chỉnh đường dẫn Drive theo môi trường. Notebook 08 dùng workspace thực nghiệm riêng để giữ nguyên V1. Không chạy đè kết quả hoặc checkpoint chính thức.

Fingerprint SHA-256 của các file đóng băng:

```text
manifest.csv
b5fcbd28a69ae17f6c54d127bbe9fcf48a569e487a923fbca5eef9eee30d1616

manifest_v2.csv
6a230fe5f382bc36e25e7d0cc55a8190085fb1ac7461ba313aa4cd7d5d808efd

duplicate_groups_v2.csv
ef2cc3e76994b4ac0d03387ad48416c1c044f80d6cfac0cc9749801c77d92b2c
```

Hash manifest xác nhận nội dung file CSV chứ không tự xác nhận tất cả ảnh trên đĩa. Giữ nguyên byte và kiểu xuống dòng của CSV khi sao chép; việc tự động đổi LF/CRLF có thể làm sai fingerprint.

Notebook 06–07 đã loại output hình ảnh nhúng để giảm dung lượng; mã nguồn, Markdown và bản đầy đủ được lưu riêng. Các file kết quả thực nghiệm không bị thay đổi bởi thao tác này.

## 11. Kiểm thử hệ thống

Sau khi chuẩn bị checkpoint và metadata V2 cùng các manifest, chạy:

```powershell
python -m pytest .\tests\test_project.py -v --durations=13
```

Kết quả ghi nhận trong môi trường phát triển: **13/13 automated tests PASS**, **8/8 manual end-to-end tests PASS** theo kiểm thử của nhóm phát triển.

| Test | Nội dung |
| --- | --- |
| TC01 | API integration với Custom CNN tổng hợp, HTTP 400/413/422 |
| TC02 | Dataset layout, exact duplicate removal, split |
| TC03 | Training/evaluation trên dataset tổng hợp |
| TC04 | Từ chối cấu trúc dataset sai |
| TC05 | Checkpoint ResNet50 V2, metadata, endpoints và consistency |
| TC06 | Từ chối BMP (HTTP 415) |
| TC07 | Loại ảnh trùng chính xác khác nhãn |
| TC08 | Model selection theo validation và export checkpoint |
| TC09 | Từ chối checkpoint hash mismatch |
| TC10 | Từ chối metadata thiếu hoặc không nhất quán |
| TC11 | Fingerprint Dataset V2, phân bố và group disjointness |
| TC12 | Custom checkpoint không bị gắn nhầm V2 |
| TC13 | Từ chối ảnh vượt 25 megapixel |

TC05 yêu cầu checkpoint V2 thật và metadata; TC11 yêu cầu hai CSV V2 đóng băng. Các test tổng hợp không dùng để đánh giá độ chính xác mô hình. Test metadata kiểm tra số liệu đã lưu, không tái chạy toàn bộ tập Test.

Kiểm thử thủ công: kết nối Backend, upload/phân loại, đổi ảnh, xóa ảnh, phân loại ảnh mới, Backend offline, recovery, đối chiếu API–Frontend trên cùng ảnh. Các bài E2E không phải bộ test tự động.

## 12. Hạn chế và hướng phát triển

- V2 giảm nguy cơ rò rỉ nhưng vẫn còn ứng viên gần trùng chưa xác minh; không có patient ID để chứng minh độc lập ở cấp bệnh nhân.
- Dataset mất cân bằng, đặc biệt Caries và Tooth Discoloration; recall Caries của ResNet50 V2 chỉ 60,71%.
- Có dấu hiệu overfitting; mỗi phiên bản mới thực nghiệm với một seed và một split.
- Chưa xác minh độc lập nhãn bởi chuyên gia, chưa đánh giá dataset ngoài và chưa kiểm chứng lâm sàng.
- Mô hình đơn nhãn, không có Healthy/Unknown; Softmax chưa hiệu chuẩn.
- Hướng phát triển: xác minh near-duplicates còn lại, patient-level split khi có ID, đánh giá ngoài, augmentation chỉ trên Train, class weighting, regularization, Grad-CAM, calibration trên Validation và đo latency inference. Đây là đề xuất, không phải các thực nghiệm đã hoàn thành trong V2.

## 13. Lưu trữ và chia sẻ

Dataset gốc và trọng số được lưu riêng, không nằm trong Git. Gói export V2 bảo toàn ba checkpoint, các kết quả, metadata và bản tổng hợp. Bản notebook đầy đủ được lưu riêng để phục vụ giảng viên kiểm tra khi cần và khi quyền sử dụng cho phép.

Kiểm tra giấy phép dataset, quyền phân phối ảnh răng miệng, thông tin nhận dạng và nội dung notebook/HTML/ảnh minh chứng trước khi công khai. Việc xóa output ở commit mới không xóa nội dung đã có trong lịch sử Git.
