# ORAL PATTERN RECOGNITION

**Môn học:** Phân tích và nhận dạng mẫu  
**Đề tài:** Nhận dạng bệnh lý và tình trạng răng miệng từ ảnh RGB bằng học sâu.

## 1. Tổng quan

Đồ án xây dựng hệ thống phân loại ảnh răng miệng thành sáu lớp, thực hiện ba thực nghiệm học sâu trên cùng một tập dữ liệu đã làm sạch và triển khai mô hình được lựa chọn thông qua REST API và giao diện web.

Phiên bản Baseline V1 sử dụng **ResNet50** được lựa chọn theo Validation Macro F1-score. Mô hình đạt Test Accuracy **96,39%** và Test Macro F1-score **94,05%** trên tập Test nội bộ.

Đây là sản phẩm học thuật, không phải công cụ chẩn đoán y khoa. Hệ thống không có lớp khỏe mạnh hoặc không xác định. Điểm Softmax chưa được hiệu chuẩn và không phải xác suất mắc bệnh.

## 2. Kiến trúc hệ thống

| Thành phần | Công nghệ | Chức năng |
| --- | --- | --- |
| Project 1 — Backend | FastAPI, PyTorch | Nhận ảnh qua REST API, kiểm tra dữ liệu đầu vào, tiền xử lý, inference và trả JSON. Không có giao diện người dùng riêng. |
| Project 2 — Frontend | Streamlit, Requests | Tải ảnh, gọi REST API, hiển thị nhãn dự đoán và điểm của sáu lớp. |
| Project 3 — Model Development | Jupyter Notebook, PyTorch, torchvision, timm, scikit-learn | Chuẩn bị dữ liệu, huấn luyện, đánh giá, so sánh và xuất checkpoint. |

Luồng xử lý:

```text
Ảnh đầu vào → Streamlit → POST /predict → FastAPI
    → Tiền xử lý → ResNet50 → Softmax → JSON → Streamlit
```

Frontend chỉ gọi API, không trực tiếp tải hoặc chạy mô hình.

## 3. Cấu trúc thư mục

```text
ORAL_PATTERN_PRJ/
├── Project1_Backend/
│   ├── main.py
│   ├── inference.py
│   └── models/
│       └── selected_model.pth
├── Project2_Frontend/
│   └── app.py
├── Project3_Notebooks/
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   ├── notebooks/
│   │   ├── 01_data_preparation.ipynb
│   │   ├── 02_custom_cnn.ipynb
│   │   ├── 03_resnet50.ipynb
│   │   ├── 04_crossvit.ipynb
│   │   └── 05_model_evaluation.ipynb
│   ├── src/
│   │   ├── data_pipeline.py
│   │   ├── modeling.py
│   │   └── training.py
│   ├── models/
│   │   ├── custom_cnn.pth
│   │   ├── resnet50.pth
│   │   └── crossvit_9_240.pth
│   └── results/
├── tests/
│   └── test_project.py
├── docs/
├── .gitignore
├── requirements.txt
└── README.md
```

Đây là cấu trúc đầy đủ trên máy thực nghiệm. Dataset gốc và checkpoint được loại khỏi Git bằng `.gitignore`, cần chuẩn bị riêng sau khi clone repository. Backend dùng chung định nghĩa mô hình và tiền xử lý trong `Project3_Notebooks/src/modeling.py`, vì vậy cần giữ nguyên cấu trúc tương đối giữa các Project.

## 4. Dataset

- Nguồn dữ liệu: [Oral Diseases — Kaggle](https://www.kaggle.com/datasets/salmansajid05/oral-diseases).
- Notebook tham khảo: [Oral Detection — CrossViT Transformer](https://www.kaggle.com/code/priyanshumalaviya228/oral-detection-crossvit-transformer).
- Dữ liệu đầu vào: ảnh RGB được thu thập từ các nhánh original được lựa chọn trong dataset; không sử dụng nhánh Object Detection hoặc các thư mục augmented có sẵn.
- Chưa xác minh độc lập rằng mọi ảnh trong các nhánh original đều chưa được xử lý hoặc augmentation từ trước.

### 4.1. Làm sạch dữ liệu

1. Kiểm tra cấu trúc sáu thư mục lớp và khả năng giải mã ảnh.
2. Chuẩn hóa hướng EXIF và chuyển ảnh sang RGB.
3. Tính SHA-256 từ kích thước và nội dung pixel RGB đã giải mã.
4. Loại toàn bộ ảnh thuộc nhóm trùng nội dung chính xác nhưng khác nhãn.
5. Giữ một ảnh đại diện cho mỗi nhóm trùng nội dung cùng nhãn còn lại.
6. Chia dữ liệu theo stratified split 70/15/15 với seed 42.

| Thống kê | Số lượng |
| --- | ---: |
| Ảnh ban đầu | 5.563 |
| Ảnh không giải mã được | 0 |
| Nhóm trùng nội dung có nhãn xung đột | 392 |
| Ảnh bị loại do thuộc nhóm xung đột | 1.510 |
| Ảnh trùng cùng nhãn bị loại thêm | 547 |
| Tổng số ảnh bị loại | 2.057 |
| Ảnh còn lại | 3.506 |

### 4.2. Phân bố dữ liệu sau làm sạch

| Lớp | Tên tiếng Việt | Raw | Train | Validation | Test | Tổng sau làm sạch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| calculus | Cao răng | 1.296 | 314 | 67 | 67 | 448 |
| caries | Sâu răng | 219 | 134 | 28 | 29 | 191 |
| gingivitis | Viêm nướu | 2.349 | 865 | 186 | 185 | 1.236 |
| hypodontia | Thiếu răng bẩm sinh | 1.251 | 850 | 182 | 183 | 1.215 |
| toothDiscoloration | Đổi màu răng | 183 | 121 | 26 | 26 | 173 |
| ulcers | Loét miệng | 265 | 170 | 37 | 36 | 243 |
| **Tổng** | | **5.563** | **2.454** | **526** | **526** | **3.506** |

Ba thực nghiệm sử dụng cùng `manifest.csv`. SHA-256 của file manifest Baseline V1:

```text
b5fcbd28a69ae17f6c54d127bbe9fcf48a569e487a923fbca5eef9eee30d1616
```

Không có hash nội dung RGB chính xác bị lặp trong manifest. Điều này không loại trừ ảnh gần trùng hoặc ảnh thuộc cùng bệnh nhân giữa các tập. Hash của manifest cũng không tự xác nhận rằng các file ảnh trên đĩa chưa bị thay đổi.

### 4.3. Tiền xử lý

Pipeline dùng chung cho Train, Validation, Test và API inference:

```text
EXIF correction → RGB → Resize(256) → CenterCrop(224)
→ ToTensor → ImageNet Normalize
```

- Kích thước tensor đầu vào: `3 × 224 × 224`.
- Mean: `[0.485, 0.456, 0.406]`.
- Standard deviation: `[0.229, 0.224, 0.225]`.
- Không áp dụng Fourier, Wavelet hoặc data augmentation ngẫu nhiên trong pipeline Baseline V1.

## 5. Phương pháp thực nghiệm

### 5.1. Các mô hình

| Mô hình | Phương pháp huấn luyện | Số tham số |
| --- | --- | ---: |
| Custom CNN | Huấn luyện từ đầu; bốn khối Conv–BatchNorm–ReLU–MaxPool, Adaptive Average Pooling, Dropout 0,3 và Linear 6 lớp. | 390.438 |
| ResNet50 | Transfer learning từ pretrained weights, thay classification head và fine-tune toàn bộ mạng. | 23.520.326 |
| CrossViT (`crossvit_9_240`) | Transfer learning với timm, fine-tune toàn bộ mạng. | 8.169.612 |

### 5.2. Cấu hình chung

| Thông số | Giá trị |
| --- | --- |
| Epochs | 10 |
| Batch size | 16 |
| Learning rate ban đầu | 0,0001 |
| Random seed | 42 |
| Optimizer | AdamW |
| Weight decay | 0,0001 |
| Loss function | CrossEntropyLoss (không có trọng số lớp) |
| LR scheduler | ReduceLROnPlateau, mode=max, patience=2, factor=0,5 |
| Early stopping | Không |
| Lựa chọn checkpoint | Validation Macro F1 cao nhất |
| Chỉ số đánh giá | Accuracy, Macro Precision, Macro Recall, Macro F1, Loss |

Custom CNN không dùng pretrained weights; ResNet50 và CrossViT có dùng pretrained weights. Vì vậy, đây là so sánh ba cấu hình mô hình và chiến lược học, không phải thí nghiệm tách riêng ảnh hưởng của kiến trúc mạng.

## 6. Kết quả thực nghiệm Baseline V1

| Chỉ số | Custom CNN | ResNet50 | CrossViT |
| --- | ---: | ---: | ---: |
| Best epoch | 10 | 8 | 4 |
| Validation Macro F1 (%) | 46,71 | **92,53** | 91,83 |
| Test Accuracy (%) | 71,67 | **96,39** | 94,30 |
| Test Macro Precision (%) | 54,83 | **96,02** | 91,47 |
| Test Macro Recall (%) | 48,08 | **92,39** | 87,11 |
| Test Macro F1 (%) | 49,13 | **94,05** | 89,06 |
| Test Loss | 0,7815 | **0,1089** | 0,1793 |
| Số ảnh dự đoán đúng / 526 | 377 | **507** | 496 |
| Số ảnh dự đoán sai | 149 | **19** | 30 |
| Thời gian thực nghiệm (giây) | 225,59 | 458,77 | 316,11 |

Thời gian ghi nhận bao gồm vòng lặp huấn luyện, validation, lưu checkpoint và đánh giá cuối cùng; không phải thời gian huấn luyện thuần túy hoặc tốc độ inference. Chưa xác nhận điều kiện GPU và tài nguyên Colab giống nhau giữa mọi lần chạy.

**Mô hình được chọn: ResNet50**, dựa trên Validation Macro F1 cao nhất. Tập Test được dùng để báo cáo kết quả và phân tích hạn chế, không dùng để chọn checkpoint hoặc mô hình baseline.

Checkpoint được xuất thành `Project1_Backend/models/selected_model.pth` (khoảng 90,03 MiB), gồm `arch`, `classes`, `state_dict` và `config`.

Kết quả chi tiết nằm trong `Project3_Notebooks/results/`, gồm `history.csv`, `metrics.json`, `classification_report.txt`, `confusion_matrix.csv`, `confusion_matrix.png`, `learning_curve.png`, `test_predictions.csv` cho từng mô hình, cùng `model_comparison.csv` và `model_comparison.png`.

## 7. Cài đặt

Các lệnh sau dùng PowerShell tại thư mục gốc repository. Môi trường Windows Python 3.13.5 đã được sử dụng để chạy ứng dụng và kiểm thử. Huấn luyện chính thức được thực hiện trên Google Colab với GPU CUDA. Nên sử dụng môi trường Python riêng để tránh xung đột thư viện với các đồ án khác.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Chọn bản PyTorch và torchvision tương thích với hệ điều hành, Python và GPU nếu cần CUDA: <https://pytorch.org/get-started/locally/>. Không cần GPU để chạy ứng dụng inference trên CPU. Các khoảng phiên bản trong `requirements.txt` không phải bản khóa đầy đủ môi trường thực nghiệm.

### 7.1. Chuẩn bị dataset (chỉ cần khi tái lập thực nghiệm)

Tải và giải nén dataset từ nguồn Kaggle ở mục 4. Chép các ảnh đã lựa chọn vào `Project3_Notebooks/data/raw/`, gồm đúng sáu thư mục theo thứ tự lớp đã công bố. Dùng các nhánh `caries original data set`, `ulcer original dataset`, `tooth discoloration original dataset`; với calculus, gingivitis và hypodontia cần kiểm tra nguồn gốc nhánh dữ liệu. Không sao chép nhánh Object Detection hoặc augmented.

`data/processed/` chỉ chứa các CSV, không nhân bản ảnh. Notebook 01 không phụ thuộc `data_org` hoặc tự tải lại dataset. Khi tái lập Baseline V1, sử dụng đúng tập ảnh và manifest đã lưu. Nếu cần thay đổi dữ liệu hoặc tạo lại manifest, sao lưu bản baseline trước, xác minh hash và không trộn kết quả từ hai cách chia dữ liệu khác nhau.

### 7.2. Chuẩn bị checkpoint triển khai

Nếu chỉ chạy sản phẩm, không cần tải toàn bộ dataset hoặc huấn luyện lại ba mô hình. Lấy checkpoint đã huấn luyện từ bản sao lưu đi kèm đồ án và đặt tại:

```text
Project1_Backend/models/selected_model.pth
```

Nếu đã có cả ba checkpoint và kết quả thực nghiệm trong đúng thư mục, có thể xuất lại mô hình bằng Notebook 05 hoặc hàm `export_best()` trong `training.py` (không cần train lại).

Không có checkpoint mặc định đi kèm repository Git. Backend yêu cầu checkpoint định dạng mới hợp lệ; không sử dụng mô hình legacy hoặc fallback về đồ án cũ. Có thể chỉ định checkpoint khác bằng biến môi trường `ORAL_MODEL_PATH` nếu cần kiểm thử.

## 8. Chạy ứng dụng

### 8.1. Backend (Terminal 1)

Từ thư mục gốc:

```powershell
cd Project1_Backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

Kết quả health check khi chạy checkpoint ResNet50 Baseline V1:

```json
{
  "status": "ok",
  "model": "resnet50",
  "model_source": "new_experiment"
}
```

Khởi động lại Backend sau khi thay checkpoint.

### 8.2. Frontend (Terminal 2)

Giữ Backend đang chạy, mở terminal khác tại thư mục gốc:

```powershell
python -m streamlit run Project2_Frontend/app.py
```

Truy cập <http://localhost:8501>, tải ảnh và nhấn **Phân loại**. Có thể thay địa chỉ Backend bằng biến môi trường `ORAL_API_URL`.

## 9. REST API

| Method | Endpoint | Chức năng |
| --- | --- | --- |
| GET | `/health` | Trạng thái và thông tin mô hình đang sử dụng. |
| GET | `/classes` | Danh sách sáu lớp, class ID và tên tiếng Việt. |
| POST | `/predict` | Nhận ảnh qua multipart/form-data với trường `file` và trả về kết quả JSON. |

Định dạng được hỗ trợ: JPEG, PNG, WEBP. Giới hạn file ảnh: 10 MiB. Giới hạn độ phân giải: 25 megapixel.

| HTTP status | Ý nghĩa |
| --- | --- |
| 200 | Thành công. |
| 400 | Ảnh không hợp lệ hoặc không giải mã được. |
| 413 | Vượt giới hạn kích thước file hoặc số pixel (khi ảnh được mở và kiểm tra thành công). |
| 415 | Định dạng ảnh không được hỗ trợ. |
| 422 | Thiếu trường file bắt buộc hoặc request không hợp lệ. |

JSON từ `/predict` chứa `model`, `model_source`, `prediction`, `scores` và `disclaimer`. Mỗi mục dự đoán có `class_id`, `label`, `label_vi` và `score`; `scores` chứa sáu lớp được sắp xếp theo điểm Softmax giảm dần.

Kiểm thử chức năng bằng ảnh `(27).jpg` thuộc lớp calculus đã cho kết quả ResNet50 dự đoán `calculus` với điểm Softmax 0,8760676384 (87,61%). Swagger và Streamlit cho kết quả nhất quán. Đây là kiểm thử chức năng trên một ảnh, không phải đánh giá tổng quát hóa hoặc chẩn đoán lâm sàng.

## 10. Chạy notebook và tái lập thực nghiệm

Cài kernel và mở JupyterLab từ thư mục gốc nếu chạy local:

```powershell
python -m ipykernel install --user --name oral-pattern --display-name "Python (Oral Pattern)"
python -m jupyterlab
```

| Notebook | Nội dung |
| --- | --- |
| `01_data_preparation.ipynb` | Kiểm tra dữ liệu, EDA, làm sạch, chia tập và kiểm tra batch. |
| `02_custom_cnn.ipynb` | Huấn luyện và đánh giá Custom CNN. |
| `03_resnet50.ipynb` | Huấn luyện và đánh giá ResNet50. |
| `04_crossvit.ipynb` | Huấn luyện và đánh giá CrossViT. |
| `05_model_evaluation.ipynb` | Tổng hợp kết quả, phân tích lỗi, lựa chọn và xuất checkpoint. |

Trên Colab, bật GPU CUDA cho notebook 02–04, mount Google Drive, giải nén bản sao `Project3_Notebooks` đã chuẩn bị, cài `timm==1.0.25` và kiểm tra đường dẫn cùng manifest trước khi train. Sau mỗi thực nghiệm, sao lưu checkpoint và thư mục kết quả về Drive. Notebook 05 chỉ cần khôi phục các kết quả đã lưu, không cần huấn luyện lại.

Các đường dẫn local và Google Drive trong notebook có thể cần điều chỉnh theo môi trường chạy. `run_experiment()` ghi kết quả theo tên kiến trúc; chạy lại có thể ghi đè baseline. Hãy sao lưu checkpoint, manifest và thư mục kết quả trước khi thực hiện thí nghiệm mới.

## 11. Kiểm thử hệ thống

Tại thư mục gốc:

```powershell
python -m pytest tests -v
```

Kết quả ghi nhận: **8 passed in 13.10s** trên môi trường đã chuẩn bị checkpoint ResNet50.

| Test case | Nội dung |
| --- | --- |
| TC01 — `test_api_real_cnn` | Kiểm tra API với Custom CNN, cấu trúc điểm Softmax và lỗi HTTP 400/413/422. |
| TC02 — `test_layout_and_split` | Kiểm tra cấu trúc dữ liệu, loại ảnh trùng cùng nhãn và chia tập. |
| TC03 — `test_train_eval_export` | Kiểm tra huấn luyện/đánh giá trên dữ liệu tổng hợp và từ chối so sánh thiếu thực nghiệm. |
| TC04 — `test_reject_augmented_and_missing_classes` | Từ chối thư mục augmented và cấu trúc thiếu lớp. |
| TC05 — `test_api_selected_resnet50` | Tải checkpoint ResNet50 thực tế và kiểm tra cấu trúc kết quả inference. |
| TC06 — `test_reject_unsupported_image` | Kiểm tra HTTP 415 với ảnh BMP. |
| TC07 — `test_remove_conflicting_labels` | Loại toàn bộ ảnh trùng nội dung chính xác nhưng khác nhãn. |
| TC08 — `test_compare_and_export_best` | Kiểm tra lựa chọn theo Validation Macro F1 và sao chép checkpoint giả lập. |

TC05 sẽ bị bỏ qua nếu thiếu `selected_model.pth`. Các fixture tổng hợp và checkpoint giả lập chỉ phục vụ kiểm thử chức năng, không phải số liệu đánh giá chất lượng mô hình.

Kiểm thử thủ công đã thực hiện: nhận dạng qua Swagger và Streamlit, đối chiếu JSON, xử lý Backend mất kết nối và khôi phục hoạt động khi khởi động lại Backend.

## 12. Hạn chế và hướng phát triển

- Chưa loại trừ near-duplicate images, ảnh cùng bệnh nhân hoặc ảnh đã augmentation từ nguồn dữ liệu; chưa xác minh nhãn bởi chuyên gia nha khoa.
- Dataset mất cân bằng lớp, đặc biệt ở Caries và Tooth Discoloration. ResNet50 vẫn dự đoán sai 7/29 ảnh Caries trong tập Test.
- ResNet50 và CrossViT có dấu hiệu overfitting; mới thực nghiệm trên một seed và một cách chia tập.
- Chưa đánh giá trên bộ dữ liệu độc lập hoặc xác nhận hiệu quả lâm sàng.
- Điểm Softmax chưa hiệu chuẩn; hệ thống phân loại đơn nhãn, không có lớp khỏe mạnh hoặc ngoài phạm vi.
- Hướng nghiên cứu tiếp theo: kiểm tra ảnh gần trùng và chia tập theo nhóm nếu có thông tin phù hợp; class-weighted loss, augmentation chỉ trên Train, regularization, early stopping, Grad-CAM, temperature scaling trên Validation và đo tốc độ inference.

Các hướng trên chưa được thực nghiệm trong Baseline V1. Nếu thay đổi cách chia dữ liệu, cần xây dựng lại baseline trên cùng split mới để so sánh công bằng; không dùng tập Test hiện tại để điều chỉnh mô hình rồi coi kết quả trên chính tập đó là đánh giá độc lập.

## 13. Lưu trữ và chia sẻ

Dataset gốc và file trọng số được lưu riêng trên máy thực nghiệm hoặc Google Drive, không đưa vào Git. Giữ bản sao notebook đã chạy, manifest, checkpoint và các kết quả thực nghiệm phục vụ báo cáo. Nếu dataset lớn hơn 20 MB, cung cấp link nguồn theo yêu cầu môn học. Kiểm tra quyền sử dụng và phân phối dữ liệu, đồng thời rà soát notebook output, ảnh minh chứng và metadata trước khi công khai repository.
