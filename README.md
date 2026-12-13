# OralScan AI — Oral Pattern Recognition

**Môn học:** Phân tích và nhận dạng mẫu  
**Đề tài:** Phân tích và nhận dạng bệnh lý và tình trạng răng miệng từ hình ảnh bằng học sâu kết hợp AI giải thích được.  
**Phiên bản ứng dụng:** V3 (API 3.0.0)  
**Mô hình triển khai:** ResNet50 V2 — Test Accuracy 96,18%, Macro F1 91,22%.

OralScan AI phân loại ảnh răng miệng thành sáu lớp và giải thích dự đoán bằng Grad-CAM, Grad-CAM++ hoặc Occlusion Sensitivity. V3 bổ sung XAI trên mô hình và dataset V2 đã đóng băng, không huấn luyện lại.

## 1. Kiến trúc

| Thành phần | Công nghệ | Chức năng |
| --- | --- | --- |
| Project 1 — Backend | FastAPI, PyTorch | Kiểm tra ảnh, xác thực checkpoint, phân loại và giải thích theo yêu cầu |
| Project 2 — Frontend | Streamlit, Requests | Tải ảnh, xem kết quả sáu lớp, chọn phương pháp XAI, điều chỉnh overlay |
| Project 3 — Experiments | Jupyter, PyTorch, torchvision, timm, scikit-learn, SciPy | Chuẩn bị dữ liệu, huấn luyện, đánh giá và nghiên cứu XAI |

```mermaid
flowchart LR
    A[Ảnh đầu vào] --> B[Streamlit]
    B -->|POST /predict| C[FastAPI]
    C --> D[Preprocessing]
    D --> E[ResNet50 V2]
    E --> F[Softmax]
    F --> B
    B -->|POST /explain| C
    E --> G[Shared XAI module]
    G -->|Heatmap và overlay| B
```

Frontend không tải trọng số. Backend khởi tạo mô hình một lần và tuần tự hóa các lượt forward trên mô hình dùng chung để tránh xung đột hook. XAI chỉ chạy khi người dùng yêu cầu. Giao diện giải thích lớp dự đoán, còn API cho phép chỉ định target class phục vụ nghiên cứu.

## 2. Các phiên bản

| Phiên bản | Nội dung |
| --- | --- |
| V1 — Baseline | Làm sạch dữ liệu, huấn luyện và so sánh Custom CNN, ResNet50, CrossViT |
| V2 — Dataset quality | Kiểm tra near-duplicates bằng pHash/dHash, gom nhóm và chia theo nhóm, huấn luyện lại ba mô hình |
| V3 — Explainability | Ba phương pháp XAI, phân tích lỗi, confidence, faithfulness và tích hợp vào ứng dụng |

## 3. Cấu trúc repository

```text
ORAL_PATTERN_PRJ/
├── .streamlit/config.toml
├── Project1_Backend/
│   ├── main.py
│   ├── inference.py
│   ├── xai_service.py
│   ├── test_xai_api.py
│   └── models/
│       ├── selected_model.pth             # Chuẩn bị riêng
│       └── selected_model_metadata.json
├── Project2_Frontend/app.py
├── Project3_Notebooks/
│   ├── data/
│   │   ├── raw/                          # Chuẩn bị riêng
│   │   └── processed/                    # Manifest V1, V2, duplicate groups
│   ├── notebooks/                        # Notebook 01–11
│   ├── src/                              # modeling, training, data_pipeline, explainability
│   ├── models/v2/                        # Trọng số thực nghiệm, chuẩn bị riêng
│   └── results/
│       ├── v2/
│       └── v3_xai/                       # metrics, figures, logs của NB09–11
├── tests/test_project.py
├── local_backups/                        # Checkpoints XAI, hình riêng tư; không đưa lên Git
├── requirements.txt
├── requirements-tested.txt
└── README.md
```

Cây thư mục chỉ liệt kê thành phần chính. Giữ nguyên đường dẫn tương đối giữa các project vì Backend sử dụng module trong `Project3_Notebooks/src/`.

## 4. Dataset

Nguồn: [Oral Diseases — Kaggle](https://www.kaggle.com/datasets/salmansajid05/oral-diseases). Chỉ chọn nhánh original, không dùng nhánh augmented hoặc Object Detection có sẵn.

V1 loại ảnh trùng chính xác và nhóm có nhãn xung đột. V2 tiếp tục kiểm tra ảnh gần trùng bằng Hamming distance trên pHash/dHash 64 bit, gom nhóm theo điều kiện cả hai khoảng cách không vượt quá 8 bằng Union-Find, loại thêm một nhóm xung đột gồm 7 ảnh và chia theo nhóm với seed 42.

| Dataset | Tổng ảnh | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| V1 | 3.506 | 2.454 | 526 | 526 |
| V2 (dùng cả ở V3) | 3.499 | 2.450 | 526 | 523 |

| Lớp | Tên tiếng Việt | Train V2 | Val V2 | Test V2 |
| --- | --- | ---: | ---: | ---: |
| calculus | Cao răng | 310 | 67 | 66 |
| caries | Sâu răng | 134 | 29 | 28 |
| gingivitis | Viêm nướu | 865 | 186 | 185 |
| hypodontia | Thiếu răng bẩm sinh | 851 | 182 | 182 |
| toothDiscoloration | Đổi màu răng | 120 | 25 | 26 |
| ulcers | Loét miệng | 170 | 37 | 36 |

V2 có 2.218 nhóm, không có nhóm đã xác định giao nhau giữa các split. Điều này giảm nguy cơ rò rỉ nhưng không chứng minh các bệnh nhân độc lập hoặc loại bỏ toàn bộ ảnh gần trùng. Với tiêu chí ứng viên rộng hơn (pHash hoặc dHash ≤ 8), vẫn còn 574 cặp cross-split chưa xác minh sau khi loại false positives đã biết.

Tiền xử lý chung: EXIF correction → RGB → Resize(256) → CenterCrop(224) → ToTensor → ImageNet normalization. Mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`. Heatmap và overlay căn theo ảnh đã crop 224 × 224, không phải toàn bộ ảnh upload.

## 5. Kết quả phân loại

Ba mô hình được so sánh với 10 epochs, batch size 16, learning rate 1e-4, AdamW, CrossEntropyLoss và seed 42. Chọn checkpoint theo Validation Macro F1, không theo Test Accuracy.

| Mô hình | V1 Val F1 (%) | V1 Test Acc (%) | V1 Test F1 (%) | V2 Val F1 (%) | V2 Test Acc (%) | V2 Test F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 46,71 | 71,67 | 49,13 | 48,66 | 71,89 | 52,75 |
| ResNet50 | 92,53 | 96,39 | 94,05 | 92,55 | 96,18 | 91,22 |
| CrossViT | 91,83 | 94,30 | 89,06 | 89,71 | 92,54 | 85,91 |

Hai tập Test V1/V2 khác nhau, chỉ có 76 ảnh chung. Chênh lệch điểm số không phải phép đo nhân quả của việc loại leakage.

ResNet50 V2 (23.520.326 tham số, epoch 9) được chọn để triển khai. Test Accuracy 96,1759%, Macro Precision 93,8656%, Macro Recall 89,5140%, Macro F1 91,2218%; 503/523 ảnh đúng. Caries là lớp có recall thấp nhất (17/28, 60,71%). V3 không thay đổi trọng số hoặc các chỉ số phân loại này.

## 6. Nghiên cứu XAI (V3)

### Notebook 09 — XAI Methods

- Grad-CAM: trọng số trung bình gradient trên feature map cuối của ResNet50 (`layer4[-1]`, 7 × 7).
- Grad-CAM++: trọng số gradient chi tiết hơn, tính giải tích cho đầu phân loại GAP + Linear của mô hình.
- Occlusion Sensitivity: cửa sổ 32 × 32, stride 16, 169 lượt đánh giá ảnh bị che; baseline là ImageNet mean trong không gian ảnh chuẩn hóa. Độ quan trọng dựa trên mức giảm target logit.

### Notebook 10 — Error Analysis

Tái kiểm tra 523 ảnh Test và chọn 60 ảnh đúng (10 mỗi lớp) cùng toàn bộ 20 ảnh sai, thuộc 80 nhóm trùng lặp đã xác định khác nhau. Với ảnh sai, phân tích cả lớp dự đoán và lớp tham chiếu theo nhãn dataset.

| Chỉ số | Kết quả |
| --- | ---: |
| Target-class tasks | 100 |
| Attribution maps hợp lệ | 300/300 |
| Paired target comparisons | 60 |
| Masked image evaluations | 13.520 |
| Lượt đánh giá tiết kiệm nhờ tái sử dụng logits | 3.380 (20%) |
| Ảnh sai có ít nhất một reference recovery | 8/20 |
| Reference recoveries trên ảnh bị che | 73/3.380 |

Cosine similarity trung bình giữa bản đồ predicted class và reference class (20 ảnh sai): Grad-CAM 0,3545; Grad-CAM++ 0,9302; Occlusion 0,1954. Khác biệt bản đồ theo lớp không tự chứng minh faithfulness. Phân tích còn gồm confidence, calibration, class-matched comparisons và 8 case studies. Bản [nhận xét trực quan bổ sung](Project3_Notebooks/results/v3_xai/metrics/notebook10/case_study_qualitative_review_supplement.csv) đã có đủ 8 trường hợp ở mức bản nháp quan sát, chưa được chuyên gia nha khoa xác nhận. CSV gốc và export manifest của Notebook 10 được giữ nguyên để bảo toàn fingerprint dùng trong Notebook 11.

### Notebook 11 — Faithfulness Evaluation

Tái sử dụng 300 heatmap trên cùng 80 ảnh. Giao thức gồm Deletion, Insertion, Most Relevant First (MoRF), Least Relevant First (LeRF) và 5 random permutations mỗi ảnh. Chia ảnh thành 64 patch 28 × 28, xử lý 4 patch mỗi bước, dùng Gaussian blur (kernel 31, sigma 10). Giữ target class cố định; dùng target-logit AUC làm chỉ số chính và Softmax AUC bổ sung.

| Cohort | Phương pháp | Deletion gain | Insertion gain |
| --- | --- | ---: | ---: |
| Correct — Predicted | Grad-CAM | 1,6003 | 1,9045 |
| | Grad-CAM++ | 1,4698 | 1,7741 |
| | Occlusion | 1,4445 | 2,3746 |
| Incorrect — Predicted | Grad-CAM | 0,8639 | 1,4164 |
| | Grad-CAM++ | 0,6964 | 1,0287 |
| | Occlusion | 1,1592 | 1,9565 |
| Incorrect — Reference | Grad-CAM | 1,2424 | 0,9804 |
| | Grad-CAM++ | 0,9080 | 0,3445 |
| | Occlusion | 1,2694 | 1,4201 |

Gain là chênh lệch AUC so với trung bình random baseline (Deletion: random − MoRF; Insertion: MoRF − random). Gain dương là kết quả thuận lợi theo giao thức, không phải phần trăm. Notebook 11 hoàn thành 2.200 đường cong, 37.400 điểm; tái sử dụng trạng thái ảnh và logits giúp giảm còn 20.566 lượt đánh giá ảnh riêng biệt trong thực nghiệm chính (45,01% so với tính riêng từng điểm), chưa tính kiểm tra ảnh gốc và pilot bổ sung.

Occlusion có mean gain cao nhất ở 5/6 tổ hợp cohort và kiểu đánh giá. Grad-CAM là lựa chọn mặc định trên giao diện vì cân bằng giữa tốc độ và chất lượng giải thích. Kết quả này phụ thuộc baseline, patch size và mẫu thực nghiệm; không khẳng định thứ hạng tuyệt đối giữa các phương pháp. Kết quả chi tiết, bootstrap CI và kiểm định theo cặp có Holm correction nằm trong `Project3_Notebooks/results/v3_xai/metrics/notebook11/`.

## 7. Cài đặt và chuẩn bị mô hình

```powershell
git clone https://github.com/bibo0610/ORAL_PATTERN_PRJ.git
cd ORAL_PATTERN_PRJ
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Môi trường Notebook 11 đã chạy: Windows, Python 3.13.5, torch 2.9.1+cpu, torchvision 0.24.1+cpu, NumPy 2.3.3, pandas 2.3.2, SciPy 1.16.2. `requirements-tested.txt` ghi nhận phiên bản trực tiếp đã biết từ môi trường phát triển V2 và SciPy từ Notebook 11, không phải lock file đầy đủ. Cài cặp torch/torchvision phù hợp CPU hoặc CUDA theo [PyTorch](https://pytorch.org/get-started/locally/). Không cần GPU để chạy ứng dụng.

**Chỉ chạy ứng dụng:** không cần dataset, notebook hay huấn luyện lại. Lấy `selected_model.pth` và `selected_model_metadata.json` tương ứng từ bản sao lưu V2 của nhóm, đặt tại `Project1_Backend/models/`. Chưa xác nhận có đường dẫn tải công khai cho trọng số. Backend kiểm tra hash và metadata trước khi sử dụng; XAI chỉ hỗ trợ checkpoint ResNet50 V2 đã xác minh.

```powershell
(Get-FileHash .\Project1_Backend\models\selected_model.pth -Algorithm SHA256).Hash
```

SHA-256 chính thức:

```text
f0e01e792a06417d3540ffa03ea6cebe571cd29425d6250d39116bb67585fcaf
```

## 8. Chạy ứng dụng

Mở hai terminal tại repository root, cùng môi trường Python.

**Terminal 1:**

```powershell
Remove-Item Env:ORAL_MODEL_PATH -ErrorAction SilentlyContinue
python -m uvicorn main:app --app-dir Project1_Backend --host 127.0.0.1 --port 8000
```

**Terminal 2:**

```powershell
python -m streamlit run .\Project2_Frontend\app.py --server.port 8501
```

Truy cập <http://localhost:8501>, tải ảnh, nhấn **Phân tích hình ảnh**, chọn phương pháp XAI và nhấn **Tạo giải thích**. Điều chỉnh độ đậm overlay mà không chạy lại mô hình. Có thể đặt biến `ORAL_API_URL` để đổi địa chỉ Backend.

## 9. REST API (3.0.0)

Swagger UI: <http://127.0.0.1:8000/docs>.

| Method | Endpoint | Chức năng |
| --- | --- | --- |
| GET | `/health` | Trạng thái và phiên bản mô hình/dataset |
| GET | `/classes` | Danh sách lớp |
| GET | `/model-info` | Metadata, fingerprint và số liệu thực nghiệm đã lưu |
| POST | `/predict` | Phân loại ảnh |
| GET | `/explanation-methods` | Phương pháp XAI, mặc định và trạng thái hỗ trợ |
| POST | `/explain` | Tạo bản đồ giải thích theo yêu cầu |

Các POST nhận `multipart/form-data`, trường `file` bắt buộc. JPEG/PNG/WEBP, tối đa 10 MiB và 25 megapixel. `/explain` có các trường bổ sung: `method` (`gradcam`, `gradcam_pp`, `occlusion`), `target_class_id` tùy chọn (0–5; mặc định lớp dự đoán), `alpha` (0–1; mặc định 0,45).

```powershell
curl.exe -F "file=@D:\path\to\image.jpg" http://127.0.0.1:8000/predict
curl.exe -F "file=@D:\path\to\image.jpg" -F "method=gradcam" http://127.0.0.1:8000/explain
```

`/explain` trả prediction, target, logits/scores liên quan, attribution map, ảnh preprocessing, heatmap và overlay (PNG base64), thời gian xử lý và disclaimer. Lỗi 409 nếu checkpoint không hỗ trợ XAI; 400/413/415/422 cho input không hợp lệ tương ứng. API version là 3.0.0 nhưng `model_version` và `dataset_version` vẫn là `v2`.

## 10. Tái lập thực nghiệm

| Notebook | Nội dung |
| --- | --- |
| 01–05 | Chuẩn bị dữ liệu, huấn luyện và đánh giá ba mô hình V1 |
| 06–07 | Kiểm tra near-duplicates và tạo Dataset V2 |
| 08 | Huấn luyện lại và xuất mô hình V2 |
| 09 | Xây dựng và kiểm chứng XAI |
| 10 | Phân tích lỗi và confidence |
| 11 | Đánh giá faithfulness |

Chạy 09–11 theo thứ tự, cần dataset gốc đúng đường dẫn manifest, trọng số V2, kết quả V2 và các artifact từ notebook trước. Notebook 11 cần 80 checkpoint XAI riêng tư cùng manifest của Notebook 10; clone GitHub đơn thuần không đủ để Run All. Không ghi đè artifact gốc hoặc thay hash để bỏ qua kiểm tra. Bản Notebook 11 đã chạy chấp nhận khác biệt LF/CRLF đối với artifact văn bản chỉ khi dạng LF khớp hash gốc. Các notebook khác có thể yêu cầu byte khớp chính xác.

Các fingerprint dataset V2:

```text
manifest_v2.csv         6a230fe5f382bc36e25e7d0cc55a8190085fb1ac7461ba313aa4cd7d5d808efd
duplicate_groups_v2.csv ef2cc3e76994b4ac0d03387ad48416c1c044f80d6cfac0cc9749801c77d92b2c
```

Giữ nguyên file thực nghiệm và kiểu xuống dòng khi chuyển máy. Hash của manifest không thay thế việc kiểm tra ảnh thực tế.

`experiment_summary.md`, `experiment_summary.json` và `export_manifest.json` ở thư mục gốc là tài liệu lưu trữ tại thời điểm kết thúc thực nghiệm V2, trước khi tích hợp Backend. Các số liệu và fingerprint gốc được giữ nguyên; README này mô tả trạng thái triển khai V3 hiện tại.

## 11. Kiểm thử

Từ repository root, sau khi chuẩn bị checkpoint V2 và manifest:

```powershell
python -m pytest tests/test_project.py Project1_Backend/test_xai_api.py -v
```

Kết quả ghi nhận trên máy phát triển: **25/25 PASS** (13 regression tests và 12 XAI API tests). Bao gồm xác minh checkpoint/metadata V2, dataset integrity, prediction, ba phương pháp XAI với mô hình mô phỏng, validation, concurrent requests và checkpoint không hỗ trợ. Bài test phiên bản API đã được cập nhật thành 3.0.0; không thay đổi kỳ vọng phiên bản model/dataset. Giao diện Grad-CAM đã được chạy thử với ứng dụng thực tế; các test tổng hợp không đo độ chính xác lâm sàng.

## 12. Hạn chế

- Dataset mất cân bằng, chưa xác minh độc lập nhãn và patient ID, chưa đánh giá trên dataset ngoài.
- V1/V2 dùng các tập Test khác nhau; V3 tái sử dụng mô hình V2, không phải một mô hình phân loại mới.
- Grad-CAM/Grad-CAM++ có feature map gốc 7 × 7; các heatmap chuẩn hóa tương đối, không thể coi vùng đỏ là tổn thương được xác nhận.
- Faithfulness được đánh giá trên tập Test đã khảo sát, một baseline và một patch scale. Kết quả mang tính exploratory; perturbation có thể gây distribution shift.
- Softmax chưa hiệu chuẩn, hệ thống đơn nhãn và không có lớp healthy/unknown.

## 13. Dữ liệu và chia sẻ

Dataset gốc, model weights và private XAI checkpoints được lưu riêng, không đưa lên Git. Một số notebook vẫn chứa ảnh răng miệng và bản đồ giải thích trong outputs. Quyền phân phối lại các ảnh này chưa được xác minh; cần kiểm tra trước khi tái sử dụng hoặc phân phối. Xóa output ở commit mới không xóa nội dung từng xuất hiện trong lịch sử Git.

### Tài liệu tham khảo chính

- [Grad-CAM — Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)
- [Grad-CAM++ — Chattopadhay et al., 2018](https://arxiv.org/abs/1710.11063)
- [Visualizing and Understanding Convolutional Networks — Zeiler & Fergus, 2014](https://arxiv.org/abs/1311.2901)
- [RISE — Petsiuk et al., 2018](https://arxiv.org/abs/1806.07421)