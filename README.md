# ORAL PATTERN RECOGNITION
Môn Phân tích và nhận dạng mẫu — phân loại ảnh bệnh lý răng miệng bằng học sâu.

## Cài đặt và chạy (PowerShell, tại thư mục gốc)
Dùng môi trường Python hiện tại (Python 3.13.5 đã chạy được bản demo V1 trên máy sinh viên). Chọn cùng interpreter cho notebook.

```powershell
python -m pip install -r requirements.txt
python -m ipykernel install --user --name oral-pattern --display-name "Python (Oral Pattern)"
python -m jupyterlab
```

Backend (terminal 1):
```powershell
cd Project1_Backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Swagger: http://127.0.0.1:8000/docs

Frontend (terminal 2, thư mục gốc):
```powershell
python -m streamlit run Project2_Frontend/app.py
```
Web: http://localhost:8501

Kiểm thử (tại thư mục gốc): `python -m pytest tests -v`.

## Dữ liệu
- Nguồn: https://www.kaggle.com/datasets/salmansajid05/oral-diseases
- Tham khảo: https://www.kaggle.com/code/priyanshumalaviya228/oral-detection-crossvit-transformer
- Tải dataset bằng trình duyệt, giải nén ngoài project để dự phòng. Chép ảnh từ đúng nhánh original vào `Project3_Notebooks/data/raw`, mỗi lớp một thư mục: `calculus`, `caries`, `gingivitis`, `hypodontia`, `toothDiscoloration`, `ulcers`.
- Dùng `caries original data set`, `ulcer original dataset`, `tooth discoloration original dataset`; các nhánh calculus, gingivitis, hypodontia cần kiểm tra thêm nguồn gốc. Bỏ qua Object Detection và augmented có sẵn.
- Chỉ giữ một bộ ảnh trong project: `data/raw`. Có thể có thư mục con; không chứa nhánh augmented. `data/processed` chỉ chứa CSV, không nhân bản ảnh. Notebook 01 không phụ thuộc `data_org` hoặc tự tải lại.
- Trước khi đổi bộ ảnh, chuyển raw và processed cũ ra ngoài để dự phòng; tạo lại manifest bằng notebook 01. Không dùng manifest hoặc kết quả từ bộ ảnh khác.
- Loại trùng nội dung RGB chính xác; chưa chứng minh không có ảnh gần trùng/ảnh cùng bệnh nhân. Không dùng Wavelet, Fourier hay augmentation ngẫu nhiên. Dùng resize 256, center crop 224, ToTensor và ImageNet normalize cho mọi tập và inference. Chia stratified 70/15/15, seed 42.
- Nếu dataset >20 MB, cung cấp link nguồn theo yêu cầu nộp; kiểm tra quyền phân phối trước khi chia sẻ ảnh.

## Notebook (chạy theo thứ tự)
1. `01_data_preparation.ipynb`: setup, EDA, tổ chức, làm sạch, chia tập, kiểm tra batch.
2. `02_custom_cnn.ipynb`: CNN baseline.
3. `03_resnet50.ipynb`: ResNet50 transfer learning.
4. `04_crossvit.ipynb`: CrossViT transfer learning.
5. `05_model_evaluation.ipynb`: so sánh, phân tích lỗi, xuất checkpoint.

Cùng manifest, epoch, batch, learning rate, seed; chọn checkpoint theo validation macro F1, test chỉ báo cáo. So sánh ba chiến lược học (không tách riêng ảnh hưởng pretraining và kiến trúc). Kiểm tra CUDA trước khi train. Kết quả thực nghiệm mới chưa có; không dùng số liệu demo cũ thay thế.

## API và mô hình
`GET /health`, `GET /classes`, `POST /predict` (multipart field `file`). Streamlit chỉ gọi API. Backend ưu tiên `selected_model.pth` sau khi export; nếu chưa có, sử dụng `best_crossvit_baseline.pth` và ghi `model_source=legacy_demo`. Khởi động lại server sau khi export. Chỉ phục vụ học tập, không thay thế chẩn đoán y khoa; không có lớp khỏe mạnh/unknown, softmax không phải xác suất mắc bệnh.

## Cấu trúc
- Project1_Backend: FastAPI, inference, checkpoint triển khai.
- Project2_Frontend: Streamlit.
- Project3_Notebooks: 5 notebook, data, src, models, results.
- tests: kiểm thử; docs: báo cáo và minh chứng.
- Không cần file .bat. Báo cáo nháp V1 cần cập nhật theo pipeline mới và kết quả thật.
