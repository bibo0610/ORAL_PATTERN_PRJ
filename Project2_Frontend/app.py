import os
import requests
import streamlit as st

API_URL = os.getenv("ORAL_API_URL", "http://127.0.0.1:8000").rstrip("/")
st.set_page_config(page_title="Nhận dạng bệnh lý răng miệng", page_icon="🦷", layout="centered")
st.title("Nhận dạng bệnh lý răng miệng")
st.caption("Nhận dạng mẫu · 6 nhóm bệnh lý / tình trạng răng miệng")
st.warning("Demo học thuật, không dùng để chẩn đoán y khoa. Mô hình không có lớp khỏe mạnh hoặc không xác định.")
uploaded = st.file_uploader("Tải ảnh răng miệng", type=["jpg", "jpeg", "png", "webp"])
if uploaded is not None:
    if uploaded.size > 10 * 1024 * 1024:
        st.error("Ảnh vượt quá giới hạn 10 MiB.")
        st.stop()
    try:
        st.image(uploaded.getvalue(), caption="Ảnh đầu vào")
    except Exception:
        st.error("Không thể hiển thị ảnh.")
        st.stop()
    if st.button("Phân loại", type="primary"):
        try:
            with st.spinner("Đang phân loại..."):
                response = requests.post(f"{API_URL}/predict", files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}, timeout=60)
            response.raise_for_status()
            result = response.json()
            pred = result["prediction"]
            st.subheader("Kết quả dự đoán")
            st.caption(f"Model: {result['model']} — {result['model_source']}")
            if result["model_source"] == "legacy_demo":
                st.info("Đang dùng trọng số từ đồ án xử lý ảnh cũ để chạy thử, chưa phải kết quả thực nghiệm mới.")
            st.write(f"**{pred['label_vi']}** ({pred['label']})")
            st.metric("Điểm softmax", f"{pred['score']:.2%}")
            st.caption("Điểm softmax chưa được hiệu chuẩn; không phải xác suất mắc bệnh.")
            for item in result["scores"]:
                st.progress(float(item["score"]), text=f"{item['label_vi']}: {item['score']:.2%}")
            with st.expander("JSON trả về từ API"):
                st.json(result)
        except requests.RequestException as exc:
            st.error(f"Không thể nhận kết quả từ API: {exc}")
        except (KeyError, ValueError, TypeError):
            st.error("API trả về dữ liệu không hợp lệ.")
