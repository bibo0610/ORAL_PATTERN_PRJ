import os

import requests
import streamlit as st


# Application configuration
API_URL = os.getenv(
    "ORAL_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

MAX_BYTES = 10 * 1024 * 1024
REQUEST_TIMEOUT = 60
SUPPORTED_TYPES = ["jpg", "jpeg", "png", "webp"]


# Page configuration
st.set_page_config(
    page_title="Nhận dạng bệnh lý răng miệng",
    page_icon="🦷",
    layout="centered"
)


def predict_image(uploaded):
    """Send an uploaded image to the REST API."""

    response = requests.post(
        f"{API_URL}/predict",
        files={
            "file": (
                uploaded.name,
                uploaded.getvalue(),
                uploaded.type or "application/octet-stream"
            )
        },
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response.json()


def display_result(result):
    """Display classification results."""

    pred = result["prediction"]

    st.subheader("Kết quả dự đoán")

    st.caption(
        f"Model: {result['model']} — "
        f"{result['model_source']}"
    )

    st.write(
        f"**{pred['label_vi']}** ({pred['label']})"
    )

    st.metric(
        "Điểm Softmax",
        f"{pred['score']:.2%}"
    )

    st.caption(
        "Điểm Softmax chưa được hiệu chuẩn; "
        "không phải xác suất mắc bệnh."
    )

    # Display scores for all classes
    for item in result["scores"]:
        st.progress(
            float(item["score"]),
            text=(
                f"{item['label_vi']}: "
                f"{item['score']:.2%}"
            )
        )

    # Display the original API response
    with st.expander("JSON trả về từ API"):
        st.json(result)


def main():

    # Application header
    st.title("Nhận dạng bệnh lý răng miệng")

    st.caption(
        "Nhận dạng mẫu · "
        "6 nhóm bệnh lý / tình trạng răng miệng"
    )

    st.warning(
        "Demo học thuật, không dùng để chẩn đoán y khoa. "
        "Mô hình không có lớp khỏe mạnh "
        "hoặc không xác định."
    )

    # Image upload
    uploaded = st.file_uploader(
        "Tải ảnh răng miệng",
        type=SUPPORTED_TYPES
    )

    if uploaded is None:
        return

    # Validate image size
    if uploaded.size > MAX_BYTES:
        st.error("Ảnh vượt quá giới hạn 10 MiB.")
        return

    # Display the uploaded image
    try:
        st.image(
            uploaded.getvalue(),
            caption="Ảnh đầu vào"
        )

    except Exception:
        st.error("Không thể hiển thị ảnh.")
        return

    # Classification
    if st.button("Phân loại", type="primary"):

        try:
            with st.spinner("Đang phân loại..."):
                result = predict_image(uploaded)

            display_result(result)

        except requests.Timeout:
            st.error(
                "API phản hồi quá thời gian cho phép. "
                "Vui lòng thử lại."
            )

        except requests.ConnectionError:
            st.error(
                "Không thể kết nối với Backend. "
                "Hãy kiểm tra FastAPI đã khởi động chưa."
            )

        except requests.HTTPError as exc:

            response = exc.response

            if response is not None:
                try:
                    detail = response.json().get(
                        "detail",
                        "Unknown error"
                    )
                except (ValueError, AttributeError):
                    detail = response.reason

                st.error(
                    f"API Error ({response.status_code}): "
                    f"{detail}"
                )
            else:
                st.error("API trả về lỗi HTTP.")

        except requests.exceptions.JSONDecodeError:
            st.error("API trả về JSON không hợp lệ.")

        except requests.RequestException as exc:
            st.error(
                f"Không thể nhận kết quả từ API: {exc}"
            )

        except (KeyError, ValueError, TypeError):
            st.error(
                "API trả về dữ liệu không hợp lệ."
            )


if __name__ == "__main__":
    main()
