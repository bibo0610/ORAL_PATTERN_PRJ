"""OralScan AI V3 — classification and on-demand explainability."""

import base64
import hashlib
import html
import math
import os
from io import BytesIO

import numpy as np
from matplotlib import colormaps
import requests
import streamlit as st
from PIL import Image, ImageOps

API_URL = os.getenv("ORAL_API_URL", "http://127.0.0.1:8000").rstrip("/")
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
INFO_TIMEOUT = 5
REQUEST_TIMEOUT = 60
SUPPORTED_TYPES = ["jpg", "jpeg", "png", "webp"]
MODEL_NAMES = {
    "custom_cnn": "Custom CNN",
    "resnet50": "ResNet50",
    "crossvit_9_240": "CrossViT",
}

CSS = """
<style>
.stApp { background: #f3f7f8; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
.block-container { max-width: 1160px; padding-top: 2.2rem; padding-bottom: 2rem; }
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #dbe7e8 !important;
    border-radius: 20px !important;
    background: #ffffff;
}
[data-testid="stFileUploaderDropzone"] {
    background: #f1faf8;
    border: 1px dashed #a5cecb;
    border-radius: 12px;
}
.stButton button { border-radius: 10px; font-weight: 600; min-height: 42px; }
.stButton button[kind="primary"], [data-testid="stBaseButton-primary"] {
    background: #087f80 !important; border-color: #087f80 !important; color: #ffffff !important;
}
.stButton button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
    background: #066a6b !important; border-color: #066a6b !important;
}
.stButton button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled {
    background: #e1ebeb !important; border-color: #e1ebeb !important; color: #84999b !important;
}
.brand { display:flex; align-items:center; gap:12px; }
.brand-icon { width:44px; height:44px; border-radius:12px; background:#087f80;
    display:grid; place-items:center; flex-shrink:0; }
.brand-name { color:#12383f; font-size:23px; font-weight:750; line-height:1.2; }
.brand-tag { color:#617780; font-size:12px; margin-top:4px; }
.connection { display:inline-flex; align-items:center; gap:7px; font-size:13px;
    font-weight:600; color:#176b59; margin:9px 0 0; }
.connection.offline { color:#a24939; }
.connection-dot { width:8px; height:8px; border-radius:50%; background:currentColor; }
.hero { margin:26px 0 18px; }
.hero h1 { color:#12383f; font-size:clamp(24px,3vw,35px); line-height:1.25;
    font-weight:750; margin:0 0 7px; padding:0; letter-spacing:-.6px; }
.hero p { color:#617780; font-size:15px; margin:0; }
.panel-title { color:#12383f; font-weight:700; font-size:17px; margin-bottom:4px; }
.panel-copy { color:#617780; font-size:13px; margin-bottom:12px; }
.empty-result { min-height:260px; display:flex; flex-direction:column;
    align-items:center; justify-content:center; text-align:center; padding:24px 16px; }
.empty-icon { width:58px; height:58px; border-radius:18px; background:#e7f4f2;
    color:#087f80; display:grid; place-items:center; margin-bottom:15px; }
.empty-title { color:#12383f; font-weight:650; font-size:17px; }
.empty-copy { color:#617780; font-size:13px; max-width:280px; margin-top:6px; }
.result-card { background:#e9f5f3; border:1px solid #d4ebe5; border-radius:14px;
    padding:18px 20px; margin:8px 0 17px; }
.result-kicker { color:#176b67; font-size:11px; font-weight:700; letter-spacing:.9px; }
.result-name { color:#12383f; font-size:clamp(23px,2.4vw,30px); font-weight:750;
    margin-top:7px; line-height:1.2; overflow-wrap:anywhere; }
.result-en { color:#617780; font-size:13px; margin-top:3px; }
.result-score { color:#087f80; font-size:37px; font-weight:750; line-height:1.3; margin-top:10px; }
.result-note { color:#617780; font-size:12px; }
.score-title { color:#12383f; font-size:14px; font-weight:650; margin:12px 0; }
.score-row { margin-bottom:9px; }
.score-label { display:flex; justify-content:space-between; gap:8px; color:#344e56;
    font-size:13px; margin-bottom:5px; }
.score-value { font-variant-numeric:tabular-nums; white-space:nowrap; }
.score-track { height:7px; border-radius:20px; background:#edf2f3; overflow:hidden; }
.score-fill { height:100%; border-radius:20px; background:#99c5c1; }
.score-fill.top { background:#087f80; }
.safety-note { color:#526970; font-size:13px; line-height:1.55; padding:13px 15px;
    border:1px solid #dce7e8; background:#f9fbfb; border-radius:11px; margin:14px 0 0; }
.app-footer { display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;
    border-top:1px solid #dce7e8; margin-top:24px; padding-top:14px;
    font-size:12px; color:#617780; }
@media(max-width:640px) {
    .block-container { padding-top:1.5rem; }
    .hero { margin-top:16px; }
    .empty-result { min-height:180px; }
}
</style>
"""

SCAN_ICON = """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3m0 8v3a2 2 0 0 1-2 2h-3m-8 0H5a2 2 0 0 1-2-2v-3M7 12h10"/></svg>"""


def get_api_data(endpoint):
    response = requests.get(
        f"{API_URL}/{endpoint.lstrip('/')}", timeout=INFO_TIMEOUT
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Invalid API response")
    return data


def get_backend_status():
    return get_api_data("/health")


def get_model_info():
    return get_api_data("/model-info")


def get_supported_classes():
    return get_api_data("/classes")


def predict_image(uploaded):
    response = requests.post(
        f"{API_URL}/predict",
        files={"file": (uploaded.name, uploaded.getvalue(),
                        uploaded.type or "application/octet-stream")},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Invalid prediction response")
    return data


def display_api_error(exc):
    if isinstance(exc, requests.Timeout):
        st.error("API phản hồi quá thời gian cho phép. Vui lòng thử lại.")
    elif isinstance(exc, requests.ConnectionError):
        st.error("Không thể kết nối với Backend. Hãy khởi động FastAPI và nhấn Làm mới.")
    elif isinstance(exc, requests.HTTPError):
        response = exc.response
        if response is None:
            st.error("API trả về lỗi HTTP.")
            return
        messages = {
            400: "Ảnh không hợp lệ hoặc không thể đọc được.",
            413: "Ảnh vượt quá giới hạn dung lượng hoặc độ phân giải.",
            415: "Định dạng ảnh không được hỗ trợ.",
            409: "Checkpoint hiện tại không hỗ trợ XAI.",
            422: "Yêu cầu tải ảnh hoặc tham số XAI không hợp lệ.",
        }
        st.error(messages.get(response.status_code,
                              f"Backend trả về lỗi HTTP {response.status_code}."))
    elif isinstance(exc, requests.exceptions.JSONDecodeError):
        st.error("API trả về JSON không hợp lệ.")
    elif isinstance(exc, requests.RequestException):
        st.error("Không thể nhận dữ liệu từ Backend. Vui lòng thử lại.")
    else:
        st.error("API trả về dữ liệu không hợp lệ hoặc không nhất quán.")


def load_backend():
    health = get_backend_status()
    info = get_model_info()
    classes = get_supported_classes()["classes"]
    if health["status"] != "ok":
        raise ValueError("Backend not ready")
    for field in ("model", "model_source", "model_version", "dataset_version", "metadata_verified"):
        if health[field] != info[field]:
            raise ValueError("Inconsistent Backend information")
    if not isinstance(classes, list) or len(classes) != 6:
        raise ValueError("Unexpected classes")
    if len({(item["class_id"], item["label"]) for item in classes}) != 6:
        raise ValueError("Duplicate classes")
    if not isinstance(info["checkpoint_sha256"], str) or not info["checkpoint_sha256"]:
        raise ValueError("Missing checkpoint fingerprint")
    return health, info, classes


def validate_prediction(result, health, classes):
    for field in ("model", "model_source", "model_version", "dataset_version"):
        if result[field] != health[field]:
            raise ValueError("Prediction model information mismatch")
    scores = result["scores"]
    if not isinstance(scores, list) or len(scores) != len(classes):
        raise ValueError("Unexpected number of scores")
    expected = {(x["class_id"], x["label"], x["label_vi"]) for x in classes}
    actual = {(x["class_id"], x["label"], x["label_vi"]) for x in scores}
    if actual != expected:
        raise ValueError("Unexpected classification labels")
    values = [float(item["score"]) for item in scores]
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("Invalid prediction scores")
    if abs(sum(values) - 1) > 1e-5:
        raise ValueError("Invalid Softmax normalization")
    if values != sorted(values, reverse=True) or result["prediction"] != scores[0]:
        raise ValueError("Invalid prediction ranking")


def clear_explanation():
    for key in ("xai_result", "xai_images", "xai_context"):
        st.session_state.pop(key, None)


def clear_prediction():
    clear_explanation()
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("prediction_context", None)


def preview_image(uploaded):
    """Validate and create a bounded preview; POST uses the original bytes."""
    if uploaded.size > MAX_BYTES:
        raise ValueError("Ảnh vượt quá giới hạn 10 MiB.")
    try:
        with Image.open(BytesIO(uploaded.getvalue())) as image:
            if image.format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError("Chỉ hỗ trợ ảnh JPEG, PNG và WEBP.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Ảnh vượt quá giới hạn 25 megapixel.")
            preview = ImageOps.exif_transpose(image).convert("RGB")
            preview.thumbnail((1000, 760))
            return preview
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không thể đọc ảnh hoặc độ phân giải quá lớn.") from exc


def format_score(score):
    return "<0.01%" if 0 < score < 0.00005 else f"{score:.2%}"


def display_result(result):
    pred = result["prediction"]
    label_vi = html.escape(str(pred["label_vi"]))
    label = html.escape(str(pred["label"]))
    score = float(pred["score"])
    st.markdown(
        f'<div class="result-card"><div class="result-kicker">KẾT QUẢ DỰ ĐOÁN</div>'
        f'<div class="result-name">{label_vi}</div><div class="result-en">{label}</div>'
        f'<div class="result-score">{html.escape(format_score(score))}</div>'
        '<div class="result-note">Điểm Softmax</div></div>',
        unsafe_allow_html=True,
    )
    rows = []
    for index, item in enumerate(result["scores"]):
        name = html.escape(str(item["label_vi"]))
        value = float(item["score"])
        fill_class = "score-fill top" if index == 0 else "score-fill"
        rows.append(
            f'<div class="score-row"><div class="score-label"><span>{name}</span>'
            f'<span class="score-value">{html.escape(format_score(value))}</span></div>'
            f'<div class="score-track" role="progressbar" aria-label="{name}" '
            f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{value*100:.4f}">'
            f'<div class="{fill_class}" style="width:{value*100:.5f}%"></div></div></div>'
        )
    st.markdown('<div class="score-title">Phân bố điểm dự đoán</div>' + ''.join(rows),
                unsafe_allow_html=True)
    st.caption("Softmax không phải xác suất mắc bệnh.")


def display_empty_result(online):
    message = ("Tải ảnh và nhấn Phân tích hình ảnh để xem kết quả." if online else
               "Kết nối Backend để bắt đầu phân tích hình ảnh.")
    st.markdown(
        f'<div class="empty-result"><div class="empty-icon">{SCAN_ICON}</div>'
        '<div class="empty-title">Chưa có kết quả</div>'
        f'<div class="empty-copy">{message}</div></div>',
        unsafe_allow_html=True,
    )


# On-demand explanations use the same image and frozen classifier as prediction.
XAI_METHODS = {
    "gradcam": ("Grad-CAM", "Nhanh, mặc định; phù hợp để xem giải thích lần đầu."),
    "gradcam_pp": ("Grad-CAM++", "Phương pháp gradient bổ sung để đối chiếu."),
    "occlusion": ("Occlusion Sensitivity", "Che từng vùng ảnh; 169 lượt đánh giá ảnh bị che, có thể chạy lâu hơn.")
}
XAI_TIMEOUT = (5, 300)


def explain_image(uploaded, method):
    response = requests.post(
        f"{API_URL}/explain",
        files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")},
        data={"method": method, "alpha": "0.45"},
        timeout=XAI_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Invalid XAI response")
    return data


def decode_xai_png(encoded):
    if not isinstance(encoded, str) or len(encoded) > 2_000_000:
        raise ValueError("Invalid XAI image")
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        if image.format != "PNG" or image.size != (224, 224):
            raise ValueError("Unexpected XAI image format or dimensions")
        return image.convert("RGB")


def validate_explanation(result, prediction, method, classes):
    target_id = prediction["prediction"]["class_id"]
    if result["method"] != method or result["explanation_version"] != "v3_xai":
        raise ValueError("Unexpected XAI method or version")
    for field in ("model", "model_version", "dataset_version"):
        if result[field] != prediction[field]:
            raise ValueError("XAI model mismatch")
    if result["image_encoding"] != "base64_png" or (result["image_width"], result["image_height"]) != (224, 224):
        raise ValueError("Invalid image metadata")
    # Reuse the prediction contract (the XAI endpoint does not expose model_source).
    validate_prediction({**result, "model_source": prediction["model_source"]}, prediction, classes)
    if result["prediction"]["class_id"] != prediction["prediction"]["class_id"]:
        raise ValueError("Prediction changed between requests")
    previous = {s["class_id"]: s for s in prediction["scores"]}
    current = {s["class_id"]: s for s in result["scores"]}
    if any(not math.isclose(float(current[i]["score"]), float(previous[i]["score"]), rel_tol=1e-4, abs_tol=1e-4) for i in previous):
        raise ValueError("XAI score mismatch")
    if result["target"] != current[target_id] or result["target"] != result["prediction"]:
        raise ValueError("Unexpected XAI target")
    if result["masked_evaluations"] != (169 if method == "occlusion" else 0):
        raise ValueError("Unexpected masked evaluation count")
    if not isinstance(result["degenerate"], bool) or not math.isclose(float(result["overlay_alpha"]), 0.45, abs_tol=1e-6):
        raise ValueError("Invalid explanation metadata")
    for field in ("target_logit", "elapsed_seconds", "high_attribution_coverage_pct"):
        if not math.isfinite(float(result[field])):
            raise ValueError("Invalid XAI metric")
    if result["elapsed_seconds"] < 0 or not 0 <= result["high_attribution_coverage_pct"] <= 100:
        raise ValueError("Invalid XAI metric range")
    maps = result["attribution_map"]
    if not isinstance(maps, list) or len(maps) != 224 or any(not isinstance(row, list) or len(row) != 224 for row in maps):
        raise ValueError("Invalid attribution map dimensions")
    if any(not isinstance(v, (float, int)) or not math.isfinite(v) or not 0 <= v <= 1 for row in maps for v in row):
        raise ValueError("Invalid attribution values")
    return {key: decode_xai_png(result[key]) for key in ("processed_image", "heatmap", "overlay")}


def make_local_overlay(processed, attribution_map, alpha):
    # Match the shared XAI module: per-pixel opacity = alpha * attribution.
    rgb = np.asarray(processed, dtype=np.float32) / 255.0
    cam = np.asarray(attribution_map, dtype=np.float32)
    colors = colormaps["jet"](cam)[..., :3].astype(np.float32)
    opacity = float(alpha) * cam[..., None]
    overlay = np.clip((1 - opacity) * rgb + opacity * colors, 0, 1)
    return Image.fromarray(np.rint(overlay * 255).astype(np.uint8))


def display_xai_section(uploaded, prediction, context, classes):
    with st.container(border=True):
        st.markdown('<div class="panel-title">03 — Giải thích dự đoán (XAI)</div>', unsafe_allow_html=True)
        try:
            capability = get_api_data("/explanation-methods")
            if not capability["available"]:
                st.info("XAI chỉ hỗ trợ checkpoint ResNet50 V2 đã xác thực.")
                return
            methods = [m for m in XAI_METHODS if m in {item["id"] for item in capability["methods"]}]
            if not methods:
                raise ValueError("No supported XAI method")
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                st.info("Backend hiện tại chưa hỗ trợ XAI. Hãy cập nhật Backend V3.")
            else:
                display_api_error(exc)
            return
        except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
            display_api_error(exc)
            return
        c1, c2 = st.columns(2)
        method = c1.selectbox("Phương pháp XAI", methods, format_func=lambda m: XAI_METHODS[m][0], key="xai_method")
        class_labels = {item["class_id"]: item["label_vi"] for item in classes}
        pred_id = prediction["prediction"]["class_id"]
        c2.caption("Lớp dự đoán")
        c2.markdown(f"**{class_labels[pred_id]}**")
        if method == "occlusion":
            st.caption("Occlusion có thể mất nhiều thời gian hơn.")
        request_context = ("predicted_only", context, method, pred_id)
        if st.session_state.get("xai_context") != request_context:
            clear_explanation()
        if st.button("Tạo giải thích", type="primary", key="generate_xai", width="stretch"):
            clear_explanation()
            try:
                with st.spinner("Đang tạo bản đồ giải thích..."):
                    result = explain_image(uploaded, method)
                    images = validate_explanation(result, prediction, method, classes)
                st.session_state["xai_result"] = result
                st.session_state["xai_images"] = images
                st.session_state["xai_context"] = request_context
            except (requests.RequestException, KeyError, ValueError, TypeError, OSError, OverflowError) as exc:
                display_api_error(exc)
        if st.session_state.get("xai_context") != request_context:
            return
        result = st.session_state["xai_result"]
        images = st.session_state["xai_images"]
        st.caption(f"Thời gian xử lý: {result['elapsed_seconds']:.2f} s")
        if result["degenerate"]:
            st.warning("Không có bản đồ đóng góp đủ thông tin để hiển thị.")
            st.image(images["processed_image"], caption="Ảnh sau tiền xử lý (224 × 224)", width=224)
        else:
            alpha = st.slider("Độ đậm lớp phủ", 0.0, 1.0, 0.45, 0.05, key="xai_opacity")
            overlay = images["overlay"] if math.isclose(alpha, 0.45) else make_local_overlay(images["processed_image"], result["attribution_map"], alpha)
            panels = st.columns(3)
            for col, image, caption in zip(panels, (images["processed_image"], images["heatmap"], overlay),
                                           ("Vùng ảnh mô hình sử dụng", "Heatmap", "Ảnh phủ heatmap")):
                col.image(image, caption=caption, width=280)
            st.caption("Ảnh được cắt giữa về 224 × 224 pixel. Xanh: đóng góp thấp; đỏ: đóng góp cao. Màu sắc không biểu thị vị trí bệnh đã được xác nhận.")


def main():
    st.set_page_config(page_title="OralScan AI", page_icon="🦷", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)

    brand, status, refresh = st.columns([5, 2, 1], vertical_alignment="center")
    with brand:
        st.markdown(
            f'<div class="brand"><div class="brand-icon" style="color:#fff">{SCAN_ICON}</div>'
            '<div><div class="brand-name">OralScan AI</div>'
            '<div class="brand-tag">Nhận dạng ảnh răng miệng · V3</div></div></div>',
            unsafe_allow_html=True,
        )
    with refresh:
        st.button("Làm mới", width="stretch", help="Kiểm tra lại kết nối Backend")

    online = False
    health = info = classes = None
    connection_error = None
    try:
        health, info, classes = load_backend()
        online = True
    except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
        connection_error = exc
        clear_prediction()

    with status:
        status_class = "connection" if online else "connection offline"
        status_text = "Đã kết nối" if online else "Chưa kết nối"
        st.markdown(f'<div class="{status_class}"><span class="connection-dot"></span>'
                    f'{status_text}</div>', unsafe_allow_html=True)

    st.markdown('<div class="hero"><h1>Nhận dạng bệnh lý răng miệng</h1>'
                '</div>',
                unsafe_allow_html=True)
    if connection_error is not None:
        display_api_error(connection_error)
    elif not health.get("metadata_verified", False):
        st.warning("Metadata của checkpoint đang sử dụng chưa được xác thực.")

    left, right = st.columns([1, 1.08], gap="large")
    result = None
    with left:
        with st.container(border=True):
            st.markdown('<div class="panel-title">01 — Hình ảnh đầu vào</div>'
                        '<div class="panel-copy">Chọn một ảnh răng miệng rõ nét để phân tích.</div>',
                        unsafe_allow_html=True)
            uploaded = st.file_uploader("Tải ảnh răng miệng", type=SUPPORTED_TYPES,
                                        label_visibility="collapsed", key="oral_image")
            st.caption("JPEG, PNG, WEBP · Tối đa 10 MiB · 25 megapixel")
            image_valid = False
            context = None
            if uploaded is None:
                clear_prediction()
            else:
                try:
                    preview = preview_image(uploaded)
                    st.image(preview, caption="Ảnh đầu vào", width="stretch")
                    image_valid = True
                except (ValueError, OSError) as exc:
                    clear_prediction()
                    st.error(str(exc))

            if online and image_valid:
                context = (API_URL, hashlib.sha256(uploaded.getvalue()).hexdigest(),
                           info["checkpoint_sha256"], info["model_version"], info["dataset_version"])
                if st.session_state.get("prediction_context") != context:
                    clear_prediction()

            if st.button("Phân tích hình ảnh", type="primary", width="stretch",
                         disabled=not (online and image_valid)):
                clear_prediction()
                try:
                    with st.spinner("Đang phân tích hình ảnh..."):
                        prediction = predict_image(uploaded)
                        validate_prediction(prediction, health, classes)
                    st.session_state["prediction_result"] = prediction
                    st.session_state["prediction_context"] = context
                except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
                    display_api_error(exc)

            if online and image_valid and context == st.session_state.get("prediction_context"):
                result = st.session_state.get("prediction_result")

    with right:
        with st.container(border=True):
            st.markdown('<div class="panel-title">02 — Kết quả nhận dạng</div>',
                        unsafe_allow_html=True)
            if result is None:
                display_empty_result(online)
            else:
                display_result(result)

    if result is not None and online and image_valid:
        display_xai_section(uploaded, result, context, classes)

    st.markdown('<div class="safety-note"><strong>Lưu ý:</strong> Công cụ nghiên cứu, không dùng để chẩn đoán. '
                'Mô hình chỉ hỗ trợ sáu nhóm, không có lớp khỏe mạnh hoặc không xác định.</div>',
                unsafe_allow_html=True)

    footer_model = "FastAPI · Streamlit" if not online else (
        f"Powered by {MODEL_NAMES.get(health['model'], health['model'])} "
        f"{str(health['model_version']).upper()}"
    )
    st.markdown(f'<div class="app-footer"><span>OralScan AI · V3</span>'
                f'<span>{html.escape(footer_model)}</span></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
