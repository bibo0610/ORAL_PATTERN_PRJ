"""FastAPI backend for Oral Pattern Recognition V3 (frozen V2 classifier)."""
from contextlib import asynccontextmanager
from io import BytesIO
from threading import RLock
from typing import Literal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps
from inference import CLASSES, LABELS_VI, OralClassifier
from xai_service import METHODS, METHOD_NAMES, DEFAULT_METHOD, supported, explain_image, XAI_DISCLAIMER

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP")


def decode_upload(file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MiB")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in SUPPORTED_FORMATS:
                raise HTTPException(status_code=415, detail="Only JPEG, PNG, WEBP supported")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(status_code=413, detail="Image exceeds 25 megapixels")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image") from exc


def create_app(factory=OralClassifier):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.classifier = factory()
        app.state.model_lock = RLock()
        if supported(app.state.classifier):
            app.state.classifier.model.requires_grad_(False)
            app.state.classifier.model.eval()
        yield

    app = FastAPI(title="Oral Pattern Recognition API", version="3.0.0", lifespan=lifespan,
                  description="Six-class oral image recognition with on-demand XAI. Educational and research use only; not a medical diagnosis.")

    @app.get("/health", tags=["System"], summary="Check API and model availability")
    def health():
        classifier = app.state.classifier
        return {"status": "ok", "model": classifier.arch, "model_source": classifier.source,
                "model_version": classifier.model_version, "dataset_version": classifier.dataset_version,
                "metadata_verified": classifier.metadata_verified, "device": str(classifier.device)}

    @app.get("/classes", tags=["Model"], summary="List supported classification labels")
    def classes():
        return {"classes": [{"class_id": i, "label": label, "label_vi": LABELS_VI[i]} for i, label in enumerate(CLASSES)]}

    @app.get("/model-info", tags=["Model"], summary="Get deployed model information")
    def model_info():
        return app.state.classifier.get_model_info()

    @app.post("/predict", tags=["Prediction"], summary="Classify an oral image")
    def predict(file: UploadFile = File(...)):
        rgb = decode_upload(file)
        # A gradient hook must never observe another request's forward pass.
        with app.state.model_lock:
            return app.state.classifier.predict(rgb)

    @app.get("/explanation-methods", tags=["Explainability"])
    def explanation_methods():
        return {"available": supported(app.state.classifier), "default_method": DEFAULT_METHOD,
                "methods": [{"id": m, "name": METHOD_NAMES[m], "masked_evaluations": 169 if m == "occlusion" else 0} for m in METHODS],
                "disclaimer": XAI_DISCLAIMER}

    @app.post("/explain", tags=["Explainability"], summary="Generate a target-specific attribution map")
    def explain(file: UploadFile = File(...),
                method: Literal["gradcam", "gradcam_pp", "occlusion"] = Form(DEFAULT_METHOD),
                target_class_id: int | None = Form(None, ge=0, le=len(CLASSES)-1),
                alpha: float = Form(0.45, ge=0, le=1)):
        if not supported(app.state.classifier):
            raise HTTPException(status_code=409, detail="Explainability requires the verified frozen ResNet50 V2 checkpoint")
        rgb = decode_upload(file)
        with app.state.model_lock:
            return explain_image(app.state.classifier, rgb, method, target_class_id, alpha)

    return app


app = create_app()
