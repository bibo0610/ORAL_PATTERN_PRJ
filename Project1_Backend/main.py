from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps

from inference import CLASSES, LABELS_VI, OralClassifier


# Image validation settings
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000

SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP")


def create_app(factory=OralClassifier):

    # Initialise the classifier once at application startup
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.classifier = factory()
        yield

    app = FastAPI(
        title="Oral Pattern Recognition API",
        version="1.0.0",
        lifespan=lifespan
    )

    # Health check endpoint
    @app.get("/health")
    def health():

        classifier = app.state.classifier

        return {
            "status": "ok",
            "model": classifier.arch,
            "model_source": classifier.source
        }

    # Supported classification labels
    @app.get("/classes")
    def classes():

        return {
            "classes": [
                {
                    "class_id": i,
                    "label": label,
                    "label_vi": LABELS_VI[i]
                }
                for i, label in enumerate(CLASSES)
            ]
        }

    # Image classification endpoint
    @app.post("/predict")
    def predict(file: UploadFile = File(...)):

        # Read uploaded image with a size limit
        data = file.file.read(MAX_BYTES + 1)

        if len(data) > MAX_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds 10 MiB"
            )

        # Validate and decode the uploaded image
        try:
            with Image.open(BytesIO(data)) as image:

                # Validate image format
                if image.format not in SUPPORTED_FORMATS:
                    raise HTTPException(
                        status_code=415,
                        detail="Only JPEG, PNG, WEBP supported"
                    )

                # Validate image resolution
                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image exceeds 25 megapixels"
                    )

                # Correct orientation and convert to RGB
                rgb = ImageOps.exif_transpose(image).convert("RGB")

        except (
            OSError,
            ValueError,
            Image.DecompressionBombError
        ) as exc:

            raise HTTPException(
                status_code=400,
                detail="Invalid image"
            ) from exc

        # Run model inference
        return app.state.classifier.predict(rgb)

    return app


# Application entry point
app = create_app()
