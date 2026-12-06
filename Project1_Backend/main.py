"""FastAPI backend for Oral Pattern Recognition V2."""

from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps

from inference import CLASSES, LABELS_VI, OralClassifier


# ============================================================
# IMAGE VALIDATION SETTINGS
# ============================================================

MAX_BYTES = 10 * 1024 * 1024

MAX_PIXELS = 25_000_000

SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP")


# ============================================================
# APPLICATION FACTORY
# ============================================================

def create_app(factory=OralClassifier):

    # Initialise classifier once at application startup
    @asynccontextmanager
    async def lifespan(app: FastAPI):

        app.state.classifier = factory()

        yield


    app = FastAPI(

        title="Oral Pattern Recognition API",

        description=(
            "REST API for six-class oral image recognition "
            "using machine learning models. "
            "Educational and research use only; "
            "not intended for medical diagnosis."
        ),

        version="2.0.0",

        lifespan=lifespan

    )


    # ========================================================
    # HEALTH CHECK ENDPOINT
    # ========================================================

    @app.get(
        "/health",
        tags=["System"],
        summary="Check API and model availability"
    )

    def health():

        classifier = app.state.classifier

        return {

            "status": "ok",

            "model": classifier.arch,

            "model_source": classifier.source,

            "model_version": classifier.model_version,

            "dataset_version": classifier.dataset_version,

            "metadata_verified": classifier.metadata_verified,

            "device": str(classifier.device)

        }


    # ========================================================
    # CLASS LABELS ENDPOINT
    # ========================================================

    @app.get(
        "/classes",
        tags=["Model"],
        summary="List supported classification labels"
    )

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


    # ========================================================
    # MODEL INFORMATION ENDPOINT
    # ========================================================

    @app.get(
        "/model-info",
        tags=["Model"],
        summary="Get deployed model information"
    )

    def model_info():

        return app.state.classifier.get_model_info()


    # ========================================================
    # IMAGE CLASSIFICATION ENDPOINT
    # ========================================================

    @app.post(
        "/predict",
        tags=["Prediction"],
        summary="Classify an oral image"
    )

    def predict(file: UploadFile = File(...)):

        # ----------------------------------------------------
        # Validate uploaded file size
        # ----------------------------------------------------

        data = file.file.read(MAX_BYTES + 1)

        if len(data) > MAX_BYTES:

            raise HTTPException(

                status_code=413,

                detail="Image exceeds 10 MiB"

            )


        # ----------------------------------------------------
        # Validate and decode image
        # ----------------------------------------------------

        try:

            with Image.open(BytesIO(data)) as image:

                # Validate actual image format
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


                # Correct image orientation and colour mode
                rgb = ImageOps.exif_transpose(
                    image
                ).convert("RGB")


        except (

            OSError,

            ValueError,

            Image.DecompressionBombError

        ) as exc:

            raise HTTPException(

                status_code=400,

                detail="Invalid image"

            ) from exc


        # ----------------------------------------------------
        # Run model inference
        # ----------------------------------------------------

        return app.state.classifier.predict(rgb)


    return app


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

app = create_app()
