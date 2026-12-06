"""Model loading and inference for Oral Pattern Recognition."""

from pathlib import Path
import hashlib
import json
import os
import sys

import torch
from PIL import ImageOps


# ============================================================
# SHARED MODEL DEFINITIONS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC = PROJECT_ROOT / "Project3_Notebooks" / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from modeling import (
    CLASSES,
    LABELS_VI,
    build_model,
    image_transform
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_DIR = Path(__file__).resolve().parent / "models"

DEFAULT_MODEL_PATH = MODEL_DIR / "selected_model.pth"

EXPECTED_V2_MANIFEST = (
    "6a230fe5f382bc36e25e7d0cc55a81900"
    "85fb1ac7461ba313aa4cd7d5d808efd"
)

DISCLAIMER = (
    "Educational prototype only; not a medical diagnosis. "
    "No healthy or unknown class is supported. "
    "Softmax scores are not calibrated clinical probabilities."
)


# ============================================================
# CHECKPOINT INTEGRITY
# ============================================================

def file_sha256(path):
    """Calculate the SHA-256 fingerprint of a file."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# CLASSIFIER
# ============================================================

class OralClassifier:

    def __init__(self):

        # ----------------------------------------------------
        # Resolve checkpoint path
        # ----------------------------------------------------

        override_path = os.getenv("ORAL_MODEL_PATH")

        self.model_path = Path(
            override_path or DEFAULT_MODEL_PATH
        ).resolve()

        if not self.model_path.is_file():

            raise FileNotFoundError(
                f"Model checkpoint not found: "
                f"{self.model_path}"
            )

        is_default_model = (
            self.model_path == DEFAULT_MODEL_PATH.resolve()
        )


        # ----------------------------------------------------
        # Initialise model information
        # ----------------------------------------------------

        self.metadata = {}

        self.model_version = "unknown"

        self.dataset_version = "unknown"

        self.manifest_sha256 = None

        self.checkpoint_sha256 = file_sha256(
            self.model_path
        )

        self.metadata_verified = False

        # Retain compatibility with existing clients.
        self.source = "new_experiment"


        # ----------------------------------------------------
        # Resolve model metadata
        # ----------------------------------------------------

        if is_default_model:

            metadata_path = (
                MODEL_DIR / "selected_model_metadata.json"
            )

            if not metadata_path.is_file():

                raise FileNotFoundError(
                    f"Model metadata not found: "
                    f"{metadata_path}"
                )

        else:

            # Custom checkpoints may provide their own metadata.
            # Temporary checkpoints used in tests do not require it.
            metadata_path = self.model_path.with_name(
                f"{self.model_path.stem}_metadata.json"
            )


        # ----------------------------------------------------
        # Load and verify metadata
        # ----------------------------------------------------

        if metadata_path.is_file():

            self.metadata = json.loads(
                metadata_path.read_text(
                    encoding="utf-8"
                )
            )

            if not isinstance(self.metadata, dict):

                raise ValueError(
                    "Invalid model metadata format"
                )

            required_metadata_keys = {

                "arch",

                "classes",

                "model_version",

                "dataset_version",

                "checkpoint_sha256",

                "manifest_sha256"

            }

            if not required_metadata_keys.issubset(
                self.metadata
            ):

                raise ValueError(
                    "Incomplete model metadata"
                )

            if (
                self.metadata["checkpoint_sha256"]
                != self.checkpoint_sha256
            ):

                raise ValueError(
                    "Checkpoint SHA-256 mismatch"
                )


        # ----------------------------------------------------
        # Load checkpoint
        # ----------------------------------------------------

        checkpoint = torch.load(

            self.model_path,

            map_location="cpu",

            weights_only=True

        )

        required_keys = {

            "arch",

            "classes",

            "state_dict"

        }

        if (
            not isinstance(checkpoint, dict)
            or not required_keys.issubset(checkpoint)
        ):

            raise ValueError(
                "Invalid model checkpoint format"
            )

        if tuple(checkpoint["classes"]) != tuple(CLASSES):

            raise ValueError(
                "Checkpoint label order mismatch"
            )

        self.arch = checkpoint["arch"]

        config = checkpoint.get("config", {})

        if not isinstance(config, dict):

            raise ValueError(
                "Invalid checkpoint configuration"
            )

        self.manifest_sha256 = config.get(
            "manifest_sha256"
        )


        # ----------------------------------------------------
        # Validate metadata against checkpoint
        # ----------------------------------------------------

        if self.metadata:

            if self.metadata["arch"] != self.arch:

                raise ValueError(
                    "Metadata architecture mismatch"
                )

            if (
                tuple(self.metadata["classes"])
                != tuple(CLASSES)
            ):

                raise ValueError(
                    "Metadata label order mismatch"
                )

            if (
                self.metadata["manifest_sha256"]
                != self.manifest_sha256
            ):

                raise ValueError(
                    "Dataset fingerprint mismatch"
                )

            self.model_version = self.metadata[
                "model_version"
            ]

            self.dataset_version = self.metadata[
                "dataset_version"
            ]

            if (
                self.dataset_version == "v2"
                and self.manifest_sha256
                != EXPECTED_V2_MANIFEST
            ):

                raise ValueError(
                    "Unexpected Dataset V2 fingerprint"
                )

            self.metadata_verified = True


        # ----------------------------------------------------
        # Validate default deployment
        # ----------------------------------------------------

        if is_default_model:

            if not self.metadata_verified:

                raise ValueError(
                    "Default checkpoint metadata "
                    "has not been verified"
                )

            if self.arch != "resnet50":

                raise ValueError(
                    "Default model must be ResNet50"
                )

            if (
                self.model_version != "v2"
                or self.dataset_version != "v2"
            ):

                raise ValueError(
                    "Default deployment requires V2"
                )


        # ----------------------------------------------------
        # Select inference device
        # ----------------------------------------------------

        self.device = torch.device(

            "cuda"
            if torch.cuda.is_available()
            else "cpu"

        )


        # ----------------------------------------------------
        # Initialise model
        # ----------------------------------------------------

        self.model = build_model(

            self.arch,

            pretrained=False

        )

        self.model.load_state_dict(

            checkpoint["state_dict"],

            strict=True

        )

        self.model.to(self.device)

        self.model.eval()

        self.transform = image_transform()

        self.parameter_count = sum(

            parameter.numel()

            for parameter in self.model.parameters()

        )

        if "parameters" in self.metadata:

            if (
                self.metadata["parameters"]
                != self.parameter_count
            ):

                raise ValueError(
                    "Model parameter count mismatch"
                )

        del checkpoint


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    def get_model_info(self):
        """Return verified model information."""

        return {

            "model": self.arch,

            "model_source": self.source,

            "model_version": self.model_version,

            "dataset_version": self.dataset_version,

            "checkpoint_sha256": (
                self.checkpoint_sha256
            ),

            "manifest_sha256": (
                self.manifest_sha256
            ),

            "metadata_verified": (
                self.metadata_verified
            ),

            "parameters": self.parameter_count,

            "num_classes": len(CLASSES),

            "device": str(self.device),

            "selection": self.metadata.get(
                "selection"
            ),

            "evaluation": self.metadata.get(
                "evaluation"
            ),

            "disclaimer": DISCLAIMER

        }


    # ========================================================
    # IMAGE CLASSIFICATION
    # ========================================================

    @torch.inference_mode()
    def predict(self, image):
        """Classify an input image into six supported classes."""

        # ----------------------------------------------------
        # Image preprocessing
        # ----------------------------------------------------

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        x = self.transform(image)

        x = x.unsqueeze(0).to(self.device)


        # ----------------------------------------------------
        # Forward inference
        # ----------------------------------------------------

        logits = self.model(x)

        if tuple(logits.shape) != (1, len(CLASSES)):

            raise RuntimeError(
                "Unexpected model output shape"
            )

        if not torch.isfinite(logits).all():

            raise RuntimeError(
                "Non-finite model output"
            )

        probs = logits.softmax(
            dim=1
        )[0].cpu().tolist()


        # ----------------------------------------------------
        # Rank predictions by softmax score
        # ----------------------------------------------------

        ranked_indices = sorted(

            range(len(CLASSES)),

            key=lambda i: probs[i],

            reverse=True

        )

        scores = [

            {

                "class_id": i,

                "label": CLASSES[i],

                "label_vi": LABELS_VI[i],

                "score": probs[i]

            }

            for i in ranked_indices

        ]


        # ----------------------------------------------------
        # Return prediction response
        # ----------------------------------------------------

        return {

            "model": self.arch,

            "model_source": self.source,

            "model_version": self.model_version,

            "dataset_version": self.dataset_version,

            "prediction": scores[0],

            "scores": scores,

            "disclaimer": DISCLAIMER

        }
