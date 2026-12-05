from pathlib import Path
import os
import sys

import torch
from PIL import ImageOps

# Import shared model definitions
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


class OralClassifier:

    def __init__(self):
        # Model checkpoint
        model_dir = Path(__file__).resolve().parent / "models"
        default_path = model_dir / "selected_model.pth"

        model_path = Path(
            os.getenv("ORAL_MODEL_PATH", str(default_path))
        )

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {model_path}"
            )

        # Load checkpoint
        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        required_keys = {"arch", "classes", "state_dict"}

        if (
            not isinstance(checkpoint, dict)
            or not required_keys.issubset(checkpoint)
        ):
            raise ValueError("Invalid model checkpoint format")

        # Validate class order
        if tuple(checkpoint["classes"]) != tuple(CLASSES):
            raise ValueError("Checkpoint label order mismatch")

        self.arch = checkpoint["arch"]
        self.source = "new_experiment"

        # Select inference device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Initialise model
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

        # Image preprocessing
        self.transform = image_transform()

    @torch.inference_mode()
    def predict(self, image):

        # Preprocess input image
        image = ImageOps.exif_transpose(image).convert("RGB")

        x = self.transform(image)
        x = x.unsqueeze(0).to(self.device)

        # Model inference
        logits = self.model(x)
        probs = logits.softmax(dim=1)[0].cpu().tolist()

        # Sort predictions by softmax score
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

        # JSON response
        return {
            "model": self.arch,
            "model_source": self.source,
            "prediction": scores[0],
            "scores": scores,
            "disclaimer": (
                "Educational prototype only; not a medical "
                "diagnosis. No healthy or unknown class."
            )
        }