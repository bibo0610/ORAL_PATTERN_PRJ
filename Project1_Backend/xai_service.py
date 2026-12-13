"""On-demand XAI for the frozen OralScan ResNet50 V2 deployment."""
import base64
from io import BytesIO
from time import perf_counter
import numpy as np
import torch
from PIL import Image, ImageOps
from inference import CLASSES, LABELS_VI, DISCLAIMER
from explainability import (
    extract_activations_and_gradients_multi, compute_gradcam,
    compute_gradcam_pp, resize_cam, compute_occlusion_sensitivity_multi,
    create_heatmap_overlay
)

METHODS = ("gradcam", "gradcam_pp", "occlusion")
METHOD_NAMES = dict(zip(METHODS, ("Grad-CAM", "Grad-CAM++", "Occlusion Sensitivity")))
DEFAULT_METHOD = "gradcam"
EXPECTED_CHECKPOINT_SHA256 = "f0e01e792a06417d3540ffa03ea6cebe571cd29425d6250d39116bb67585fcaf"
XAI_DISCLAIMER = (DISCLAIMER + " Attribution maps show model behaviour, not clinically verified lesion localisation. "
                  "High attribution or confidence does not establish a correct diagnosis.")


def supported(classifier):
    return (getattr(classifier, "arch", None) == "resnet50"
            and getattr(classifier, "model_version", None) == "v2"
            and getattr(classifier, "dataset_version", None) == "v2"
            and getattr(classifier, "metadata_verified", False) is True
            and getattr(classifier, "checkpoint_sha256", None) == EXPECTED_CHECKPOINT_SHA256)


def png_base64(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def class_score(index, scores):
    return {"class_id": index, "label": CLASSES[index], "label_vi": LABELS_VI[index], "score": float(scores[index])}


def explain_image(classifier, image, method=DEFAULT_METHOD, target_class_id=None, alpha=0.45):
    """Caller must serialise this call with all forwards on the shared model."""
    if not supported(classifier):
        raise ValueError("XAI is validated only for the frozen ResNet50 V2 deployment")
    if method not in METHODS:
        raise ValueError("Unsupported explanation method")
    if target_class_id is not None and (type(target_class_id) is not int or not 0 <= target_class_id < len(CLASSES)):
        raise ValueError("Invalid target class ID")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Opacity must be between 0 and 1")
    start = perf_counter()
    model = classifier.model
    if any(m.training for m in model.modules()):
        raise RuntimeError("Model is not in evaluation mode")
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    transforms = classifier.transform.transforms
    processed = rgb
    for transform in transforms[:2]:
        processed = transform(processed)
    x = classifier.transform(rgb).unsqueeze(0).to(classifier.device)
    aligned = processed
    for transform in transforms[2:]:
        aligned = transform(aligned)
    aligned = aligned.unsqueeze(0).to(classifier.device)
    if tuple(x.shape) != (1, 3, 224, 224) or processed.size != (224, 224) or not torch.allclose(x, aligned, atol=1e-6, rtol=0):
        raise RuntimeError("Unexpected or misaligned preprocessing")
    layer = model.layer4[-1]
    hooks_before = tuple(layer._forward_hooks)
    masked_evaluations = 0
    if method == "occlusion":
        result = compute_occlusion_sensitivity_multi(model, x, target_class_id, window_size=32, stride=16, batch_size=16, baseline=0.0)
        target = next(iter(result["targets"]))
        logits, scores = result["original_logits"], result["original_scores"]
        heatmap = result["targets"][target]["normalized_map"]
        masked_evaluations = result["num_masked_inferences"]
        if masked_evaluations != 169:
            raise RuntimeError("Unexpected occlusion window count")
    else:
        acts, grads, output = extract_activations_and_gradients_multi(model, x, layer, target_class_id)
        target = next(iter(grads))
        fn = compute_gradcam if method == "gradcam" else compute_gradcam_pp
        result = fn(acts, grads[target])
        heatmap = resize_cam(result["normalized_cam"], (224, 224)).cpu().numpy()
        logits = output[0].cpu().numpy()
        scores = output.softmax(dim=1)[0].cpu().numpy()
    if tuple(layer._forward_hooks) != hooks_before:
        raise RuntimeError("Forward hook cleanup failed")
    if logits.shape != (len(CLASSES),) or not np.isfinite(logits).all() or not np.isfinite(scores).all():
        raise RuntimeError("Invalid model output")
    if heatmap.shape != (224, 224) or not np.isfinite(heatmap).all() or not ((heatmap >= 0) & (heatmap <= 1)).all():
        raise RuntimeError("Invalid attribution map")
    pred = int(np.argmax(logits))
    if target != (pred if target_class_id is None else target_class_id):
        raise RuntimeError("Target selection mismatch")
    degenerate = bool(np.ptp(heatmap) <= 1e-12)
    _, colored, overlay = create_heatmap_overlay(processed, heatmap, alpha=alpha, cmap_name="jet")
    # Degenerate maps carry no usable spatial ranking. Keep overlay unaltered.
    if degenerate:
        overlay = np.asarray(processed, dtype=np.float32) / 255
    return {
        "model": classifier.arch, "model_version": classifier.model_version,
        "dataset_version": classifier.dataset_version, "explanation_version": "v3_xai",
        "method": method, "method_name": METHOD_NAMES[method],
        "prediction": class_score(pred, scores), "target": class_score(target, scores),
        "target_logit": float(logits[target]),
        "scores": [class_score(int(i), scores) for i in np.argsort(-scores, kind="stable")],
        "image_width": 224, "image_height": 224, "image_encoding": "base64_png",
        "processed_image": png_base64(processed),
        "heatmap": png_base64(colored), "overlay": png_base64(overlay),
        "attribution_map": heatmap.tolist(), "overlay_alpha": float(alpha),
        "degenerate": degenerate, "high_attribution_coverage_pct": float(np.mean(heatmap >= 0.7) * 100),
        "masked_evaluations": int(masked_evaluations), "elapsed_seconds": perf_counter() - start,
        "disclaimer": XAI_DISCLAIMER
    }
