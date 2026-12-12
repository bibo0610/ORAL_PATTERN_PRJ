"""Shared post-hoc XAI methods for OralScan AI (Notebook 09 protocol)."""
from collections.abc import Iterable
from numbers import Integral

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

EPS = 1e-12


def prepare_image(image_path, preprocess, device):
    """Return EXIF-corrected RGB image, aligned crop and normalised tensor."""
    with Image.open(image_path) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
    processed = original
    for transform in preprocess.transforms[:2]:
        processed = transform(processed)
    tensor = preprocess(original).unsqueeze(0).to(device)
    aligned = processed
    for transform in preprocess.transforms[2:]:
        aligned = transform(aligned)
    aligned = aligned.unsqueeze(0).to(device)
    if not torch.isfinite(tensor).all() or not torch.allclose(tensor, aligned, atol=1e-6):
        raise ValueError("Invalid or misaligned preprocessing")
    if processed.size != (tensor.shape[-1], tensor.shape[-2]):
        raise ValueError("Spatial dimensions do not match")
    return original, processed, tensor


def _validate_input(model, image_tensor):
    if model.training or any(m.training for m in model.modules()):
        raise ValueError("Model must be in evaluation mode")
    if image_tensor.ndim != 4 or image_tensor.shape[:2] != (1, 3):
        raise ValueError("Expected a single RGB tensor of shape (1, 3, H, W)")
    if not image_tensor.is_floating_point() or not torch.isfinite(image_tensor).all():
        raise ValueError("Input must contain finite floating-point values")


def _targets(target_ids, logits):
    if target_ids is None:
        return (int(logits.argmax(dim=1).item()),)
    ids = (target_ids,) if isinstance(target_ids, Integral) else tuple(target_ids)
    if not ids or any(not isinstance(i, Integral) or isinstance(i, bool) for i in ids):
        raise ValueError("Target classes must be integer IDs")
    ids = tuple(int(i) for i in ids)
    if len(set(ids)) != len(ids) or any(i < 0 or i >= logits.shape[1] for i in ids):
        raise ValueError("Target IDs must be distinct and in range")
    return ids


def extract_activations_and_gradients_multi(model, image_tensor, target_layer, target_ids=None):
    """One forward pass; compute separate logit gradients for each target."""
    _validate_input(model, image_tensor)
    captured = []

    def hook(module, inputs, output):
        captured.append(output)

    handle = target_layer.register_forward_hook(hook)
    try:
        with torch.inference_mode(False), torch.enable_grad():
            x = image_tensor.detach().clone().requires_grad_(True)
            logits = model(x)
            if logits.ndim != 2 or logits.shape[0] != 1 or not torch.isfinite(logits).all():
                raise ValueError("Invalid model logits")
            if len(captured) != 1 or not isinstance(captured[0], torch.Tensor):
                raise ValueError("Target layer must return one activation tensor")
            acts = captured[0]
            if acts.ndim != 4 or acts.shape[0] != 1 or not torch.isfinite(acts).all():
                raise ValueError("Invalid target-layer activations")
            ids = _targets(target_ids, logits)
            gradients = {}
            for index, class_id in enumerate(ids):
                grad, = torch.autograd.grad(
                    logits[0, class_id], acts,
                    retain_graph=index < len(ids) - 1,
                    create_graph=False
                )
                if not torch.isfinite(grad).all():
                    raise ValueError("Non-finite target gradient")
                gradients[class_id] = grad.detach()
            return acts.detach(), gradients, logits.detach()
    finally:
        handle.remove()


def extract_activations_and_gradients(model, image_tensor, target_layer, target_class_id=None):
    acts, grads, logits = extract_activations_and_gradients_multi(
        model, image_tensor, target_layer, target_class_id
    )
    class_id = next(iter(grads))
    return acts, grads[class_id], logits, class_id


def normalize_cam(cam, eps=EPS):
    if not torch.isfinite(cam).all():
        raise ValueError("Non-finite CAM")
    cam_min, cam_max = cam.min(), cam.max()
    span = cam_max - cam_min
    return torch.zeros_like(cam) if span.item() <= eps else (cam - cam_min) / span


def _validate_cam_inputs(activations, gradients):
    if activations.ndim != 4 or activations.shape[0] != 1 or activations.shape != gradients.shape:
        raise ValueError("Activation and gradient dimensions do not match")
    if not torch.isfinite(activations).all() or not torch.isfinite(gradients).all():
        raise ValueError("Non-finite activations or gradients")


def compute_gradcam(activations, gradients):
    _validate_cam_inputs(activations, gradients)
    acts, grads = activations.detach(), gradients.detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    signed = (weights * acts).sum(dim=1)[0]
    positive = F.relu(signed)
    return {"weights": weights, "signed_cam": signed, "positive_cam": positive,
            "normalized_cam": normalize_cam(positive)}


def compute_gradcam_pp(activations, gradients):
    """Notebook 09 formula for the final ResNet50 GAP-linear layer."""
    _validate_cam_inputs(activations, gradients)
    acts = activations.detach().double()
    grads = gradients.detach().double()
    denominator = 2.0 + acts.sum(dim=(2, 3), keepdim=True) * grads
    valid = (grads > 0) & (denominator.abs() > EPS)
    safe = torch.where(valid, denominator, torch.ones_like(denominator))
    alpha = torch.where(valid, 1.0 / safe, torch.zeros_like(denominator))
    weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
    signed = (weights * acts).sum(dim=1)[0]
    positive = F.relu(signed)
    return {"alpha": alpha.float(), "weights": weights.float(),
            "signed_cam": signed.float(), "positive_cam": positive.float(),
            "normalized_cam": normalize_cam(positive).float()}


def resize_cam(cam, size=(224, 224)):
    if cam.ndim != 2 or not torch.isfinite(cam).all():
        raise ValueError("Expected a finite 2-D CAM")
    return F.interpolate(cam[None, None], size=size, mode="bilinear",
                         align_corners=False)[0, 0].clamp(0, 1)


def generate_occlusion_windows(height, width, window_size=32, stride=16):
    if not 0 < stride <= window_size <= min(height, width):
        raise ValueError("Invalid occlusion window or stride")
    ys = list(range(0, height - window_size + 1, stride))
    xs = list(range(0, width - window_size + 1, stride))
    if ys[-1] != height - window_size:
        ys.append(height - window_size)
    if xs[-1] != width - window_size:
        xs.append(width - window_size)
    return [(y, x, y + window_size, x + window_size) for y in ys for x in xs]


def compute_occlusion_sensitivity_multi(model, image_tensor, target_ids=None,
                                        window_size=32, stride=16, batch_size=16,
                                        baseline=0.0):
    """Infer every masked image once and aggregate drops for each target."""
    _validate_input(model, image_tensor)
    if batch_size <= 0 or not np.isfinite(baseline):
        raise ValueError("Invalid occlusion batch size or baseline")
    height, width = image_tensor.shape[-2:]
    windows = generate_occlusion_windows(height, width, window_size, stride)
    coverage = np.zeros((height, width), dtype=np.int32)
    with torch.inference_mode():
        logits = model(image_tensor)
        if logits.ndim != 2 or logits.shape[0] != 1 or not torch.isfinite(logits).all():
            raise ValueError("Invalid model logits")
        ids = _targets(target_ids, logits)
        original_logits = logits[0].cpu().numpy().copy()
        original_scores = F.softmax(logits, dim=1)[0].cpu().numpy().copy()
        masked_logits_parts, masked_scores_parts = [], []
        for start in range(0, len(windows), batch_size):
            batch_windows = windows[start:start + batch_size]
            batch = image_tensor.repeat(len(batch_windows), 1, 1, 1)
            for i, (y1, x1, y2, x2) in enumerate(batch_windows):
                batch[i, :, y1:y2, x1:x2] = baseline
            output = model(batch)
            if not torch.isfinite(output).all():
                raise ValueError("Non-finite masked logits")
            masked_logits_parts.append(output.cpu().numpy().copy())
            masked_scores_parts.append(F.softmax(output, dim=1).cpu().numpy().copy())
    masked_logits = np.concatenate(masked_logits_parts, axis=0)
    masked_scores = np.concatenate(masked_scores_parts, axis=0)
    for y1, x1, y2, x2 in windows:
        coverage[y1:y2, x1:x2] += 1
    if not (coverage > 0).all():
        raise ValueError("Incomplete occlusion coverage")
    results = {}
    for class_id in ids:
        logit_drops = float(original_logits[class_id]) - masked_logits[:, class_id]
        score_drops = float(original_scores[class_id]) - masked_scores[:, class_id]
        logit_sum = np.zeros((height, width), dtype=np.float64)
        score_sum = np.zeros_like(logit_sum)
        for i, (y1, x1, y2, x2) in enumerate(windows):
            logit_sum[y1:y2, x1:x2] += float(logit_drops[i])
            score_sum[y1:y2, x1:x2] += float(score_drops[i])
        signed = logit_sum / coverage
        positive = np.maximum(signed, 0)
        normalized = normalize_cam(torch.from_numpy(positive)).float().numpy()
        results[class_id] = {
            "signed_map": signed, "positive_map": positive, "normalized_map": normalized,
            "probability_map": score_sum / coverage, "logit_drops": logit_drops.copy(),
            "score_drops": score_drops.copy(), "original_logit": float(original_logits[class_id]),
            "original_score": float(original_scores[class_id])
        }
    return {"targets": results, "windows": windows, "coverage": coverage,
            "original_logits": original_logits, "original_scores": original_scores,
            "masked_logits": masked_logits, "masked_scores": masked_scores,
            "masked_predictions": masked_logits.argmax(axis=1),
            "num_masked_inferences": len(windows)}


def create_heatmap_overlay(image, cam, alpha=0.45, cmap_name="jet"):
    from matplotlib import colormaps
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    cam = np.asarray(cam, dtype=np.float32)
    if not 0 <= alpha <= 1 or cam.ndim != 2 or rgb.shape[:2] != cam.shape:
        raise ValueError("Invalid overlay geometry or opacity")
    if not np.isfinite(cam).all() or not ((cam >= 0) & (cam <= 1)).all():
        raise ValueError("Invalid attribution values")
    heatmap_rgb = colormaps[cmap_name](cam)[..., :3].astype(np.float32)
    opacity = alpha * cam[..., None]
    overlay = np.clip((1 - opacity) * rgb + opacity * heatmap_rgb, 0, 1)
    return rgb, heatmap_rgb, overlay


def cosine_similarity_map(cam_a, cam_b, eps=EPS):
    a = np.asarray(cam_a, dtype=np.float64).ravel()
    b = np.asarray(cam_b, dtype=np.float64).ravel()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= eps:
        return np.nan
    return float(np.clip(np.dot(a, b) / denominator, 0, 1))


def explain_targets(model, image_tensor, target_layer, target_ids: Iterable[int],
                    window_size=32, stride=16, batch_size=16, baseline=0.0):
    """Generate all three methods for each fixed target on the same input.

    Grad-CAM++ is validated for ResNet50's final GAP-linear target layer.
    Callers sharing a model across threads must serialize hook-based calls.
    """
    target_ids = tuple(target_ids)
    acts, grads, logits = extract_activations_and_gradients_multi(
        model, image_tensor, target_layer, target_ids
    )
    size = tuple(image_tensor.shape[-2:])
    occlusion = compute_occlusion_sensitivity_multi(
        model, image_tensor, target_ids, window_size, stride, batch_size, baseline
    )
    if not np.allclose(logits[0].cpu().numpy(), occlusion["original_logits"], atol=1e-5, rtol=1e-4):
        raise ValueError("Gradient and occlusion logits differ")
    results = {}
    for class_id, gradient in grads.items():
        methods = {}
        for name, fn in (("Grad-CAM", compute_gradcam), ("Grad-CAM++", compute_gradcam_pp)):
            cam = fn(acts, gradient)
            heatmap = resize_cam(cam["normalized_cam"], size).cpu().numpy().copy()
            methods[name] = {"heatmap": heatmap, "raw_map": cam["positive_cam"].cpu().numpy().copy()}
        occ = occlusion["targets"][class_id]
        methods["Occlusion Sensitivity"] = {"heatmap": occ["normalized_map"], "raw_map": occ["positive_map"],
                                            "signed_map": occ["signed_map"], "probability_map": occ["probability_map"]}
        for result in methods.values():
            heatmap = result["heatmap"]
            if heatmap.shape != size or not np.isfinite(heatmap).all() or not ((heatmap >= 0) & (heatmap <= 1)).all():
                raise ValueError("Invalid explanation map")
            result["degenerate"] = bool(np.ptp(heatmap) <= EPS)
        results[class_id] = methods
    return {"targets": results, "logits": occlusion["original_logits"],
            "scores": occlusion["original_scores"], "occlusion": occlusion}
