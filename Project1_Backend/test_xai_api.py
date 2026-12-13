"""Fast API/XAI smoke tests using a tiny GAP-linear model, not clinical data."""
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import numpy as np
import pytest
import torch
from torch import nn
from PIL import Image
from fastapi.testclient import TestClient
from main import create_app
from inference import CLASSES
from modeling import image_transform
from xai_service import EXPECTED_CHECKPOINT_SHA256


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer4 = nn.Sequential(nn.AvgPool2d(32), nn.Conv2d(3, 8, 1), nn.ReLU())
        self.fc = nn.Linear(8, 6)

    def forward(self, x):
        return self.fc(self.layer4(x).mean(dim=(2, 3)))


class TestClassifier:
    __test__ = False
    arch, source = "resnet50", "test"
    model_version = dataset_version = "v2"
    metadata_verified = True
    checkpoint_sha256 = EXPECTED_CHECKPOINT_SHA256
    device = torch.device("cpu")

    def __init__(self):
        torch.manual_seed(42)
        self.model = TinyModel().eval()
        self.transform = image_transform()

    def get_model_info(self):
        return {"model": self.arch}

    @torch.inference_mode()
    def predict(self, image):
        scores = self.model(self.transform(image).unsqueeze(0)).softmax(1)[0]
        i = int(scores.argmax())
        return {"prediction": {"class_id": i, "label": CLASSES[i], "score": float(scores[i])}}


@pytest.fixture(scope="module")
def client():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with TestClient(create_app(TestClassifier)) as c:
            yield c
    finally:
        torch.set_num_threads(old)


def files():
    rng = np.random.default_rng(42)
    image = Image.fromarray(rng.integers(0, 256, (240, 300, 3), dtype=np.uint8))
    buf = BytesIO()
    image.save(buf, format="PNG")
    return {"file": ("synthetic.png", buf.getvalue(), "image/png")}


@pytest.mark.parametrize("method", ["gradcam", "gradcam_pp", "occlusion"])
def test_explain_methods(client, method):
    prediction = client.post("/predict", files=files()).json()["prediction"]
    response = client.post("/explain", files=files(), data={"method": method, "target_class_id": 1})
    assert response.status_code == 200, response.text[:500]
    result = response.json()
    assert result["method"] == method and result["target"]["class_id"] == 1
    assert result["prediction"]["class_id"] == prediction["class_id"]
    assert abs(result["prediction"]["score"] - prediction["score"]) < 1e-6
    assert result["masked_evaluations"] == (169 if method == "occlusion" else 0)
    heatmap = np.asarray(result["attribution_map"])
    assert heatmap.shape == (224, 224) and np.isfinite(heatmap).all() and ((0 <= heatmap) & (heatmap <= 1)).all()
    for key in ("processed_image", "heatmap", "overlay"):
        with Image.open(BytesIO(base64.b64decode(result[key], validate=True))) as image:
            assert image.size == (224, 224) and image.format == "PNG"
    assert not client.app.state.classifier.model.layer4[-1]._forward_hooks


def test_default_target(client):
    result = client.post("/explain", files=files()).json()
    assert result["method"] == "gradcam" and result["target"] == result["prediction"]
    assert result["masked_evaluations"] == 0


@pytest.mark.parametrize("data", [{"method": "other"}, {"target_class_id": 6}, {"target_class_id": -1}, {"alpha": 1.5}])
def test_invalid_parameters(client, data):
    assert client.post("/explain", files=files(), data=data).status_code == 422


def test_invalid_image(client):
    assert client.post("/explain", files={"file": ("bad.png", b"bad", "image/png")}).status_code == 400


def test_system_routes(client):
    assert client.get("/health").status_code == 200
    assert len(client.get("/classes").json()["classes"]) == 6
    assert client.get("/model-info").status_code == 200
    assert client.get("/explanation-methods").json()["available"] is True


def test_concurrent_requests(client):
    def send(endpoint):
        return client.post(endpoint, files=files()).status_code
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(send, ["/predict", "/explain", "/predict", "/explain"])) == [200] * 4
    assert not client.app.state.classifier.model.layer4[-1]._forward_hooks
    assert all(p.grad is None and not p.requires_grad for p in client.app.state.classifier.model.parameters())


def test_unsupported_checkpoint():
    class Other(TestClassifier):
        checkpoint_sha256 = "not-the-frozen-model"
    with TestClient(create_app(Other)) as c:
        assert c.get("/explanation-methods").json()["available"] is False
        assert c.post("/explain", files=files()).status_code == 409
