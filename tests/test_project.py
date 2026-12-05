from pathlib import Path
import sys
import io
import json

import pytest
import pandas as pd
import torch

from PIL import Image
from fastapi.testclient import TestClient


# ============================================================
# PROJECT SETUP
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path[:0] = [
    str(ROOT / "Project1_Backend"),
    str(ROOT / "Project3_Notebooks/src")
]

from main import create_app
from modeling import CLASSES, build_model
from data_pipeline import validate_raw, scan, clean_split

import data_pipeline


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def image_bytes():
    """Create a synthetic PNG image for API testing."""

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (64, 64),
        "white"
    ).save(buffer, "PNG")

    return buffer.getvalue()


# ============================================================
# TC01 - API INTEGRATION WITH CUSTOM CNN
# ============================================================

def test_api_real_cnn(tmp_path, monkeypatch):
    """
    Test API functionality using a real Custom CNN architecture
    with synthetic weights.

    This test verifies functionality, not classification accuracy.
    """

    torch.set_num_threads(2)

    path = tmp_path / "model.pth"

    torch.save(
        {
            "arch": "custom_cnn",
            "classes": list(CLASSES),
            "state_dict": build_model(
                "custom_cnn"
            ).state_dict()
        },
        path
    )

    monkeypatch.setenv(
        "ORAL_MODEL_PATH",
        str(path)
    )

    with TestClient(create_app()) as client:

        # Health endpoint
        health = client.get("/health")

        assert health.status_code == 200
        assert health.json()["model"] == "custom_cnn"

        # Classes endpoint
        classes = client.get("/classes")

        assert classes.status_code == 200
        assert len(classes.json()["classes"]) == 6

        # Valid image prediction
        response = client.post(
            "/predict",
            files={
                "file": (
                    "test.png",
                    image_bytes(),
                    "image/png"
                )
            }
        )

        assert response.status_code == 200

        data = response.json()

        assert len(data["scores"]) == 6

        assert abs(
            sum(x["score"] for x in data["scores"]) - 1
        ) < 1e-5

        # Invalid image
        response = client.post(
            "/predict",
            files={
                "file": (
                    "bad.png",
                    b"bad",
                    "image/png"
                )
            }
        )

        assert response.status_code == 400

        # Missing uploaded file
        response = client.post("/predict")

        assert response.status_code == 422

        # File exceeds 10 MiB
        response = client.post(
            "/predict",
            files={
                "file": (
                    "big.png",
                    b"x" * (10 * 1024 * 1024 + 1),
                    "image/png"
                )
            }
        )

        assert response.status_code == 413


# ============================================================
# TC02 - DATASET LAYOUT, DUPLICATE REMOVAL AND SPLIT
# ============================================================

def test_layout_and_split(tmp_path, monkeypatch):
    """
    Verify dataset structure, exact duplicate removal
    and stratified data splitting.
    """

    monkeypatch.setattr(
        data_pipeline,
        "ROOT",
        tmp_path / "project"
    )

    raw = data_pipeline.ROOT / "data/raw"

    # Create synthetic dataset
    for j, label in enumerate(CLASSES):

        folder = raw / label / "original"
        folder.mkdir(parents=True)

        for i in range(20):

            Image.new(
                "RGB",
                (16, 16),
                (j * 30, i * 5, 20)
            ).save(folder / f"{i}.png")

        # Create one duplicate per class
        (folder / "duplicate.png").write_bytes(
            (folder / "0.png").read_bytes()
        )

    # Validate dataset layout
    assert set(
        map(len, validate_raw().values())
    ) == {21}

    # Scan and clean dataset
    df, invalid = scan()

    manifest, removed = clean_split(df)

    assert len(df) == 126
    assert len(manifest) == 120
    assert len(removed) == 6

    assert invalid.empty

    # Ensure exact duplicates are removed
    assert manifest.sha256.is_unique

    # Ensure all three splits exist
    assert set(manifest.split) == {
        "train",
        "val",
        "test"
    }

    # Ensure every split contains all six classes
    assert all(
        set(group.label) == set(CLASSES)
        for _, group in manifest.groupby("split")
    )


# ============================================================
# TC03 - TRAINING AND EVALUATION PIPELINE
# ============================================================

def test_train_eval_export(tmp_path):
    """
    Verify that the training and evaluation pipeline works
    with a small synthetic dataset.

    Model comparison must reject incomplete experiments.
    """

    from training import run_experiment, compare

    torch.set_num_threads(2)

    root = tmp_path / "Project3_Notebooks"

    raw = root / "data/raw"
    processed = root / "data/processed"

    processed.mkdir(parents=True)

    rows = []

    # Create synthetic train, validation and test images
    for j, cls in enumerate(CLASSES):

        folder = raw / cls
        folder.mkdir(parents=True)

        for i, split in enumerate(
            ("train", "val", "test")
        ):

            path = folder / f"{split}.png"

            Image.new(
                "RGB",
                (64, 64),
                (j * 30, i * 60, 10)
            ).save(path)

            rows.append(
                {
                    "path": f"{cls}/{path.name}",
                    "label": cls,
                    "class_id": j,
                    "sha256": f"{j}-{i}",
                    "split": split
                }
            )

    # Save synthetic manifest
    pd.DataFrame(rows).to_csv(
        processed / "manifest.csv",
        index=False
    )

    # Run one training epoch
    result = run_experiment(
        "custom_cnn",
        epochs=1,
        batch=6,
        pretrained=False,
        root=root
    )

    # Validate evaluation results
    assert 0 <= result["test_macro_f1"] <= 1

    assert (
        root
        / "results/custom_cnn/confusion_matrix.png"
    ).is_file()

    # Incomplete experiments must not be compared
    with pytest.raises(FileNotFoundError):
        compare(root)


# ============================================================
# TC04 - REJECT INVALID DATASET STRUCTURE
# ============================================================

def test_reject_augmented_and_missing_classes(tmp_path):
    """
    Verify that dataset validation rejects unexpected
    augmentation folders and missing class directories.
    """

    # Create six valid class directories
    for cls in CLASSES:

        folder = tmp_path / cls
        folder.mkdir()

        Image.new(
            "RGB",
            (16, 16)
        ).save(folder / "image.png")

    # Create an unsupported augmentation folder
    augmented = tmp_path / "caries" / "augmented"

    augmented.mkdir()

    with pytest.raises(
        ValueError,
        match="augmented"
    ):
        validate_raw(tmp_path)

    augmented.rmdir()

    # Remove one expected class by renaming it
    (tmp_path / "ulcers").rename(
        tmp_path / "unknown"
    )

    with pytest.raises(
        ValueError,
        match="missing"
    ):
        validate_raw(tmp_path)


# ============================================================
# TC05 - OFFICIAL RESNET50 CHECKPOINT INTEGRATION
# ============================================================

def test_api_selected_resnet50(monkeypatch):
    """
    Verify that the API can load the selected ResNet50
    checkpoint and return a valid prediction response.

    The synthetic image is used for functionality testing only.
    """

    path = (
        ROOT
        / "Project1_Backend"
        / "models"
        / "selected_model.pth"
    )

    if not path.is_file():

        pytest.skip(
            "Selected model checkpoint is not available"
        )

    # Ensure the API uses the default selected checkpoint
    monkeypatch.delenv(
        "ORAL_MODEL_PATH",
        raising=False
    )

    with TestClient(create_app()) as client:

        # Validate model information
        health = client.get("/health")

        assert health.status_code == 200

        assert health.json()["status"] == "ok"

        assert health.json()["model"] == "resnet50"

        assert (
            health.json()["model_source"]
            == "new_experiment"
        )

        # Test inference using selected ResNet50
        response = client.post(
            "/predict",
            files={
                "file": (
                    "test.png",
                    image_bytes(),
                    "image/png"
                )
            }
        )

        assert response.status_code == 200

        data = response.json()
        scores = data["scores"]

        # Validate response structure
        assert data["model"] == "resnet50"

        assert data["model_source"] == "new_experiment"

        assert len(scores) == len(CLASSES)

        # Verify all classification labels
        assert {
            item["label"] for item in scores
        } == set(CLASSES)

        # Verify score range
        assert all(
            0 <= item["score"] <= 1
            for item in scores
        )

        # Verify softmax normalization
        assert abs(
            sum(item["score"] for item in scores) - 1
        ) < 1e-5

        # Verify scores are sorted in descending order
        assert scores == sorted(
            scores,
            key=lambda item: item["score"],
            reverse=True
        )

        # Verify the predicted class has the highest score
        assert data["prediction"] == scores[0]

        # Verify educational disclaimer
        assert "disclaimer" in data


# ============================================================
# TC06 - REJECT UNSUPPORTED IMAGE FORMAT
# ============================================================

def test_reject_unsupported_image(tmp_path, monkeypatch):
    """
    Verify that the API rejects a valid image file
    with an unsupported image format.
    """

    path = tmp_path / "model.pth"

    # Create a temporary model checkpoint
    torch.save(
        {
            "arch": "custom_cnn",
            "classes": list(CLASSES),
            "state_dict": build_model(
                "custom_cnn"
            ).state_dict()
        },
        path
    )

    monkeypatch.setenv(
        "ORAL_MODEL_PATH",
        str(path)
    )

    # Create an unsupported BMP image
    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (64, 64),
        "white"
    ).save(
        buffer,
        format="BMP"
    )

    with TestClient(create_app()) as client:

        response = client.post(
            "/predict",
            files={
                "file": (
                    "test.bmp",
                    buffer.getvalue(),
                    "image/bmp"
                )
            }
        )

        # Unsupported Media Type
        assert response.status_code == 415

        assert response.json()["detail"] == (
            "Only JPEG, PNG, WEBP supported"
        )


# ============================================================
# TC07 - REMOVE CONFLICTING IMAGE LABELS
# ============================================================

def test_remove_conflicting_labels(tmp_path):
    """
    Verify that all exact-content duplicate images with
    conflicting class labels are removed from the dataset.
    """

    raw = tmp_path / "raw"

    # Create 120 unique synthetic images
    for j, label in enumerate(CLASSES):

        folder = raw / label
        folder.mkdir(parents=True)

        for i in range(20):

            Image.new(
                "RGB",
                (16, 16),
                (j * 30, i * 5, 20)
            ).save(folder / f"{i}.png")

    # Create an identical image in another class
    original = raw / "calculus" / "0.png"

    conflict = raw / "caries" / "conflict.png"

    conflict.write_bytes(
        original.read_bytes()
    )

    # Scan dataset
    df, invalid = scan(raw)

    assert invalid.empty
    assert len(df) == 121

    # Remove conflicting labels and split dataset
    manifest, removed = clean_split(df)

    assert len(manifest) == 119
    assert len(removed) == 2

    # Both conflicting images must be removed
    assert set(removed["path"]) == {
        "calculus/0.png",
        "caries/conflict.png"
    }

    # No exact duplicates should remain
    assert manifest.sha256.is_unique

    # Removed images must not appear in any split
    assert not manifest["path"].isin(
        removed["path"]
    ).any()

    # Ensure every split still contains all classes
    assert all(
        set(group.label) == set(CLASSES)
        for _, group in manifest.groupby("split")
    )


# ============================================================
# TC08 - MODEL COMPARISON AND BEST MODEL EXPORT
# ============================================================

def test_compare_and_export_best(tmp_path):
    """
    Verify model comparison, ranking by validation macro-F1,
    and exporting the selected model checkpoint.

    Synthetic metrics and dummy checkpoints are used
    exclusively for testing the selection and export logic.
    """

    from training import (
        compare,
        export_best,
        manifest_hash
    )

    root = tmp_path / "Project3_Notebooks"

    processed = root / "data/processed"
    processed.mkdir(parents=True)

    # Create a synthetic manifest
    (processed / "manifest.csv").write_text(
        "synthetic_test_manifest\n",
        encoding="utf-8"
    )

    digest = manifest_hash(root)

    model_dir = root / "models"
    model_dir.mkdir()

    # Synthetic validation scores
    validation_scores = {
        "custom_cnn": 0.40,
        "resnet50": 0.90,
        "crossvit_9_240": 0.80
    }

    # CrossViT deliberately has a higher synthetic test score
    # to verify that model selection uses validation macro-F1.
    test_scores = {
        "custom_cnn": 0.60,
        "resnet50": 0.85,
        "crossvit_9_240": 0.95
    }

    # Create synthetic experiment results
    for arch, val_f1 in validation_scores.items():

        out = root / "results" / arch
        out.mkdir(parents=True)

        test_score = test_scores[arch]

        result = {
            "arch": arch,
            "epochs": 10,
            "batch": 16,
            "lr": 0.0001,
            "seed": 42,
            "pretrained": arch != "custom_cnn",
            "manifest_sha256": digest,
            "val_macro_f1": val_f1,
            "test_accuracy": test_score,
            "test_macro_precision": test_score,
            "test_macro_recall": test_score,
            "test_macro_f1": test_score
        }

        (out / "metrics.json").write_text(
            json.dumps(result),
            encoding="utf-8"
        )

        # Dummy checkpoint for testing export logic
        torch.save(
            {"arch": arch},
            model_dir / f"{arch}.pth"
        )

    # Compare all three models
    comparison = compare(root)

    assert len(comparison) == 3

    # Verify model ranking by validation macro-F1
    assert comparison["arch"].tolist() == [
        "resnet50",
        "crossvit_9_240",
        "custom_cnn"
    ]

    assert comparison.iloc[0]["arch"] == "resnet50"

    # Verify generated comparison files
    assert (
        root / "results/model_comparison.csv"
    ).is_file()

    assert (
        root / "results/model_comparison.png"
    ).is_file()

    # Export the selected model
    exported = export_best(root)

    expected_path = (
        root.parent
        / "Project1_Backend"
        / "models"
        / "selected_model.pth"
    )

    # Verify exported checkpoint
    assert exported == expected_path

    assert exported.is_file()

    assert exported.name == "selected_model.pth"

    # Verify the checkpoint content is unchanged
    assert exported.read_bytes() == (
        model_dir / "resnet50.pth"
    ).read_bytes()

    checkpoint = torch.load(
        exported,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["arch"] == "resnet50"