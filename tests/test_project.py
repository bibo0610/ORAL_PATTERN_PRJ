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
# TC05 - OFFICIAL RESNET50 V2 CHECKPOINT INTEGRATION
# ============================================================

def test_api_selected_resnet50(monkeypatch):
    """
    Verify that the API loads the official ResNet50 V2
    checkpoint and returns consistent model information.

    Synthetic images are used for functionality testing,
    not classification accuracy evaluation.
    """

    import math

    path = (
        ROOT
        / "Project1_Backend"
        / "models"
        / "selected_model.pth"
    )

    metadata_path = (
        path.parent
        / "selected_model_metadata.json"
    )

    expected_checkpoint_hash = (
        "f0e01e792a06417d3540ffa03ea6cebe5"
        "71cd29425d6250d39116bb67585fcaf"
    )

    expected_manifest_hash = (
        "6a230fe5f382bc36e25e7d0cc55a81900"
        "85fb1ac7461ba313aa4cd7d5d808efd"
    )

    assert path.is_file(), "V2 checkpoint is missing"

    assert metadata_path.is_file(), "V2 metadata is missing"

    monkeypatch.delenv(
        "ORAL_MODEL_PATH",
        raising=False
    )

    with TestClient(create_app()) as client:

        # ----------------------------------------------------
        # 1. Health endpoint
        # ----------------------------------------------------

        response = client.get("/health")

        assert response.status_code == 200

        health = response.json()

        assert health["status"] == "ok"

        assert health["model"] == "resnet50"

        assert health["model_source"] == "new_experiment"

        assert health["model_version"] == "v2"

        assert health["dataset_version"] == "v2"

        assert health["metadata_verified"] is True

        assert health["device"] in ("cpu", "cuda")


        # ----------------------------------------------------
        # 2. Classes endpoint
        # ----------------------------------------------------

        response = client.get("/classes")

        assert response.status_code == 200

        classes = response.json()["classes"]

        assert len(classes) == len(CLASSES)

        assert [
            item["label"]
            for item in classes
        ] == list(CLASSES)

        assert [
            item["class_id"]
            for item in classes
        ] == list(range(len(CLASSES)))


        # ----------------------------------------------------
        # 3. Model information endpoint
        # ----------------------------------------------------

        response = client.get("/model-info")

        assert response.status_code == 200

        info = response.json()

        assert info["model"] == "resnet50"

        assert info["model_version"] == "v2"

        assert info["dataset_version"] == "v2"

        assert info["metadata_verified"] is True

        assert (
            info["checkpoint_sha256"]
            == expected_checkpoint_hash
        )

        assert (
            info["manifest_sha256"]
            == expected_manifest_hash
        )

        assert info["parameters"] == 23520326

        assert info["num_classes"] == 6


        # ----------------------------------------------------
        # 4. Model selection validation
        # ----------------------------------------------------

        selection = info["selection"]

        assert selection["metric"] == "val_macro_f1"

        assert selection["best_epoch"] == 9

        assert selection["runner_up"] == "crossvit_9_240"

        assert (
            selection["test_metrics_used_for_selection"]
            is False
        )

        assert math.isclose(
            selection["value"],
            0.9254691611581708,
            abs_tol=1e-8
        )


        # ----------------------------------------------------
        # 5. Experimental metrics validation
        # ----------------------------------------------------

        evaluation = info["evaluation"]

        expected_metrics = {
            "val_macro_f1": 0.9254691611581708,
            "test_accuracy": 0.9617590822179732,
            "test_macro_precision": 0.9386562925744825,
            "test_macro_recall": 0.8951401951401952,
            "test_macro_f1": 0.9122181100208299
        }

        for metric, expected in expected_metrics.items():

            assert math.isclose(
                evaluation[metric],
                expected,
                abs_tol=1e-8
            )

        assert evaluation["correct_predictions"] == 503

        assert evaluation["incorrect_predictions"] == 20

        assert evaluation["test_images"] == 523


        # ----------------------------------------------------
        # 6. Prediction endpoint
        # ----------------------------------------------------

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

        assert data["model"] == "resnet50"

        assert data["model_source"] == "new_experiment"

        assert data["model_version"] == "v2"

        assert data["dataset_version"] == "v2"

        assert len(scores) == len(CLASSES)


        # ----------------------------------------------------
        # 7. Prediction score validation
        # ----------------------------------------------------

        assert {
            item["label"]
            for item in scores
        } == set(CLASSES)

        assert {
            item["class_id"]
            for item in scores
        } == set(range(len(CLASSES)))

        assert all(
            0 <= item["score"] <= 1
            for item in scores
        )

        assert abs(
            sum(item["score"] for item in scores) - 1
        ) < 1e-5

        assert scores == sorted(
            scores,
            key=lambda item: item["score"],
            reverse=True
        )

        assert data["prediction"] == scores[0]


        # ----------------------------------------------------
        # 8. Cross-endpoint consistency
        # ----------------------------------------------------

        for field in (
            "model",
            "model_source",
            "model_version",
            "dataset_version"
        ):

            assert (
                health[field]
                == info[field]
                == data[field]
            )


        # ----------------------------------------------------
        # 9. Research disclaimer
        # ----------------------------------------------------

        assert data["disclaimer"] == info["disclaimer"]

        disclaimer = data["disclaimer"].lower()

        assert "not a medical diagnosis" in disclaimer

        assert "no healthy or unknown class" in disclaimer

        assert "not calibrated" in disclaimer


        # ----------------------------------------------------
        # 10. API version validation
        # ----------------------------------------------------

        response = client.get("/openapi.json")

        assert response.status_code == 200

        assert (
            response.json()["info"]["version"]
            == "3.0.0"
        )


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

# ============================================================
# TC09 - CHECKPOINT INTEGRITY VALIDATION
# ============================================================

def test_reject_checkpoint_hash_mismatch(
    tmp_path,
    monkeypatch
):
    """Reject a checkpoint with an invalid SHA-256 fingerprint."""

    from inference import OralClassifier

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

    metadata = {
        "arch": "custom_cnn",
        "classes": list(CLASSES),
        "model_version": "test",
        "dataset_version": "test",
        "checkpoint_sha256": "0" * 64,
        "manifest_sha256": None
    }

    metadata_path = (
        tmp_path / "model_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    monkeypatch.setenv(
        "ORAL_MODEL_PATH",
        str(path)
    )

    with pytest.raises(
        ValueError,
        match="Checkpoint SHA-256 mismatch"
    ):
        OralClassifier()

# ============================================================
# TC10 - MODEL METADATA VALIDATION
# ============================================================

def test_reject_inconsistent_metadata(
    tmp_path,
    monkeypatch
):
    """Reject inconsistent or incomplete model metadata."""

    from inference import (
        OralClassifier,
        file_sha256
    )

    path = tmp_path / "model.pth"

    manifest_hash = "a" * 64

    torch.save(
        {
            "arch": "custom_cnn",
            "classes": list(CLASSES),
            "state_dict": build_model(
                "custom_cnn"
            ).state_dict(),
            "config": {
                "manifest_sha256": manifest_hash
            }
        },
        path
    )

    metadata_path = (
        tmp_path / "model_metadata.json"
    )

    valid_metadata = {
        "arch": "custom_cnn",
        "classes": list(CLASSES),
        "model_version": "test",
        "dataset_version": "test",
        "checkpoint_sha256": file_sha256(path),
        "manifest_sha256": manifest_hash
    }

    monkeypatch.setenv(
        "ORAL_MODEL_PATH",
        str(path)
    )

    invalid_cases = [

        (
            {
                **valid_metadata,
                "arch": "resnet50"
            },
            "Metadata architecture mismatch"
        ),

        (
            {
                **valid_metadata,
                "classes": list(
                    reversed(CLASSES)
                )
            },
            "Metadata label order mismatch"
        ),

        (
            {
                **valid_metadata,
                "manifest_sha256": "b" * 64
            },
            "Dataset fingerprint mismatch"
        ),

        (
            {
                key: value

                for key, value
                in valid_metadata.items()

                if key != "dataset_version"
            },
            "Incomplete model metadata"
        )

    ]

    for metadata, expected_error in invalid_cases:

        metadata_path.write_text(
            json.dumps(metadata),
            encoding="utf-8"
        )

        with pytest.raises(
            ValueError,
            match=expected_error
        ):
            OralClassifier()

# ============================================================
# TC11 - DATASET V2 INTEGRITY VALIDATION
# ============================================================

def test_dataset_v2_integrity():
    """Verify frozen V2 manifests and group-based splitting."""

    from inference import file_sha256

    processed = (
        ROOT
        / "Project3_Notebooks"
        / "data"
        / "processed"
    )

    manifest_path = processed / "manifest_v2.csv"

    groups_path = (
        processed / "duplicate_groups_v2.csv"
    )

    expected_manifest_hash = (
        "6a230fe5f382bc36e25e7d0cc55a81900"
        "85fb1ac7461ba313aa4cd7d5d808efd"
    )

    expected_groups_hash = (
        "ef2cc3e76994b4ac0d03387ad48416c1"
        "c044f80d6cfac0cc9749801c77d92b2c"
    )

    # Validate file existence
    assert manifest_path.is_file()

    assert groups_path.is_file()

    # Validate frozen dataset fingerprints
    assert (
        file_sha256(manifest_path)
        == expected_manifest_hash
    )

    assert (
        file_sha256(groups_path)
        == expected_groups_hash
    )

    manifest = pd.read_csv(manifest_path)

    groups = pd.read_csv(groups_path)

    # Validate dataset size
    assert len(manifest) == 3499

    assert len(groups) == 3499

    assert groups["group_id"].nunique() == 2218

    # Validate unique image records
    assert manifest["path"].is_unique

    assert groups["path"].is_unique

    assert manifest["sha256"].is_unique

    assert set(manifest["path"]) == set(
        groups["path"]
    )

    # Validate dataset distribution
    expected_splits = {
        "train": 2450,
        "val": 526,
        "test": 523
    }

    assert (
        manifest["split"]
        .value_counts()
        .to_dict()
        == expected_splits
    )

    # Validate supported classes
    assert set(manifest["label"]) == set(CLASSES)

    assert all(
        set(group["label"]) == set(CLASSES)

        for _, group
        in manifest.groupby("split")
    )

    # Join group identifiers with authoritative split labels
    merged = manifest[
        ["path", "label", "split"]
    ].merge(
        groups[["path", "group_id"]],
        on="path",
        how="inner",
        validate="one_to_one"
    )

    assert len(merged) == 3499

    assert merged["group_id"].notna().all()

    # No group can appear in multiple dataset splits
    assert (
        merged.groupby("group_id")["split"]
        .nunique()
        .max()
        == 1
    )

    # No retained group can contain conflicting labels
    assert (
        merged.groupby("group_id")["label"]
        .nunique()
        .max()
        == 1
    )

    # Verify pairwise group disjointness
    train_groups = set(
        merged.loc[
            merged["split"] == "train",
            "group_id"
        ]
    )

    val_groups = set(
        merged.loc[
            merged["split"] == "val",
            "group_id"
        ]
    )

    test_groups = set(
        merged.loc[
            merged["split"] == "test",
            "group_id"
        ]
    )

    assert len(train_groups) == 1550

    assert len(val_groups) == 333

    assert len(test_groups) == 335

    assert train_groups.isdisjoint(val_groups)

    assert train_groups.isdisjoint(test_groups)

    assert val_groups.isdisjoint(test_groups)

# ============================================================
# TC12 - CUSTOM CHECKPOINT COMPATIBILITY
# ============================================================

def test_custom_checkpoint_without_metadata(
    tmp_path,
    monkeypatch
):
    """Custom checkpoints must not be incorrectly labelled V2."""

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

        response = client.get("/health")

        assert response.status_code == 200

        health = response.json()

        assert health["model"] == "custom_cnn"

        assert health["model_version"] == "unknown"

        assert health["dataset_version"] == "unknown"

        assert health["metadata_verified"] is False

        response = client.get("/model-info")

        assert response.status_code == 200

        info = response.json()

        assert info["model"] == "custom_cnn"

        assert info["model_version"] == "unknown"

        assert info["dataset_version"] == "unknown"

        assert info["metadata_verified"] is False

        assert info["selection"] is None

        assert info["evaluation"] is None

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

        assert data["model"] == "custom_cnn"

        assert data["model_version"] == "unknown"

        assert data["dataset_version"] == "unknown"

        assert len(data["scores"]) == 6

        assert abs(
            sum(
                item["score"]
                for item in data["scores"]
            ) - 1
        ) < 1e-5

# ============================================================
# TC13 - IMAGE RESOLUTION VALIDATION
# ============================================================

def test_reject_excessive_image_resolution():
    """Reject an image exceeding the 25 megapixel limit."""

    from main import MAX_BYTES, MAX_PIXELS

    # The classifier must never be called for an oversized image.
    class UnusedClassifier:

        def predict(self, image):

            pytest.fail(
                "Oversized image reached model inference"
            )

    buffer = io.BytesIO()

    width = 5001

    height = 5000

    assert width * height > MAX_PIXELS

    Image.new(
        "RGB",
        (width, height),
        "white"
    ).save(
        buffer,
        format="PNG"
    )

    data = buffer.getvalue()

    # Ensure rejection is caused by resolution, not file size.
    assert len(data) < MAX_BYTES

    with TestClient(
        create_app(factory=UnusedClassifier)
    ) as client:

        response = client.post(
            "/predict",
            files={
                "file": (
                    "oversized.png",
                    data,
                    "image/png"
                )
            }
        )

        assert response.status_code == 413

        assert response.json()["detail"] == (
            "Image exceeds 25 megapixels"
        )
