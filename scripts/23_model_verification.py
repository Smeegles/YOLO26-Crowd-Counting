# -*- coding: utf-8 -*-
"""
@author: Kyle D Dattoo
Verify all pretrained and custom YOLO26 models.

Checks:
    - Model file availability
    - Custom checkpoint SHA-256 integrity
    - Model loading
    - Person class availability
    - Model parameter count
    - GPU inference
    - Successful verification of all six models

No model training is performed.
"""

# ============================================================
# 1. Imports
# ============================================================

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# 2. Configuration
# ============================================================

PRETRAINED_DIRECTORY = Path(
    r"D:\YOLO26\models\pretrained"
)

CUSTOM_DIRECTORY = Path(
    r"D:\YOLO26\models\custom\20261214_132954"
)

TRAINING_DIRECTORY = Path(
    r"D:\YOLO26\runs\training\full\20261214_132954"
)

OUTPUT_DIRECTORY = Path(
    r"D:\YOLO26\runs\evaluation\model_verification"
)

IMAGE_SIZE = 640
DEVICE = 0

MODEL_CONFIGURATIONS = [
    (
        "pretrained_nano",
        PRETRAINED_DIRECTORY / "yolo26n.pt",
    ),
    (
        "pretrained_small",
        PRETRAINED_DIRECTORY / "yolo26s.pt",
    ),
    (
        "pretrained_medium",
        PRETRAINED_DIRECTORY / "yolo26m.pt",
    ),
    (
        "custom_nano",
        CUSTOM_DIRECTORY / "yolo26n_crowdhuman_40ep_best.pt",
    ),
    (
        "custom_small",
        CUSTOM_DIRECTORY / "yolo26s_crowdhuman_40ep_best.pt",
    ),
    (
        "custom_medium",
        CUSTOM_DIRECTORY / "yolo26m_crowdhuman_40ep_best.pt",
    ),
]


# ============================================================
# 3. File integrity function
# ============================================================

def calculate_sha256(file_path):
    """Calculate the SHA-256 hash of a model file."""

    file_hash = hashlib.sha256()

    with file_path.open("rb") as model_file:
        for data_block in iter(
            lambda: model_file.read(1024 * 1024),
            b"",
        ):
            file_hash.update(data_block)

    return file_hash.hexdigest()


# ============================================================
# 4. Load recorded custom model hashes
# ============================================================

def load_expected_hashes():
    """Read the hashes recorded during full training."""

    summary_path = (
        TRAINING_DIRECTORY
        / "combined_training_summary.json"
    )

    with summary_path.open("r", encoding="utf-8") as summary_file:
        training_summaries = json.load(summary_file)

    expected_hashes = {}

    for summary in training_summaries:
        model_name = "custom_" + summary["model"]

        expected_hashes[model_name] = (
            summary["exported_model_sha256"]
        )

    return expected_hashes


# ============================================================
# 5. Individual model verification
# ============================================================

def verify_model(model_name, model_path, expected_hashes):
    """Load and test one YOLO26 model."""

    print("\n" + "=" * 65)
    print(f"Verifying: {model_name}")
    print("=" * 65)

    model = None
    prediction_results = None

    verification = {
        "model": model_name,
        "model_path": str(model_path),
        "successful": False,
    }

    try:
        # Check 1: Model file exists.

        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        file_size = model_path.stat().st_size
        file_hash = calculate_sha256(model_path)

        verification["file_size_bytes"] = file_size
        verification["sha256"] = file_hash

        print("File exists: PASS")
        print(f"File size: {file_size / 1024**2:.3f} MiB")

        # Check 2: Verify custom model integrity.

        if model_name.startswith("custom_"):
            expected_hash = expected_hashes[model_name]

            if file_hash != expected_hash:
                raise ValueError("Checkpoint hash mismatch.")

            verification["export_hash_matches"] = True

            print("Export hash: PASS")

        else:
            verification["export_hash_matches"] = None

        # Check 3: Load the model.

        model = YOLO(str(model_path))

        print("Model loading: PASS")

        # Check 4: Verify the person class.

        class_names = model.names
        number_of_classes = len(class_names)

        if class_names.get(0) != "person":
            raise ValueError("Class 0 is not person.")

        if model_name.startswith("custom_"):
            expected_class_count = 1
        else:
            expected_class_count = 80

        if number_of_classes != expected_class_count:
            raise ValueError("Unexpected number of classes.")

        verification["number_of_classes"] = number_of_classes

        print("Person class: PASS")
        print(f"Number of classes: {number_of_classes}")

        # Record model complexity before inference fusion.

        parameter_count = sum(
            parameter.numel()
            for parameter in model.model.parameters()
        )

        verification["parameter_count"] = parameter_count

        print(f"Parameters: {parameter_count:,}")

        # Check 5: Perform GPU inference.

        test_image = np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE, 3),
            dtype=np.uint8,
        )

        prediction_results = model.predict(
            source=test_image,
            device=DEVICE,
            imgsz=IMAGE_SIZE,
            classes=[0],
            conf=0.25,
            max_det=500,
            quantize=32,
            verbose=False,
        )

        torch.cuda.synchronize()

        if len(prediction_results) != 1:
            raise ValueError("Unexpected prediction result count.")

        # Inspect the actual prediction backend rather than
        # the original checkpoint model.
        
        inference_backend = model.predictor.model
        
        backend_device = torch.device(inference_backend.device)
        
        actual_device = str(backend_device)
        
        # Inspect the precision of the inference backend.
        
        backend_uses_fp16 = bool(inference_backend.fp16)
        
        if backend_uses_fp16:
            actual_dtype = "torch.float16"
        else:
            actual_dtype = "torch.float32"
        
        # Verify that the prediction backend uses CUDA.
        
        if backend_device.type != "cuda":
            raise RuntimeError(
                f"Inference backend is running on {actual_device}."
            )
        
        # Verify the configured inference precision.
        
        if backend_uses_fp16:
            raise RuntimeError(
                "Inference backend is using FP16 instead of FP32."
            )
        
        # Independently inspect the prediction tensor device.
        
        prediction_device = prediction_results[0].boxes.data.device
        
        verification["prediction_device"] = str(prediction_device)
        
        print(f"Prediction tensor device: {prediction_device}")

        verification["actual_device"] = actual_device
        verification["actual_dtype"] = actual_dtype

        verification["test_detection_count"] = len(
            prediction_results[0].boxes
        )

        verification["successful"] = True

        print("GPU inference: PASS")
        print(f"Actual device: {actual_device}")
        print(f"Actual precision: {actual_dtype}")
        print("MODEL VERIFICATION SUCCESSFUL")

    except Exception as error:
        verification["error"] = str(error)

        print(f"VERIFICATION FAILED: {error}")

    finally:
        # Release memory before loading the next model.

        del prediction_results
        del model

        gc.collect()
        torch.cuda.empty_cache()

    return verification


# ============================================================
# 6. Main verification sequence
# ============================================================

def main():
    """Verify all six models and save the results."""

    print("=" * 65)
    print("YOLO26 MODEL VERIFICATION")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print(f"PyTorch: {torch.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    expected_hashes = load_expected_hashes()

    verification_results = []

    for model_name, model_path in MODEL_CONFIGURATIONS:
        result = verify_model(
            model_name,
            model_path,
            expected_hashes,
        )

        verification_results.append(result)

    successful_models = sum(
        result["successful"]
        for result in verification_results
    )

    summary = {
        "requested_models": len(MODEL_CONFIGURATIONS),
        "successful_models": successful_models,
        "pytorch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(DEVICE),
        "models": verification_results,
    }

    output_path = (
        OUTPUT_DIRECTORY
        / "model_verification_summary.json"
    )

    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL VERIFICATION RESULTS")
    print("=" * 65)

    for result in verification_results:
        status = "PASS" if result["successful"] else "FAIL"

        print(f"{result['model']}: {status}")

    print(
        f"\nSuccessful models: "
        f"{successful_models}/{len(MODEL_CONFIGURATIONS)}"
    )

    print(f"Results saved to: {output_path}")

    if successful_models == len(MODEL_CONFIGURATIONS):
        print("\nALL SIX MODELS VERIFIED SUCCESSFULLY.")
    else:
        raise RuntimeError("One or more models failed verification.")


# ============================================================
# 7. Script entry point
# ============================================================

if __name__ == "__main__":
    main()