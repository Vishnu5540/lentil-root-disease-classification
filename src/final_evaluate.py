
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.dataset import create_dataloaders
from src.models import create_model


MODEL_NAMES = [
    "resnet50",
    "efficientnet_b0",
    "densenet201",
    "vit_b_16",
]

CLASS_NAMES = [
    "Resistant",
    "Partially Resistant",
    "Susceptible",
]


def main():
    with open("configs/training_config.json") as f:
        config = json.load(f)

    manifest = config["manifest"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    loaders = create_dataloaders(config)
    test_loader = loaders["test"]

    expected_count = 467
    if len(test_loader.dataset) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} test images, "
            f"found {len(test_loader.dataset)}. Stopping."
        )

    if test_loader.dataset.augment:
        raise RuntimeError("Test augmentation must be disabled.")

    actual_counts = {
        name: sum(
            row["class_name"] == name
            for row in test_loader.dataset.rows
        )
        for name in CLASS_NAMES
    }
    expected_counts = {
        "Resistant": 184,
        "Partially Resistant": 106,
        "Susceptible": 177,
    }

    if actual_counts != expected_counts:
        raise RuntimeError(
            f"Unexpected test class distribution: {actual_counts}"
        )

    output_dir = Path("experiments/final_test_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    all_results = {}

    for model_name in MODEL_NAMES:
        checkpoint_path = (
            Path("experiments") / model_name / "best_model.pth"
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        print(f"\nEvaluating {model_name}...")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if checkpoint["model_name"] != model_name:
            raise RuntimeError("Checkpoint model name mismatch.")

        if checkpoint["test_set_used"]:
            raise RuntimeError(
                f"{model_name} checkpoint reports prior test usage."
            )

        if checkpoint["config"]["manifest"] != manifest:
            raise RuntimeError("Checkpoint manifest mismatch.")

        model = create_model(
            model_name,
            pretrained=False,
            num_classes=config["num_classes"],
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        predictions = []
        labels_all = []
        probabilities = []

        with torch.inference_mode():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)

                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)

                predictions.extend(
                    outputs.argmax(dim=1).cpu().tolist()
                )
                probabilities.extend(probs.cpu().tolist())
                labels_all.extend(labels.tolist())

        predictions = np.asarray(predictions)
        labels_all = np.asarray(labels_all)
        probabilities = np.asarray(probabilities)

        if len(predictions) != expected_count:
            raise RuntimeError("Unexpected prediction count.")

        accuracy = accuracy_score(labels_all, predictions)

        precision, recall, macro_f1, _ = (
            precision_recall_fscore_support(
                labels_all,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        )

        _, _, weighted_f1, _ = precision_recall_fscore_support(
            labels_all,
            predictions,
            labels=[0, 1, 2],
            average="weighted",
            zero_division=0,
        )

        per_class = classification_report(
            labels_all,
            predictions,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )

        cm = confusion_matrix(
            labels_all,
            predictions,
            labels=[0, 1, 2],
        )

        y_binary = label_binarize(
            labels_all,
            classes=[0, 1, 2],
        )

        auc_macro = roc_auc_score(
            y_binary,
            probabilities,
            average="macro",
            multi_class="ovr",
        )

        result = {
            "model": model_name,
            "checkpoint_epoch": checkpoint["epoch"],
            "test_samples": len(labels_all),
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "roc_auc_macro_ovr": float(auc_macro),
            "confusion_matrix": cm.tolist(),
            "per_class_metrics": per_class,
        }

        all_results[model_name] = {
            "result": result,
            "labels": labels_all.tolist(),
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist(),
        }

        summary.append({
            key: result[key]
            for key in [
                "model",
                "checkpoint_epoch",
                "test_samples",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
                "roc_auc_macro_ovr",
            ]
        })

        print(
            f"Accuracy: {accuracy:.4f} | "
            f"Macro-F1: {macro_f1:.4f} | "
            f"ROC-AUC: {auc_macro:.4f}"
        )

        del model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with (output_dir / "all_model_results.json").open("w") as f:
        json.dump(all_results, f, indent=4)

    with (output_dir / "comparison.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nFINAL TEST COMPARISON")
    for row in summary:
        print(
            f"{row['model']:18s} "
            f"Accuracy={row['accuracy']:.4f} "
            f"Macro-F1={row['macro_f1']:.4f} "
            f"AUC={row['roc_auc_macro_ovr']:.4f}"
        )

    print("\nResults saved in:", output_dir)


if __name__ == "__main__":
    main()
