import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.dataset import create_dataloaders
from src.models import create_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, loader, criterion, device, max_batches=None):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    predictions_all = []
    labels_all = []

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions_all.extend(outputs.argmax(1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())

    accuracy = accuracy_score(labels_all, predictions_all)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        labels_all,
        predictions_all,
        average="macro",
        zero_division=0,
    )

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "confusion_matrix": confusion_matrix(
            labels_all, predictions_all, labels=[0, 1, 2]
        ).tolist(),
        "samples": total_samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        choices=["resnet50", "efficientnet_b0", "densenet201", "vit_b_16", "densenet201_cbam", "swin_t"],
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--loop-test", action="store_true")
    args = parser.parse_args()

    with open("configs/training_config.json") as f:
        config = json.load(f)

    set_seed(config["random_seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", args.model)

    loaders = create_dataloaders(config)
    train_loader = loaders["train"]
    val_loader = loaders["validation"]

    model = create_model(
        args.model,
        pretrained=config["pretrained"],
        num_classes=config["num_classes"],
    ).to(device)

    # Calculate balanced class weights from training data only.
    class_counts = Counter(
        row["class_name"] for row in train_loader.dataset.rows
    )
    total = sum(class_counts.values())
    class_weights = [
        total / (config["num_classes"] * class_counts[name])
        for name in config["class_names"]
    ]
    class_weights = torch.tensor(
        class_weights, dtype=torch.float32, device=device
    )

    print("Training class counts:", dict(class_counts))
    print("Class weights:", [round(x, 4) for x in class_weights.tolist()])

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    scaler = torch.amp.GradScaler("cuda", enabled=True)

    epochs = args.epochs or config["epochs"]
    accumulation = config["gradient_accumulation_steps"]
    patience = config["early_stopping_patience"]

    if args.loop_test:
        output_dir = Path("experiments/pipeline_test") / f"{args.model}_loop"
    else:
        output_dir = Path("experiments") / args.model

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.csv"

    best_f1 = -1.0
    epochs_without_improvement = 0

    with log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(
            log_file,
            fieldnames=[
                "epoch", "train_loss", "val_loss", "val_accuracy",
                "val_macro_precision", "val_macro_recall", "val_macro_f1",
            ],
        )
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            samples_seen = 0
            optimizer.zero_grad(set_to_none=True)

            batches_this_epoch = min(
                len(train_loader),
                args.max_train_batches
                if args.max_train_batches is not None
                else len(train_loader),
            )

            print(f"\nEpoch {epoch}/{epochs}")

            for batch_index, (images, labels) in enumerate(train_loader):
                if batch_index >= batches_this_epoch:
                    break

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                # Correct scaling for the final incomplete accumulation group.
                group_start = (batch_index // accumulation) * accumulation
                group_size = min(
                    accumulation, batches_this_epoch - group_start
                )

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    scaled_loss = loss / group_size

                scaler.scale(scaled_loss).backward()

                should_step = (
                    (batch_index + 1) % accumulation == 0
                    or batch_index + 1 == batches_this_epoch
                )

                if should_step:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                batch_size = labels.size(0)
                running_loss += loss.item() * batch_size
                samples_seen += batch_size

                if (batch_index + 1) % 20 == 0:
                    print(
                        f"  Batch {batch_index + 1}/{batches_this_epoch} "
                        f"loss={loss.item():.4f}"
                    )

            train_loss = running_loss / samples_seen

            validation = evaluate(
                model,
                val_loader,
                criterion,
                device,
                max_batches=args.max_val_batches,
            )

            print(f"Train loss: {train_loss:.4f}")
            print(f"Validation loss: {validation['loss']:.4f}")
            print(f"Validation accuracy: {validation['accuracy']:.4f}")
            print(f"Validation Macro-F1: {validation['macro_f1']:.4f}")

            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": validation["loss"],
                "val_accuracy": validation["accuracy"],
                "val_macro_precision": validation["macro_precision"],
                "val_macro_recall": validation["macro_recall"],
                "val_macro_f1": validation["macro_f1"],
            })
            log_file.flush()

            checkpoint = {
                "model_name": args.model,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "validation_metrics": validation,
                "class_weights": class_weights.cpu(),
                "config": config,
                "test_set_used": False,
            }

            torch.save(checkpoint, output_dir / "last_checkpoint.pth")

            if validation["macro_f1"] > best_f1:
                best_f1 = validation["macro_f1"]
                epochs_without_improvement = 0
                torch.save(checkpoint, output_dir / "best_model.pth")

                with (output_dir / "best_validation_metrics.json").open("w") as f:
                    json.dump(validation, f, indent=4)

                print("New best checkpoint saved.")
            else:
                epochs_without_improvement += 1

            if not args.loop_test and epochs_without_improvement >= patience:
                print("Early stopping: validation Macro-F1 did not improve.")
                break

    print("\nTRAINING LOOP COMPLETED")
    print("Output directory:", output_dir)
    print("Best validation Macro-F1:", round(best_f1, 4))
    print("Test set used: NO")

    del model, optimizer, scaler
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
