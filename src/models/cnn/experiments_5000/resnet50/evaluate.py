# This file evaluates the trained ResNet50 model on the selected 5000-sample dataset split.
# It loads the saved best_model checkpoint

from pathlib import Path
import sys
import json
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    recall_score,
    confusion_matrix,
    classification_report,
)


CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[5]
EXPERIMENT_DIR = CURRENT_FILE.parents[1]

sys.path.append(str(EXPERIMENT_DIR))

from cnn_dataset_5000 import FTWCNNDataset5000
from model import ResNet50Classifier


def find_existing_file(candidates, file_label):
    # Try multiple possible file locations and return the first existing one
    for path in candidates:
        if path.exists():
            return path

    candidate_text = "\n".join([f"  - {p}" for p in candidates])
    raise FileNotFoundError(
        f"{file_label} not found. Checked these paths:\n{candidate_text}"
    )


# Choose which file to evaluate
SPLIT_TO_EVALUATE = "test"

DATA_ROOT = PROJECT_ROOT / "ftwsubset_final"

MODEL_DIR = PROJECT_ROOT / "models" / "experiments_5000" / "resnet50"
CHECKPOINT_PATH = MODEL_DIR / "best_model.pth"

OUTPUT_DIR = MODEL_DIR / "evaluation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 3
BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
NUM_WORKERS = 0
RANDOM_SEED = 42
PRETRAINED = False


# Select the correct CSV file based on the split being evaluated
if SPLIT_TO_EVALUATE == "train":
    CSV_PATH = find_existing_file(
        [
            EXPERIMENT_DIR / "split" / "train_5000.csv",
            PROJECT_ROOT / "data" / "split" / "train_5000.csv",
        ],
        "Train CSV",
    )

elif SPLIT_TO_EVALUATE in ["validation", "val"]:
    CSV_PATH = find_existing_file(
        [
            EXPERIMENT_DIR / "split" / "validation_5000.csv",
            EXPERIMENT_DIR / "split" / "val_5000.csv",
            PROJECT_ROOT / "data" / "split" / "validation_5000.csv",
            PROJECT_ROOT / "data" / "split" / "val_5000.csv",
        ],
        "Validation CSV",
    )

elif SPLIT_TO_EVALUATE == "test":
    CSV_PATH = find_existing_file(
        [
            EXPERIMENT_DIR / "split" / "test_5000.csv",
            PROJECT_ROOT / "data" / "split" / "test_5000.csv",
        ],
        "Test CSV",
    )

else:
    raise ValueError(
        "SPLIT_TO_EVALUATE must be one of: train, validation, val, test"
    )


def set_seed(seed):
    # Fix random seeds to make evaluation behavior more reproducible
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    # Use GPU if available, fasten the speed 
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def evaluate(model, dataloader, criterion, device):
    # Set model to evaluation mode 
    model.eval()

    total_samples = len(dataloader.dataset)
    processed_samples = 0

    running_loss = 0.0

    all_labels = []
    all_preds = []
    all_chip_ids = []
    all_countries = []

    # Disable gradient calculation because evaluation does not update model weights
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images, labels, chip_ids, countries = batch

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            preds = torch.argmax(outputs, dim=1)

            running_loss += loss.item() * images.size(0)

            all_labels.extend(labels.detach().cpu().numpy())
            all_preds.extend(preds.detach().cpu().numpy())
            all_chip_ids.extend(chip_ids)
            all_countries.extend(countries)

            processed_samples += images.size(0)
            remaining_samples = total_samples - processed_samples

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(dataloader):
                print(
                    f"Evaluation batch {batch_idx + 1}/{len(dataloader)} "
                    f"| tested: {processed_samples}/{total_samples} "
                    f"| remaining: {remaining_samples}"
                )

    epoch_loss = running_loss / total_samples

    # Calculate overall and class-balanced evaluation metrics
    accuracy = accuracy_score(all_labels, all_preds)

    macro_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
        labels=list(range(NUM_CLASSES)),
        zero_division=0,
    )

    weighted_f1 = f1_score(
        all_labels,
        all_preds,
        average="weighted",
        labels=list(range(NUM_CLASSES)),
        zero_division=0,
    )

    balanced_acc = balanced_accuracy_score(all_labels, all_preds)

    per_class_recall = recall_score(
        all_labels,
        all_preds,
        average=None,
        labels=list(range(NUM_CLASSES)),
        zero_division=0,
    )

    conf_mat = confusion_matrix(
        all_labels,
        all_preds,
        labels=list(range(NUM_CLASSES)),
    )

    report_dict = classification_report(
        all_labels,
        all_preds,
        labels=list(range(NUM_CLASSES)),
        target_names=[f"cluster_{i}" for i in range(NUM_CLASSES)],
        zero_division=0,
        output_dict=True,
    )

    # Store both summary metrics and row-level prediction outputs
    results = {
        "loss": epoch_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_acc,
        "per_class_recall": per_class_recall.tolist(),
        "confusion_matrix": conf_mat.tolist(),
        "chip_ids": all_chip_ids,
        "countries": all_countries,
        "labels": all_labels,
        "predictions": all_preds,
        "classification_report": report_dict,
    }

    return results


def main():
    set_seed(RANDOM_SEED)

    device = get_device()

    print("\n" + "=" * 70)
    print("Evaluating ResNet50 on full 5000 dataset")
    print("=" * 70)
    print("Project root:", PROJECT_ROOT)
    print("Experiment dir:", EXPERIMENT_DIR)
    print("CSV path:", CSV_PATH)
    print("Data root:", DATA_ROOT)
    print("Model dir:", MODEL_DIR)
    print("Checkpoint path:", CHECKPOINT_PATH)
    print("Output dir:", OUTPUT_DIR)
    print("Split:", SPLIT_TO_EVALUATE)
    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    # Build the dataset and DataLoader for the selected split
    dataset = FTWCNNDataset5000(
        csv_path=CSV_PATH,
        data_root=DATA_ROOT,
        label_col="cluster",
        use_window_a=True,
        use_window_b=True,
        return_metadata=True,
        normalize=True,
        image_size=IMAGE_SIZE,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    # Check input shape so the ResNet50 model can be built with the correct channel number
    sample_image, sample_label, sample_chip_id, sample_country = dataset[0]
    in_channels = sample_image.shape[0]

    print("\nInput check")
    print("-" * 70)
    print("Sample image shape:", sample_image.shape)
    print("Input channels:", in_channels)
    print("Sample label:", sample_label.item())
    print("Sample chip_id:", sample_chip_id)
    print("Sample country:", sample_country)

    model = ResNet50Classifier(
        in_channels=in_channels,
        num_classes=NUM_CLASSES,
        pretrained=PRETRAINED,
    ).to(device)

    # Load the trained model weights from the saved checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("\nLoaded checkpoint")
    print("-" * 70)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Best validation macro-F1:", checkpoint.get("best_val_macro_f1"))

    criterion = nn.CrossEntropyLoss()

    results = evaluate(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
    )

    print("\nEvaluation summary")
    print("-" * 70)
    print(f"Split: {SPLIT_TO_EVALUATE}")
    print(f"Loss: {results['loss']:.4f}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro-F1: {results['macro_f1']:.4f}")
    print(f"Weighted-F1: {results['weighted_f1']:.4f}")
    print(f"Balanced accuracy: {results['balanced_accuracy']:.4f}")
    print("Per-class recall:", results["per_class_recall"])
    print("Confusion matrix:")
    print(np.array(results["confusion_matrix"]))

    # Save chip-level predictions so errors can be analyzed later by country or cluster
    prediction_df = pd.DataFrame(
        {
            "chip_id": results["chip_ids"],
            "country": results["countries"],
            "true_label": results["labels"],
            "predicted_label": results["predictions"],
        }
    )

    prediction_path = OUTPUT_DIR / f"{SPLIT_TO_EVALUATE}_predictions.csv"
    metrics_path = OUTPUT_DIR / f"{SPLIT_TO_EVALUATE}_metrics.json"
    report_csv_path = OUTPUT_DIR / f"{SPLIT_TO_EVALUATE}_classification_report.csv"

    prediction_df.to_csv(prediction_path, index=False)

    # Save summary metrics separately in JSON format
    metrics_to_save = {
        "split": SPLIT_TO_EVALUATE,
        "csv_path": str(CSV_PATH),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "loss": results["loss"],
        "accuracy": results["accuracy"],
        "macro_f1": results["macro_f1"],
        "weighted_f1": results["weighted_f1"],
        "balanced_accuracy": results["balanced_accuracy"],
        "per_class_recall": results["per_class_recall"],
        "confusion_matrix": results["confusion_matrix"],
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_val_macro_f1": checkpoint.get("best_val_macro_f1"),
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics_to_save, f, indent=4)

    # Save the full precision/recall/F1 classification report as a CSV
    report_df = pd.DataFrame(results["classification_report"]).transpose()
    report_df.to_csv(report_csv_path)

    print("\nSaved evaluation outputs")
    print("-" * 70)
    print("Saved predictions to:", prediction_path)
    print("Saved metrics to:", metrics_path)
    print("Saved classification report to:", report_csv_path)


if __name__ == "__main__":
    main()