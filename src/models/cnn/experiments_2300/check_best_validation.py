from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]

MODEL_NAMES = [
    "simple_cnn",
    "cnn_bn_dropout",
    "resnet18",
    "efficientnet_b0",
    "resnet50",
]

CLASS_NAMES = ["cluster_0", "cluster_1", "cluster_2"]
LABELS = [0, 1, 2]

summary_rows = []


for model_name in MODEL_NAMES:
    model_dir = (
        PROJECT_ROOT
        / "models"
        / "experiments_2300"
        / model_name
    )

    eval_dir = model_dir / "evaluation_results"

    metrics_path = eval_dir / "validation_metrics.json"
    pred_path = eval_dir / "validation_predictions.csv"

    print("\n" + "=" * 70)
    print(f"Model: {model_name}")
    print("=" * 70)

    if not metrics_path.exists():
        print("validation_metrics.json not found:", metrics_path)
        print("Run evaluate.py with SPLIT_TO_EVALUATE = 'validation' first.")
        continue

    if not pred_path.exists():
        print("validation_predictions.csv not found:", pred_path)
        print("Run evaluate.py with SPLIT_TO_EVALUATE = 'validation' first.")
        continue

    with open(metrics_path, "r") as f:
        saved_metrics = json.load(f)

    pred_df = pd.read_csv(pred_path)

    y_true = pred_df["true_label"]
    y_pred = pred_df["predicted_label"]

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        labels=LABELS,
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        labels=LABELS,
        zero_division=0,
    )

    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    print("Saved validation metrics from JSON")
    print("-" * 70)
    print("Accuracy:", round(saved_metrics.get("accuracy", accuracy), 4))
    print("Macro-F1:", round(saved_metrics.get("macro_f1", macro_f1), 4))
    print("Weighted-F1:", round(saved_metrics.get("weighted_f1", weighted_f1), 4))
    print("Balanced accuracy:", round(saved_metrics.get("balanced_accuracy", balanced_acc), 4))

    print("\nRecomputed validation metrics from predictions")
    print("-" * 70)
    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))
    print("Weighted-F1:", round(weighted_f1, 4))
    print("Balanced accuracy:", round(balanced_acc, 4))

    conf_mat = confusion_matrix(y_true, y_pred, labels=LABELS)

    print("\nConfusion matrix:")
    print(conf_mat)

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )

    print("\nPer-class precision / recall / F1")
    print("-" * 70)

    for class_name in CLASS_NAMES:
        print(
            f"{class_name} | "
            f"precision: {report[class_name]['precision']:.4f} | "
            f"recall: {report[class_name]['recall']:.4f} | "
            f"f1-score: {report[class_name]['f1-score']:.4f} | "
            f"support: {int(report[class_name]['support'])}"
        )

    summary_row = {
        "model": model_name,

        "val_accuracy": accuracy,
        "val_macro_f1": macro_f1,
        "val_weighted_f1": weighted_f1,
        "val_balanced_accuracy": balanced_acc,

        "cluster_0_precision": report["cluster_0"]["precision"],
        "cluster_0_recall": report["cluster_0"]["recall"],
        "cluster_0_f1": report["cluster_0"]["f1-score"],
        "cluster_0_support": report["cluster_0"]["support"],

        "cluster_1_precision": report["cluster_1"]["precision"],
        "cluster_1_recall": report["cluster_1"]["recall"],
        "cluster_1_f1": report["cluster_1"]["f1-score"],
        "cluster_1_support": report["cluster_1"]["support"],

        "cluster_2_precision": report["cluster_2"]["precision"],
        "cluster_2_recall": report["cluster_2"]["recall"],
        "cluster_2_f1": report["cluster_2"]["f1-score"],
        "cluster_2_support": report["cluster_2"]["support"],
    }

    if "checkpoint_epoch" in saved_metrics:
        summary_row["checkpoint_epoch"] = saved_metrics["checkpoint_epoch"]

    if "best_val_macro_f1_from_training" in saved_metrics:
        summary_row["best_val_macro_f1_from_training"] = saved_metrics["best_val_macro_f1_from_training"]

    summary_rows.append(summary_row)


if len(summary_rows) > 0:
    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values(
        by="val_macro_f1",
        ascending=False,
    ).reset_index(drop=True)

    summary_path = (
        PROJECT_ROOT
        / "models"
        / "experiments_2300"
        / "validation_summary_from_evaluation.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print("Overall validation ranking by macro-F1")
    print("=" * 70)

    print(
        summary_df[
            [
                "model",
                "val_accuracy",
                "val_macro_f1",
                "val_weighted_f1",
                "val_balanced_accuracy",
                "cluster_0_f1",
                "cluster_1_f1",
                "cluster_2_f1",
            ]
        ].round(4)
    )

    print("\nSaved summary to:", summary_path)

    # Keep original model order for plotting
    plot_df = summary_df.set_index("model")
    plot_df = plot_df.loc[[m for m in MODEL_NAMES if m in plot_df.index]]
    plot_df = plot_df.reset_index()

    metrics_to_plot = [
        "val_accuracy",
        "val_macro_f1",
        "val_weighted_f1",
        "val_balanced_accuracy",
    ]

    metric_labels = [
        "Accuracy",
        "Macro-F1",
        "Weighted-F1",
        "Balanced Accuracy",
    ]

    x = np.arange(len(plot_df["model"]))
    width = 0.18

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, metric in enumerate(metrics_to_plot):
        values = plot_df[metric].values
        offset = (i - 1.5) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=metric_labels[i],
        )

        best_value = max(values)

        for bar, value in zip(bars, values):
            is_best = value == best_value

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold" if is_best else "normal",
                alpha=1.0 if is_best else 0.55,
            )

    ax.set_title(
        "Validation Performance of CNN Models on 2300-Sample Dataset",
        fontsize=16,
        fontweight="bold",
        pad=22,
    )

    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["model"])
    ax.set_ylim(0, 1.08)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=4,
        frameon=True,
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    figure_path = (
        PROJECT_ROOT
        / "models"
        / "experiments_2300"
        / "validation_performance_2300.png"
    )

    plt.tight_layout()
    plt.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.show()

    print("Saved figure to:", figure_path)

else:
    print("\nNo validation summaries were created.")
    print("Check whether validation evaluation files were generated.")