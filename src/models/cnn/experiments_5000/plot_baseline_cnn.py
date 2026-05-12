# from pathlib import Path
# import subprocess

# import matplotlib
# matplotlib.use("Agg")  

# import matplotlib.pyplot as plt
# import pandas as pd


# CURRENT_FILE = Path(__file__).resolve()

# PROJECT_ROOT = CURRENT_FILE.parents[1]

# OUTPUT_DIR = PROJECT_ROOT / "models" / "comparison_results"
# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# CSV_PATH = OUTPUT_DIR / "ml_cnn_model_comparison.csv"
# PLOT_PATH = OUTPUT_DIR / "ml_cnn_model_comparison.png"


# results = [
#     {
#         "model": "Logistic Regression",
#         "accuracy": 0.53,
#         "precision": 0.50,
#         "recall": 0.56,
#         "f1": 0.50,
#     },
#     {
#         "model": "Random Forest",
#         "accuracy": 0.77,
#         "precision": 0.76,
#         "recall": 0.67,
#         "f1": 0.69,
#     },
#     {
#         "model": "ResNet18",
#         "accuracy": 0.8115,
#         "precision": 0.8183,
#         "recall": 0.7356,
#         "f1": 0.7664,
#     },
#     {
#         "model": "EfficientNet-B0",
#         "accuracy": 0.7857,
#         "precision": 0.7442,
#         "recall": 0.7628,
#         "f1": 0.7519,
#     },
#     {
#         "model": "ResNet50",
#         "accuracy": 0.7817,
#         "precision": 0.7599,
#         "recall": 0.7388,
#         "f1": 0.7442,
#     },
# ]

# df = pd.DataFrame(results)
# df.to_csv(CSV_PATH, index=False)

# print("Saved comparison CSV to:")
# print(CSV_PATH)

# metrics = [
#     "accuracy",
#     "precision",
#     "recall",
#     "f1",
# ]

# metric_labels = {
#     "accuracy": "Accuracy",
#     "precision": "Precision",
#     "recall": "Recall",
#     "f1": "F1",
# }

# plot_df = df.set_index("model")[metrics]

# fig, ax = plt.subplots(figsize=(14, 8))

# plot_df.plot(
#     kind="bar",
#     ax=ax,
#     rot=0,
#     width=0.8,
# )

# ax.set_title(
#     "Performance Comparison of Baseline Models and CNN Models",
#     fontsize=16,
#     fontweight="bold",
#     pad=55,
# )

# ax.set_xlabel("Model", fontsize=12)
# ax.set_ylabel("Score", fontsize=12)
# ax.set_ylim(0, 1.08)

# ax.set_xticklabels(
#     plot_df.index,
#     rotation=0,
#     ha="center",
# )

# handles, labels = ax.get_legend_handles_labels()
# new_labels = [metric_labels[label] for label in labels]

# ax.legend(
#     handles,
#     new_labels,
#     loc="upper center",
#     bbox_to_anchor=(0.5, 1.08),
#     ncol=4,
#     frameon=True,
# )

# for metric_idx, container in enumerate(ax.containers):
#     metric = metrics[metric_idx]
#     best_value = plot_df[metric].max()

#     labels = ax.bar_label(
#         container,
#         fmt="%.3f",
#         padding=3,
#         fontsize=9,
#     )

#     for model_idx, label in enumerate(labels):
#         model_name = plot_df.index[model_idx]
#         value = plot_df.loc[model_name, metric]

#         if abs(value - best_value) < 1e-12:
#             label.set_fontweight("bold")
#             label.set_color("black")
#             label.set_fontsize(10)
#         else:
#             label.set_fontweight("normal")
#             label.set_color("gray")
#             label.set_fontsize(9)


# plt.tight_layout(rect=[0, 0, 1, 0.92])

# plt.savefig(PLOT_PATH, dpi=300, bbox_inches="tight")
# plt.close(fig)

# print("\nSaved comparison plot to:")
# print(PLOT_PATH)

# subprocess.run(["open", str(PLOT_PATH)])