# from pathlib import Path
# import subprocess

# import matplotlib
# matplotlib.use("Agg") 

# import matplotlib.pyplot as plt
# import pandas as pd


# CURRENT_FILE = Path(__file__).resolve()

# PROJECT_ROOT = CURRENT_FILE.parents[4]

# OUTPUT_DIR = PROJECT_ROOT / "models" / "experiments_5000" / "overall_results"
# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# CSV_PATH = OUTPUT_DIR / "overall_model_performance_5000.csv"
# PLOT_PATH = OUTPUT_DIR / "overall_model_performance_5000.png"

# results = [
#     {
#         "model": "resnet18",
#         "accuracy": 0.8115,
#         "macro_f1": 0.7664,
#         "weighted_f1": 0.8060,
#         "balanced_accuracy": 0.7356,
#     },
#     {
#         "model": "efficientnet_b0",
#         "accuracy": 0.7857,
#         "macro_f1": 0.7519,
#         "weighted_f1": 0.7873,
#         "balanced_accuracy": 0.7628,
#     },
#     {
#         "model": "resnet50",
#         "accuracy": 0.7817,
#         "macro_f1": 0.7442,
#         "weighted_f1": 0.7815,
#         "balanced_accuracy": 0.7388,
#     },
# ]

# overall_df = pd.DataFrame(results)
# overall_df.to_csv(CSV_PATH, index=False)

# print("Saved overall performance CSV to:")
# print(CSV_PATH)


# metrics = [
#     "accuracy",
#     "macro_f1",
#     "weighted_f1",
#     "balanced_accuracy",
# ]

# plot_df = overall_df.set_index("model")[metrics]

# fig, ax = plt.subplots(figsize=(11, 8))

# plot_df.plot(
#     kind="bar",
#     ax=ax,
#     rot=0,
#     width=0.8,
# )
# ax.set_title(
#     "Overall Evaluation Performance of CNN Models on 5000-Sample Dataset",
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

# ax.legend(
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
#         fmt="%.4f",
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

# print("\nSaved overall performance plot to:")
# print(PLOT_PATH)
# subprocess.run(["open", str(PLOT_PATH)])