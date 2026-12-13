
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

# Locate saved results
project = Path.home() / "PycharmProjects" / "CobberLearnChemProjects"
data = project / "data"
output = data / "ERa_Model_Reevaluation"

# Create a folder for figures
figures = output / "Figures"
figures.mkdir(exist_ok=True)

# Load saved results
cv = pd.read_csv(
    output / "ERa_All_Model_Comparison.csv"
)

optimized = pd.read_csv(
    output / "ERa_Optimized_Model_Comparison.csv"
)

test = np.load(
    output / "ERa_Final_Test_Predictions.npz"
)

actual = test["actual"]
predicted = test["predicted"]
scores = test["scores"]

y = np.load(data / "ERa_ML_y_final.npy")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12
})


def save_figure(name):
    plt.tight_layout()
    plt.savefig(
        figures / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print("Saved:", name)


# ==========================================
# FIGURE 1: Class imbalance
# ==========================================

counts = [
    int((y == 0).sum()),
    int((y == 1).sum())
]

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Inactive", "Active"],
    counts,
    color=["#4477AA", "#EE7733"]
)

for bar, count in zip(bars, counts):
    percentage = 100 * count / len(y)

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        count + 100,
        f"{count:,}\n({percentage:.2f}%)",
        ha="center"
    )

plt.ylabel("Number of Chemicals")
plt.title("ERα Agonist Dataset Class Distribution")
plt.ylim(0, max(counts) * 1.2)

save_figure("01_Class_Imbalance.png")


# ==========================================
# FIGURE 2: Model performance comparison
# ==========================================

comparison = cv.set_index("Model")[
    ["Precision", "Recall", "F1", "ROC AUC"]
]

comparison.plot(
    kind="barh",
    figsize=(12, 8),
    color=[
        "#4477AA",
        "#EE7733",
        "#228833",
        "#AA3377"
    ]
)

plt.xlabel("Performance Score")
plt.ylabel("Model")
plt.title("Five-Fold Cross-Validation Performance")
plt.xlim(0, 1)
plt.gca().invert_yaxis()
plt.legend(loc="lower right")

save_figure("02_Model_Performance.png")


# ==========================================
# FIGURE 3: XGBoost class weighting
# ==========================================

xgb_order = [
    "XGBoost Unweighted",
    "XGBoost Moderate",
    "XGBoost Full"
]

xgb = cv.set_index("Model").loc[xgb_order]

xgb[["Precision", "Recall", "F1"]].plot(
    kind="bar",
    figsize=(9, 6),
    color=["#4477AA", "#EE7733", "#228833"]
)

plt.title("Effect of XGBoost Class Weighting")
plt.ylabel("Performance Score")
plt.xlabel("Class Weighting Configuration")
plt.xticks(rotation=0)
plt.ylim(0, 1)

save_figure("03_XGBoost_Class_Weighting.png")


# ==========================================
# FIGURE 4: Optimized F1-score comparison
# ==========================================

ordered = optimized.sort_values("F1")

colors = [
    "#228833" if name == "Random Forest"
    else "#4477AA"
    for name in ordered["Model"]
]

plt.figure(figsize=(10, 6))

bars = plt.barh(
    ordered["Model"],
    ordered["F1"],
    color=colors
)

for bar, value in zip(bars, ordered["F1"]):
    plt.text(
        value + 0.008,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.4f}",
        va="center"
    )

plt.xlabel("Optimized F1-score")
plt.title("Model Comparison After Threshold Optimization")
plt.xlim(0, 0.65)

save_figure("04_Optimized_F1_Comparison.png")


# ==========================================
# FIGURE 5: Confusion matrix
# ==========================================

cm = confusion_matrix(
    actual, predicted, labels=[0, 1]
)

percentages = (
    cm / cm.sum(axis=1, keepdims=True)
) * 100

plt.figure(figsize=(7, 6))

plt.imshow(
    percentages,
    cmap="Blues",
    vmin=0,
    vmax=100
)

plt.colorbar(label="Percentage (%)")

labels = [
    ["True Negative", "False Positive"],
    ["False Negative", "True Positive"]
]

for i in range(2):
    for j in range(2):
        plt.text(
            j, i,
            f"{labels[i][j]}\n"
            f"{cm[i, j]:,}\n"
            f"{percentages[i, j]:.2f}%",
            ha="center",
            va="center",
            color=(
                "white"
                if percentages[i, j] > 50
                else "black"
            )
        )

plt.xticks([0, 1], ["Inactive", "Active"])
plt.yticks([0, 1], ["Inactive", "Active"])
plt.xlabel("Predicted Classification")
plt.ylabel("Actual Classification")
plt.title("Random Forest: Test-Set Confusion Matrix")

save_figure("05_Confusion_Matrix_Percentages.png")


# ==========================================
# FIGURE 6: ROC curve
# ==========================================

fpr, tpr, _ = roc_curve(actual, scores)
auc = roc_auc_score(actual, scores)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr, tpr,
    color="#4477AA",
    linewidth=2.5,
    label=f"Random Forest (AUC = {auc:.4f})"
)

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic Curve")
plt.legend(loc="lower right")
plt.xlim(0, 1)
plt.ylim(0, 1.02)

save_figure("06_ROC_Curve.png")


# ==========================================
# FIGURE 7: Precision-recall curve
# ==========================================

precision, recall, _ = precision_recall_curve(
    actual, scores
)

ap = average_precision_score(actual, scores)

plt.figure(figsize=(7, 6))

plt.step(
    recall,
    precision,
    where="post",
    color="#228833",
    linewidth=2.5,
    label=f"Random Forest (AP = {ap:.4f})"
)

plt.axhline(
    actual.mean(),
    linestyle="--",
    color="gray",
    label=f"Baseline = {actual.mean():.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.xlim(0, 1)
plt.ylim(0, 1.02)
plt.legend()

save_figure("07_Precision_Recall_Curve.png")


# ==========================================
# FIGURE 8: False positives and negatives
# ==========================================

errors = optimized.set_index("Model")[
    ["False Positive Rate (%)",
     "False Negative Rate (%)"]
]

errors.plot(
    kind="barh",
    figsize=(10, 7),
    color=["#4477AA", "#EE7733"]
)

plt.xlabel("Error Rate (%)")
plt.ylabel("Model")
plt.title("Error Rates After Threshold Optimization")
plt.xlim(0, 100)
plt.gca().invert_yaxis()
plt.legend()

save_figure("08_False_Positive_Negative_Rates.png")


print("\n--- ALL FIGURES COMPLETED ---")
print("Figures saved in:")
print(figures)
