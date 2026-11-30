import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             balanced_accuracy_score, confusion_matrix)
import config

MODELS = {
    "Random Forest": "rf_predictions.csv",
    "MobileNetV2": "cnn_predictions.csv",
}
THRESHOLD = 0.5

rows = []
plt.figure(figsize=(6, 5))

for name, file in MODELS.items():
    df = pd.read_csv(os.path.join(config.RESULTS_DIR, file))
    y_true = df["y_true"].values
    y_prob = df["y_prob"].values
    y_pred = (y_prob >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    auc = roc_auc_score(y_true, y_prob)

    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Malignant Precision": precision_score(y_true, y_pred, zero_division=0),
        "Malignant Recall": recall_score(y_true, y_pred, zero_division=0),
        "Malignant F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": auc,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    })

    # Add this model's ROC curve to the combined plot
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

# Combined ROC plot
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison (same 400-image test set)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "roc_comparison.png"))
plt.close()

# Comparison table
results = pd.DataFrame(rows).set_index("Model")
pd.set_option("display.width", 200)
print("\nModel comparison on the same test set:\n")
print(results.round(3).T)

results.round(4).to_csv(os.path.join(config.RESULTS_DIR, "model_comparison.csv"))

# Bar chart of the most important metrics
results[["Accuracy", "Balanced Accuracy", "Malignant Recall", "ROC-AUC"]].T.plot(
    kind="bar", figsize=(8, 5))
plt.title("Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "metrics_comparison.png"))
plt.close()

print("\nComparison table and plots saved ✅")