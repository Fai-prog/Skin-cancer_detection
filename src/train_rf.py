import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, roc_curve)
import config
from preprocess import load_images_for_rf

os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)

# 1. Load the saved split (both models use the same split)
df = pd.read_csv(config.SPLIT_FILE)
train_df = df[df["split"] == "train"]
test_df = df[df["split"] == "test"]

print("Loading training images...")
X_train, y_train = load_images_for_rf(train_df, config.RF_IMG_SIZE)
print("Loading test images...")
X_test, y_test = load_images_for_rf(test_df, config.RF_IMG_SIZE)
print("X_train shape:", X_train.shape)   # expected: (1600, 12288)

# 2. Build and train the model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=config.RANDOM_STATE,
    n_jobs=-1                            # use all CPU cores
)
print("\nTraining Random Forest...")
model.fit(X_train, y_train)

# 3. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]   # probability of malignant

# 4. Print results
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC :", round(roc_auc_score(y_test, y_prob), 3))
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
                            target_names=["Benign", "Malignant"],
                            zero_division=0))

# 5. Plot and save the confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"])
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "rf_confusion_matrix.png"))
plt.close()

# 6. Plot and save the ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(5, 4))
plt.plot(fpr, tpr, label=f"RF (AUC = {roc_auc_score(y_test, y_prob):.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "rf_roc_curve.png"))
plt.close()

# 7. Save the model and predictions (used later in evaluate.py)
joblib.dump(model, os.path.join(config.MODELS_DIR, "rf_model.joblib"))
pd.DataFrame({"image_name": test_df["image_name"].values,
              "y_true": y_test, "y_prob": y_prob}).to_csv(
    os.path.join(config.RESULTS_DIR, "rf_predictions.csv"), index=False)

print("\nModel, plots and predictions saved ✅")