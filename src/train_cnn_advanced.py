import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, roc_curve)
import config
from generator import ImageBatchGenerator

os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)
IMG = config.CNN_IMG_SIZE

# 1. Load the patient-wise split (train / val / test)
df = pd.read_csv(config.ADV_SPLIT_FILE)
train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)
print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

train_gen = ImageBatchGenerator(train_df, config.BATCH_SIZE, IMG, shuffle=True)
val_gen = ImageBatchGenerator(val_df, config.BATCH_SIZE, IMG, shuffle=False)
test_gen = ImageBatchGenerator(test_df, config.BATCH_SIZE, IMG, shuffle=False)

# 2. Balanced class weights
weights = compute_class_weight("balanced", classes=np.array([0, 1]),
                               y=train_df["label"].values)
class_weight = {0: weights[0], 1: weights[1]}
print("Class weights:", class_weight)

# 3. Data augmentation (only active during training)
augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.1, value_range=(0, 1)),
    layers.RandomContrast(0.1),
], name="augmentation")

# 4. Build the model (same as before + augmentation)
base = MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False                            # freeze the pretrained base

inputs = layers.Input(shape=(IMG, IMG, 3))
x = augmentation(inputs)
x = layers.Rescaling(2.0, offset=-1.0)(x)        # [0, 1] -> [-1, 1]
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = models.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

# 5. Train the model with early stopping
early_stop = callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=3,
                                     restore_best_weights=True, verbose=1)
history = model.fit(train_gen, validation_data=val_gen,
                    epochs=config.EPOCHS,
                    class_weight=class_weight, callbacks=[early_stop])

# 6. Choose the best threshold on the VALIDATION set (Youden's J statistic)
val_prob = model.predict(val_gen).ravel()
fpr, tpr, thresholds = roc_curve(val_df["label"].values, val_prob)
best_threshold = float(thresholds[np.argmax(tpr - fpr)])
print(f"\nBest threshold from validation set: {best_threshold:.3f}")

# 7. Final evaluation on the TEST set (used only once)
y_test = test_df["label"].values
y_prob = model.predict(test_gen).ravel()
auc = roc_auc_score(y_test, y_prob)
print("\nTest ROC-AUC:", round(auc, 3))

for name, thr in [("Default threshold 0.5", 0.5),
                  (f"Tuned threshold {best_threshold:.3f}", best_threshold)]:
    y_pred = (y_prob >= thr).astype(int)
    print(f"\n----- {name} -----")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print(classification_report(y_test, y_pred,
                                target_names=["Benign", "Malignant"],
                                zero_division=0))

# 8. Confusion matrix with the tuned threshold
y_pred = (y_prob >= best_threshold).astype(int)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"])
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.title(f"Advanced CNN Confusion Matrix (thr = {best_threshold:.2f})")
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "adv_cnn_confusion_matrix.png"))
plt.close()

# 9. ROC curve
fpr_t, tpr_t, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(5, 4))
plt.plot(fpr_t, tpr_t, label=f"Advanced CNN (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Advanced CNN ROC Curve (test set)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "adv_cnn_roc_curve.png"))
plt.close()

# 10. Training history plot
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric in zip(axes, ["auc", "loss"]):
    ax.plot(history.history[metric], marker="o", label="Training")
    ax.plot(history.history["val_" + metric], marker="s", label="Validation")
    ax.set_title(f"Advanced CNN {metric}")
    ax.set_xlabel("Epoch")
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "adv_cnn_training_history.png"))
plt.close()

# 11. Save the model, threshold and predictions
model.save(os.path.join(config.MODELS_DIR, "cnn_advanced.keras"))
with open(os.path.join(config.MODELS_DIR, "threshold.json"), "w") as f:
    json.dump({"threshold": best_threshold}, f)
pd.DataFrame({"image_name": test_df["image_name"],
              "y_true": y_test, "y_prob": y_prob}).to_csv(
    os.path.join(config.RESULTS_DIR, "adv_cnn_predictions.csv"), index=False)

print("\nAdvanced model, threshold, plots and predictions saved ✅")