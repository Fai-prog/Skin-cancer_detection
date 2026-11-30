import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, roc_curve)
import config
from preprocess import load_image

os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)


class ImageBatchGenerator(tf.keras.utils.Sequence):
    """Loads images batch by batch so all images are not held in memory."""

    def __init__(self, df, batch_size, img_size, shuffle=False, **kwargs):
        super().__init__(**kwargs)
        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        if self.shuffle:
            self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.df) / self.batch_size)

    def __getitem__(self, idx):
        batch = self.df.iloc[idx * self.batch_size:(idx + 1) * self.batch_size]
        X = np.stack([load_image(p, self.img_size) for p in batch["image_path"]])
        y = batch["label"].values.astype("float32")
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            self.df = self.df.sample(frac=1).reset_index(drop=True)


# 1. Load the same split used by Random Forest
df = pd.read_csv(config.SPLIT_FILE)
train_df = df[df["split"] == "train"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

train_gen = ImageBatchGenerator(train_df, config.BATCH_SIZE,
                                config.CNN_IMG_SIZE, shuffle=True)
test_gen = ImageBatchGenerator(test_df, config.BATCH_SIZE,
                               config.CNN_IMG_SIZE, shuffle=False)

# 2. Balanced class weights (gives more importance to malignant cases)
weights = compute_class_weight("balanced",
                               classes=np.array([0, 1]),
                               y=train_df["label"].values)
class_weight = {0: weights[0], 1: weights[1]}
print("Class weights:", class_weight)

# 3. Build the model
base = MobileNetV2(input_shape=(config.CNN_IMG_SIZE, config.CNN_IMG_SIZE, 3),
                   include_top=False, weights="imagenet")
base.trainable = False                      # freeze the pretrained base

inputs = layers.Input(shape=(config.CNN_IMG_SIZE, config.CNN_IMG_SIZE, 3))
x = layers.Rescaling(2.0, offset=-1.0)(inputs)   # [0, 1] -> [-1, 1] for MobileNetV2
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = models.Model(inputs, outputs)

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
model.summary()

# 4. Train the model
history = model.fit(train_gen,
                    validation_data=test_gen,
                    epochs=config.EPOCHS,
                    class_weight=class_weight)

# 5. Evaluate on the test set
y_prob = model.predict(test_gen).ravel()
y_pred = (y_prob >= 0.5).astype(int)
y_test = test_df["label"].values

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC :", round(roc_auc_score(y_test, y_prob), 3))
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
                            target_names=["Benign", "Malignant"],
                            zero_division=0))

# 6. Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"])
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.title("MobileNetV2 Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "cnn_confusion_matrix.png"))
plt.close()

# 7. ROC curve plot
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(5, 4))
plt.plot(fpr, tpr, label=f"MobileNetV2 (AUC = {roc_auc_score(y_test, y_prob):.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("MobileNetV2 ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "cnn_roc_curve.png"))
plt.close()

# 8. Training history plots (accuracy and AUC per epoch)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric in zip(axes, ["accuracy", "auc"]):
    ax.plot(history.history[metric], marker="o", label="Training")
    ax.plot(history.history["val_" + metric], marker="s", label="Validation")
    ax.set_title(f"MobileNetV2 {metric}")
    ax.set_xlabel("Epoch")
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(config.RESULTS_DIR, "cnn_training_history.png"))
plt.close()

# 9. Save the model and predictions
model.save(os.path.join(config.MODELS_DIR, "cnn_model.keras"))
pd.DataFrame({"image_name": test_df["image_name"],
              "y_true": y_test, "y_prob": y_prob}).to_csv(
    os.path.join(config.RESULTS_DIR, "cnn_predictions.csv"), index=False)

print("\nModel, plots and predictions saved ✅")