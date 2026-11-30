import cv2
import numpy as np


def load_image(path, size):
    """Load one image and apply the preprocessing steps from the report."""
    img = cv2.imread(path)                       # OpenCV reads images as BGR
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # convert BGR -> RGB
    img = cv2.GaussianBlur(img, (3, 3), 0)       # 3x3 Gaussian blur, sigma 0
    img = cv2.resize(img, (size, size))          # resize to target size
    img = img.astype("float32") / 255.0          # normalize pixels to [0, 1]
    return img


def load_images_for_rf(df, size):
    """Load images for Random Forest and flatten each one into a 1D vector."""
    X = []
    for i, path in enumerate(df["image_path"]):
        img = load_image(path, size)
        X.append(img.flatten())                  # 64x64x3 -> 12,288 values
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(df)} images loaded")
    X = np.array(X)
    y = df["label"].values
    return X, y