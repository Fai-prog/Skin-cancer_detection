import os
import json
import numpy as np
import cv2
import streamlit as st
import tensorflow as tf

MODEL_PATH = os.path.join("models", "cnn_advanced.keras")
THRESHOLD_PATH = os.path.join("models", "threshold.json")
IMG_SIZE = 224


@st.cache_resource
def load_model_and_threshold():
    """Load the trained model and the tuned threshold only once."""
    model = tf.keras.models.load_model(MODEL_PATH)
    threshold = 0.5
    if os.path.exists(THRESHOLD_PATH):
        with open(THRESHOLD_PATH) as f:
            threshold = json.load(f)["threshold"]
    return model, threshold


def preprocess(image_bytes):
    """Apply the same preprocessing steps used during training."""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return img


# ---------------- Page layout ----------------
st.set_page_config(page_title="Skin Cancer Detection", page_icon="🔬")
st.title("🔬 Skin Cancer Detection")
st.write("Upload a skin lesion image. The MobileNetV2 model will predict "
         "whether it is **benign** or **malignant**.")

st.warning("⚠️ This is an academic prototype and NOT a medical diagnosis. "
           "Please consult a dermatologist for any skin concern.")

model, threshold = load_model_and_threshold()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img = preprocess(uploaded.read())
    st.image(img, caption="Uploaded image (after preprocessing)", width=300)

    prob = float(model.predict(np.expand_dims(img, axis=0), verbose=0)[0][0])

    st.subheader("Result")
    if prob >= threshold:
        st.error(f"Prediction: **Malignant** (possible skin cancer)")
    else:
        st.success(f"Prediction: **Benign**")

    st.write(f"Malignant probability: **{prob:.2%}**")
    st.progress(min(prob, 1.0))
    st.caption(f"Decision threshold used: {threshold:.3f} "
               "(chosen on the validation set)")