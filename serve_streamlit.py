import streamlit as st
from inference_module import init_for_inference, predict
from PIL import Image, ImageOps
import numpy as np
import io

st.set_page_config(page_title="MNIST Digit Recognizer", layout="centered")

st.title("🖌️ MNIST Digit Recognizer with Grad-CAM")
st.write("Draw or upload a digit, and the CNN model will predict the digit with explanation.")


# --- Sidebar ---
if st.sidebar.button("Load Model"):
    try:
        init_for_inference()
        st.sidebar.success("✅ Model loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error loading model: {e}")


# --- Image input ---
st.subheader("Input Digit")

canvas_bytes = st.camera_input("Draw digit on paper and hold it up, or upload below.")

uploaded_file = st.file_uploader("Or upload a digit image (28x28 or larger)", type=["png", "jpg", "jpeg"])

image = None
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
elif canvas_bytes is not None:
    image = Image.open(io.BytesIO(canvas_bytes.getvalue())).convert("L")

if image is not None:
    st.image(image, caption="Input Digit", width=150)

    if st.button("Predict"):
        try:
            top3_idx, top3_probs, cam_img = predict(image, return_cam=True)
            st.write("### Predictions:")
            for idx, prob in zip(top3_idx, top3_probs):
                st.write(f"Digit {idx} → {prob*100:.2f}%")

            if cam_img is not None:
                st.subheader("Grad-CAM Heatmap")
                st.image(cam_img, caption="Model Attention")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
