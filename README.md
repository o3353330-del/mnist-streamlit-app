# 🖌️ MNIST Digit Recognizer (with Grad-CAM)

This repository contains a **Streamlit app** for recognizing handwritten digits (MNIST) using a simple CNN model.  
It also includes **Grad-CAM visualizations** to show which parts of the image the model focuses on.

---

## 📂 Files

- `inference_module.py`  
  Defines the CNN model, preprocessing, Grad-CAM logic, and inference functions.

- `serve_streamlit.py`  
  Streamlit frontend: lets you upload or capture a digit image, predicts top-3 digits, and displays Grad-CAM heatmaps.

- `requirements.txt`  
  Python dependencies required for deployment.

- *(optional)* `cnn_mnist_checkpoint.pth`  
  Pretrained model weights.  
  - If the file is small (<100 MB), include it in the repo.  
  - If it’s large, host it externally (e.g. Google Drive) and modify `inference_module.py` to auto-download with `gdown`.

---

## 🚀 How to run locally

1. Clone the repo:
   ```bash
   git clone https://github.com/YOUR_USERNAME/mnist-streamlit-app.git
   cd mnist-streamlit-app
