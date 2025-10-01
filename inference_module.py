import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
import os

def _maybe_download_checkpoint_from_gdrive(gdrive_id, dest="cnn_mnist_checkpoint.pth"):
    if os.path.exists(dest):
        return dest
    try:
        import gdown
        url = f"https://drive.google.com/uc?id={gdrive_id}"
        gdown.download(url, dest, quiet=False)
        return dest
    except Exception as e:
        print("Could not download checkpoint automatically:", e)
        return None

# --- Define CNN model ---
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# --- Grad-CAM class ---
class GradCAM:
    def __init__(self, model, target_layer="conv2"):
        self.model = model
        self.gradients = None
        self.target_layer = getattr(model, target_layer)
        self.hook_layers()

    def hook_layers(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)
        loss = output[0, class_idx]
        loss.backward()

        weights = torch.mean(self.gradients, dim=(1, 2))
        cam = torch.zeros(self.activations.shape[1:], dtype=torch.float32)

        for i, w in enumerate(weights):
            cam += w * self.activations[0, i]

        cam = F.relu(cam)
        cam -= cam.min()
        cam /= cam.max() if cam.max() != 0 else 1
        cam = cam.cpu().numpy()
        return cam


# --- Helper functions ---
def load_checkpoint(model, checkpoint_path="cnn_mnist_checkpoint.pth"):
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        model.eval()
    else:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")


def preprocess_image(image: Image.Image):
    image = image.convert("L").resize((28, 28))
    arr = np.array(image).astype(np.float32) / 255.0
    arr = 1.0 - arr  # invert colors
    tensor = torch.tensor(arr).unsqueeze(0).unsqueeze(0)
    return tensor


# --- Inference API ---
_model = None
_gradcam = None


def init_for_inference(checkpoint_path="cnn_mnist_checkpoint.pth"):
    global _model, _gradcam
    _model = CNNModel()
    load_checkpoint(_model, checkpoint_path)
    _gradcam = GradCAM(_model)
    return _model


def predict(image: Image.Image, return_cam=True):
    global _model, _gradcam
    if _model is None:
        raise RuntimeError("Model is not initialized. Call init_for_inference().")

    tensor = preprocess_image(image)
    outputs = _model(tensor)
    probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()[0]
    top3_idx = probs.argsort()[-3:][::-1]
    top3_probs = probs[top3_idx]

    cam_img = None
    if return_cam:
        cam = _gradcam.generate(tensor, top3_idx[0])
        cam_img = overlay_cam(image, cam)

    return top3_idx, top3_probs, cam_img


def overlay_cam(pil_img, cam):
    img = np.array(pil_img.resize((28, 28)).convert("RGB"))
    cam = cv2.resize(cam, (28, 28))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)
    return Image.fromarray(overlay)

