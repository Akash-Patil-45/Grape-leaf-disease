from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from PIL import Image
import io

app = Flask(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "custom_cnn_best.pth"

# -------------------------------
# MODEL (same as yours)
# -------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
            ConvBlock(256, 512),
            ConvBlock(512, 512, pool=False),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.gap(self.features(x)))


# -------------------------------
# LOAD MODEL (ONLY ONCE)
# -------------------------------
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

CLASS_NAMES = ckpt["class_names"]
IMG_SIZE = ckpt.get("img_size", 224)

model = CustomCNN(num_classes=len(CLASS_NAMES))
model.load_state_dict(ckpt["model_state_dict"])
model.to(DEVICE)
model.eval()

print("✅ Model loaded")


# -------------------------------
# TRANSFORM
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])


# -------------------------------
# PREDICT FUNCTION
# -------------------------------
def predict_image(image):
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]

    idx = np.argmax(probs)
    confidence = float(probs[idx])

    return CLASS_NAMES[idx], confidence


# -------------------------------
# API ENDPOINT
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]
    image = Image.open(io.BytesIO(file.read())).convert("RGB")

    disease, confidence = predict_image(image)

    return jsonify({
        "disease": disease,
        "confidence": confidence
    })


# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)