import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from model.cnn_model import EmotionCNN

# ✅ RAF-DB label order (VERY IMPORTANT)
emotion_labels = [
    "Surprise",   # 1
    "Fear",       # 2
    "Disgust",    # 3
    "Happy",      # 4
    "Sad",        # 5
    "Angry",      # 6
    "Neutral"     # 7
]

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
weights_path = os.path.join(project_root, "emotion_cnn.pth")

# Load trained model
model = EmotionCNN().to(device)
model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
model.eval()

print("Model loaded")

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
print("Haar cascade loaded:", not face_cascade.empty())

# ✅ Image preprocessing (RGB)
transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

# Webcam
cap = cv2.VideoCapture(0)
print("Webcam opened:", cap.isOpened())
if not cap.isOpened():
    raise RuntimeError("Could not open webcam at index 0. Check camera permissions or try another index.")

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # ✅ Convert properly to PIL image
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = Image.fromarray(face)
        face = transform(face).unsqueeze(0).to(device)

        # Prediction
        with torch.no_grad():
            output = model(face)
            probs = F.softmax(output, dim=1)
            predicted_idx = torch.argmax(probs).item()
            emotion = emotion_labels[predicted_idx]
            confidence = torch.max(probs).item()

        # Draw bounding box + label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{emotion} ({confidence:.2f})",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
