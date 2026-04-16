import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize
from dataset.fer_dataset import get_dataloaders, RAFDB_LABEL_MAP
from model.cnn_shallow import ShallowCNN


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    weights_path = os.path.join(project_root, "emotion_shallow.pth")

    # RAF-DB
    _, test_loader = get_dataloaders(batch_size=64, num_workers=0)

    model = ShallowCNN().to(device)
    print("Loading weights from:", weights_path)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    all_probs = []
    all_true = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_true.append(labels.cpu().numpy())

    # 1) Predictions
    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    acc = 100 * (y_pred == y_true).mean()
    print(f"Shallow CNN Test Accuracy: {acc:.2f}%")

    # =========================
    # Evaluation Section
    # =========================
    n_classes = y_prob.shape[1]
    class_indices = np.arange(n_classes)
    class_names = [RAFDB_LABEL_MAP.get(i, f"Class {i}") for i in class_indices]

    # 2) Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=class_indices)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(n_classes)
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    plt.show()

    # 3) Classification Metrics
    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=class_indices,
            target_names=class_names,
            zero_division=0,
        )
    )

    # 4) Precision-Recall Curve (multi-class)
    y_true_bin = label_binarize(y_true, classes=class_indices)

    plt.figure(figsize=(10, 7))
    for i in class_indices:
        precision_i, recall_i, _ = precision_recall_curve(
            y_true_bin[:, i], y_prob[:, i]
        )
        ap_i = average_precision_score(y_true_bin[:, i], y_prob[:, i])
        plt.plot(recall_i, precision_i, lw=2, label=f"{class_names[i]} (AP={ap_i:.3f})")

    # 6) Optional: micro-average precision-recall curve
    precision_micro, recall_micro, _ = precision_recall_curve(
        y_true_bin.ravel(), y_prob.ravel()
    )
    ap_micro = average_precision_score(y_true_bin, y_prob, average="micro")
    plt.plot(
        recall_micro,
        precision_micro,
        linestyle="--",
        color="black",
        lw=2,
        label=f"micro-average (AP={ap_micro:.3f})",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    evaluate()
