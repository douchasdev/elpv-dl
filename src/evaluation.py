from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def predict_model(model, test_loader, device):
    model.eval()

    y_true = []
    y_pred = []
    image_names = []

    with torch.no_grad():
        for images, labels, names in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            image_names.extend(names)

    return np.array(y_true), np.array(y_pred), image_names


def save_metrics(y_true, y_pred, output_path):
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    precision_def = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall_def = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_def = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    report = classification_report(
        y_true,
        y_pred,
        target_names=["Funcional", "Defeituosa"],
        zero_division=0
    )

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("MÉTRICAS DO MODELO RESNET-18 COM TRANSFER LEARNING\n")
        file.write("=" * 60)
        file.write("\n\n")

        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Precision Macro: {precision_macro:.4f}\n")
        file.write(f"Recall Macro: {recall_macro:.4f}\n")
        file.write(f"F1-score Macro: {f1_macro:.4f}\n\n")

        file.write(f"Precision Classe Defeituosa: {precision_def:.4f}\n")
        file.write(f"Recall Classe Defeituosa: {recall_def:.4f}\n")
        file.write(f"F1-score Classe Defeituosa: {f1_def:.4f}\n\n")

        file.write("RELATÓRIO COMPLETO\n")
        file.write("=" * 60)
        file.write("\n")
        file.write(report)


def save_confusion_matrix(y_true, y_pred, output_path):
    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Funcional", "Defeituosa"]
    )

    disp.plot(values_format="d")
    plt.title("Matriz de Confusão - ResNet-18")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_training_history(history, output_path_loss, output_path_acc):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.title("Histórico de Loss - ResNet-18")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path_loss, dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], label="Val Accuracy")
    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.title("Histórico de Accuracy - ResNet-18")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path_acc, dpi=300)
    plt.close()


def save_visual_examples(
    images_path,
    image_names,
    y_true,
    y_pred,
    correct_dir,
    wrong_dir,
    max_examples=10
):
    images_path = Path(images_path)
    correct_dir = Path(correct_dir)
    wrong_dir = Path(wrong_dir)

    correct_dir.mkdir(parents=True, exist_ok=True)
    wrong_dir.mkdir(parents=True, exist_ok=True)

    correct_count = 0
    wrong_count = 0

    for image_name, true_label, pred_label in zip(image_names, y_true, y_pred):
        image_path = images_path / Path(image_name).name

        if not image_path.exists():
            continue

        image = Image.open(image_path).convert("L")

        true_name = "Funcional" if true_label == 0 else "Defeituosa"
        pred_name = "Funcional" if pred_label == 0 else "Defeituosa"

        plt.figure(figsize=(4, 4))
        plt.imshow(image, cmap="gray")
        plt.title(f"Real: {true_name}\nPredito: {pred_name}")
        plt.axis("off")

        if true_label == pred_label and correct_count < max_examples:
            save_path = correct_dir / f"correto_{correct_count + 1}real{true_label}pred{pred_label}.png"
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
            correct_count += 1

        elif true_label != pred_label and wrong_count < max_examples:
            save_path = wrong_dir / f"erro_{wrong_count + 1}real{true_label}pred{pred_label}.png"
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
            wrong_count += 1

        plt.close()

        if correct_count >= max_examples and wrong_count >= max_examples:
            break