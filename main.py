from pathlib import Path

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import ELPVDataset, load_labels
from src.model import create_resnet18_model
from src.train import train_model
from src.evaluation import (
    predict_model,
    save_metrics,
    save_confusion_matrix,
    save_training_history,
    save_visual_examples
)


RANDOM_STATE = 42
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 0.00001


def set_seed(seed=42):
    """
    Define sementes para deixar o experimento mais reprodutível.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def main():
    print("=" * 60)
    print("Iniciando projeto ELPV Deep Learning - ResNet-18")
    print("=" * 60)

    set_seed(RANDOM_STATE)

    base_path = Path(".")
    dataset_path = base_path / "dataset"

    images_path = dataset_path / "images"
    labels_path = dataset_path / "labels.csv"

    outputs_path = base_path / "outputs"
    correct_path = outputs_path / "correct_predictions"
    wrong_path = outputs_path / "wrong_predictions"

    outputs_path.mkdir(exist_ok=True)
    correct_path.mkdir(parents=True, exist_ok=True)
    wrong_path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDispositivo utilizado: {device}")

    if device.type == "cuda":
        print(f"GPU utilizada: {torch.cuda.get_device_name(0)}")

    print("\n01 - Leitura do dataset")

    labels = load_labels(labels_path)

    print("\nPrimeiras linhas do dataset:")
    print(labels.head())

    print("\nQuantidade total de imagens:", len(labels))

    print("\nDistribuição das classes:")
    print(labels["target"].value_counts().sort_index())

    print("\nLegenda:")
    print("0 - Funcional")
    print("1 - Defeituosa")

    print("\n02 - Separação treino/validação/teste")

    train_val_df, test_df = train_test_split(
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels["target"]
    )

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=train_val_df["target"]
    )

    print("\nQuantidade de imagens por conjunto:")
    print(f"Treino: {len(train_df)}")
    print(f"Validação: {len(val_df)}")
    print(f"Teste: {len(test_df)}")

    print("\nDistribuição no treino:")
    print(train_df["target"].value_counts().sort_index())

    print("\nDistribuição na validação:")
    print(val_df["target"].value_counts().sort_index())

    print("\nDistribuição no teste:")
    print(test_df["target"].value_counts().sort_index())

    print("\n03 - Transformações e Data Augmentation")

    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    print("\n04 - Criação dos datasets")

    train_dataset = ELPVDataset(
        dataframe=train_df,
        images_path=images_path,
        transform=train_transforms
    )

    val_dataset = ELPVDataset(
        dataframe=val_df,
        images_path=images_path,
        transform=val_test_transforms
    )

    test_dataset = ELPVDataset(
        dataframe=test_df,
        images_path=images_path,
        transform=val_test_transforms
    )

    print("\n05 - Criação dos DataLoaders")

    pin_memory = True if device.type == "cuda" else False

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory
    )

    print("\n06 - Carregamento da ResNet-18 com Transfer Learning")

    model = create_resnet18_model(
        num_classes=2,
        freeze_backbone=False
    )

    model = model.to(device)

    print("\n07 - Configuração da função de perda e otimizador")

    class_counts = train_df["target"].value_counts().sort_index().values
    class_weights = len(train_df) / (2 * class_counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    print("\nPesos das classes:")
    print(class_weights)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )

    print("\n08 - Treinamento e validação")

    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=NUM_EPOCHS
    )

    print("\n09 - Salvando modelo treinado")

    model_path = outputs_path / "resnet18_elpv_model.pth"
    torch.save(model.state_dict(), model_path)

    print(f"Modelo salvo em: {model_path}")

    print("\n10 - Predição no conjunto de teste")

    y_true, y_pred, image_names = predict_model(
        model=model,
        test_loader=test_loader,
        device=device
    )

    print("\n11 - Salvando métricas")

    metrics_path = outputs_path / "metrics_resnet18.txt"

    save_metrics(
        y_true=y_true,
        y_pred=y_pred,
        output_path=metrics_path
    )

    print(f"Métricas salvas em: {metrics_path}")

    print("\n12 - Salvando matriz de confusão")

    confusion_matrix_path = outputs_path / "confusion_matrix_resnet18.png"

    save_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        output_path=confusion_matrix_path
    )

    print(f"Matriz de confusão salva em: {confusion_matrix_path}")

    print("\n13 - Salvando gráficos de treinamento")

    loss_path = outputs_path / "training_loss.png"
    accuracy_path = outputs_path / "training_accuracy.png"

    save_training_history(
        history=history,
        output_path_loss=loss_path,
        output_path_acc=accuracy_path
    )

    print(f"Gráfico de loss salvo em: {loss_path}")
    print(f"Gráfico de accuracy salvo em: {accuracy_path}")

    print("\n14 - Salvando exemplos visuais de acertos e falhas")

    save_visual_examples(
        images_path=images_path,
        image_names=image_names,
        y_true=y_true,
        y_pred=y_pred,
        correct_dir=correct_path,
        wrong_dir=wrong_path,
        max_examples=10
    )

    print(f"Exemplos corretos salvos em: {correct_path}")
    print(f"Exemplos incorretos salvos em: {wrong_path}")

    print("\n" + "=" * 60)
    print("Processo finalizado com sucesso.")
    print("=" * 60)

    print("\nArquivos gerados em outputs/:")
    print("- resnet18_elpv_model.pth")
    print("- metrics_resnet18.txt")
    print("- confusion_matrix_resnet18.png")
    print("- training_loss.png")
    print("- training_accuracy.png")
    print("- correct_predictions/")
    print("- wrong_predictions/")


if __name__ == "__main__":
    main()