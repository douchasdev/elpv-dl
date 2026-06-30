from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class ELPVDataset(Dataset):
    def __init__(self, dataframe, images_path, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.images_path = Path(images_path)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_name = Path(row["image"]).name
        image_path = self.images_path / image_name

        image = Image.open(image_path).convert("RGB")

        label = int(row["target"])

        if self.transform:
            image = self.transform(image)

        return image, label, image_name


def load_labels(labels_path):
    """
    Lê o arquivo labels.csv do dataset ELPV.

    O arquivo original não possui cabeçalho e é separado por espaços.
    As colunas são:
    image, label e type.
    """

    labels = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=["image", "label", "type"]
    )

    labels["label"] = labels["label"].astype(float)

    labels["target"] = labels["label"].apply(
        lambda value: 1 if value > 0 else 0
    )

    return labels