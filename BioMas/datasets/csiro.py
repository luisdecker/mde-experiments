"Dataloader for CSIRO biomass prediction dataset"

from pathlib import Path

import torch
from lightning import LightningDataModule
import pandas as pd


class CachedCSIRO:
    "Dataset class for Cached CSIRO dataset"

    def __init__(self, cache_path, label_path, features_to_load):
        "Dataset class for Cached CSIRO dataset"

        self.cache_path = cache_path
        self.label_path = label_path
        self.labels = self.read_labels()
        self.features_to_load = features_to_load

    def read_labels(self):
        "Reads the label file"
        self.labels = pd.read_csv(self.label_path)

    def __getitem__(self, idx):
        "Gets one data sample"

        item = self.labels.iloc[idx]

        features_path = Path(self.cache_path, f"{Path(item.image_path).stem}.pt")
        features = torch.load(features_path)
        selected_features = [
            features[feature_name] for feature_name in self.features_to_load
        ]
        features = torch.concat(selected_features)

        label_names = list(item.index[2:])
        labels = torch.tensor(list(item[label_names]))

        return features, labels


class CachedCSIRODM(LightningDataModule):
    "DataModule for CSIRO dataset"

    def __init__(self, cache_root, labels_paths):
        "Dataloader for CSIRO dataset"
        super().__init__()
        self.cache_root = cache_root
        self.labels_path = labels_paths

    def train_dataloader(self):
        "Get dataloader for training"
        labels_path = Path(self.labels_path, "proc_train.csv")
        return CachedCSIRO(self.cache_root, labels_path)

    def val_dataloader(self):
        "Get dataloader for validation"
        labels_path = Path(self.labels_path, "proc_val.csv")
        return CachedCSIRO(self.cache_root, labels_path)
