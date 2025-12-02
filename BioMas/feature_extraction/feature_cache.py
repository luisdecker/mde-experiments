"Cache features from images"

from pathlib import Path

import torch
import pandas as pd
from transformers.image_utils import load_image

from .cache_utils import build_cache_path


class FeatureCacher:
    "Cache features from images"

    def __init__(self, cache_folder):
        self.cache_path = cache_folder
        self.create_cache_folder()

    def create_cache_folder(self):
        "Creates the full path for the cache folder"
        Path(self.cache_path).mkdir(parents=True, exist_ok=True)

    def cache_feature(self, image_path, features):
        "Caches the features for a given image, considering its name"
        cache_file = build_cache_path(self.cache_path, image_path)
        torch.save(features, cache_file)


class CacheManager:
    """Manages a cache of features. If a feature is not cached
    (file not present in cache folder), it caches the feature
    and provides it. Else, it just loads from cache."""

    def __init__(self, cache_folder, feature_extractor):
        "Manages a cache of features"
        self.cache_folder = cache_folder
        self.feature_extractor = feature_extractor
        self.cached = set()
        self.feature_cacher = FeatureCacher(self.cache_folder)

    def get_features(self, image, image_path):
        """Get the image features from a cache, computes
        it if not present"""

        cache_path = build_cache_path(self.cache_folder, image_path)
        if self.is_cached(image_path):
            return torch.load(cache_path)
        # Extract the features
        features = self.feature_extractor.extract_features(image)
        self.feature_cacher.cache_feature(image_path, features)
        self.cached.add(image_path)
        return features

    def is_cached(self, image_path):
        "Checks if a image is already cached"
        if image_path in self.cached:
            return True
        # Checks filesystem only if not in buffer
        img_cached = build_cache_path(self.cache_folder, image_path).is_file()
        if img_cached:
            self.cached.add(image_path)
        return img_cached


class CSIROCacheManager:
    """Manages cache operations for CSIRO dataset"""

    def __init__(self, dataset_root, cache_manager):
        "Manages cache operations for CSIRO dataset"

        self.dataset_root = dataset_root
        self.cache_manager = cache_manager

    def augment_and_cache_split(
        self, split_file_path, new_split_file_path, augmentations, n_augmentations=5
    ):
        """Caches all images in a split alongside `n_augmentations` random
        augmentations"""

        split_file = pd.read_csv(split_file_path)

        new_entries = []
        for _, item in split_file.iterrows():
            image_path = item.image_path
            image = load_image(str(Path(self.dataset_root, image_path)))
            p = Path(image_path)
            image_name, image_ext = p.stem, p.suffix.lstrip(".")

            # Cache original image
            self.cache_manager.get_features(image, image_path)

            # Generate `n_augmentations` and cache
            generated_entries = {}
            for i in range(n_augmentations):
                augmented_image = augmentations(image)
                augmented_image_name = f"{image_name}_augmented_{i}.{image_ext}"
                self.cache_manager.get_features(augmented_image, augmented_image_name)
                new_entry = item.copy()
                new_entry.image_path = augmented_image_name
                new_entries.append(new_entry)
        # Insert augmented labels in split file
        new_split_file = pd.concat([split_file, pd.DataFrame(new_entries)])
        new_split_file.to_csv(new_split_file_path, index=False)
