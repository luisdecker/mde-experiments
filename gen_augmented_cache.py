from torchvision.transforms import v2

from BioMas.feature_extraction.feature_cache import CSIROCacheManager, CacheManager
from BioMas.feature_extraction.feature_extractor import FeatureExtractor
from BioMas.models.pretrained_models import get_hf_kit

processor, _, model = get_hf_kit("vit-dinov3-small")

feature_extractor = FeatureExtractor(
    model=model, processor=processor, has_cls=True, num_register=4
)

cache_folder = "/home/luiz.decker/cache/CSIRO_TRAIN_AUG"
cache_manager = CacheManager(cache_folder, feature_extractor)
cache_manager_csiro = CSIROCacheManager("/hadatasets/CSIRO", cache_manager)

augmentations = v2.Compose(
    [
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomAdjustSharpness(2),
        v2.ColorJitter(0.7, 0.7, 0.7),
        v2.RandomAutocontrast(),
    ]
)

cache_manager_csiro.augment_and_cache_split(
    "/hadatasets/CSIRO/proc_train.csv",
    "/hadatasets/CSIRO/aug_proc_train.csv",
    augmentations,
)

print("END")
