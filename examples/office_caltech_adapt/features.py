"""Download Office-Caltech10 images and extract features with pretrained networks."""

from pathlib import Path

import numpy as np

# The 10 classes shared by Office-31 and Caltech-256
CLASSES = [
    "back_pack",
    "bike",
    "calculator",
    "headphones",
    "keyboard",
    "laptop_computer",
    "monitor",
    "mouse",
    "mug",
    "projector",
]
# Number of images per domain in the 10 classes
N_IMAGES = {"amazon": 958, "caltech": 1123, "dslr": 157, "webcam": 295}
DOMAINS = list(N_IMAGES)


def list_images(root, domain):
    """Return the image paths and integer labels of the 10 shared classes in a domain."""
    paths, labels = [], []
    for label, class_name in enumerate(CLASSES):
        class_paths = sorted((Path(root) / domain / class_name).glob("*.jpg"))
        paths += class_paths
        labels += [label] * len(class_paths)

    if len(paths) != N_IMAGES[domain]:
        raise RuntimeError(
            f"Expected {N_IMAGES[domain]} images for '{domain}', found {len(paths)}. "
            f"Delete '{Path(root) / domain}' and its zip file, then run again."
        )
    return paths, np.array(labels)


def build_extractor(network):
    """Return a frozen ImageNet network that outputs features, and its image preprocessing."""
    import torch
    from torchvision import models

    if network == "alexnet":
        weights = models.AlexNet_Weights.IMAGENET1K_V1
        model = models.alexnet(weights=weights)
        model.classifier = model.classifier[:3]  # up to the ReLU after the first fully connected layer (fc6)
    elif network == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)
        model.fc = torch.nn.Identity()  # output of the global average pooling
    else:
        raise ValueError(f"Unknown network '{network}'. Options: 'alexnet', 'resnet50'.")

    return model.eval(), weights.transforms()


def extract_features(paths, network, batch_size=32):
    """Extract one feature vector per image."""
    import torch
    from PIL import Image

    model, preprocess = build_extractor(network)
    features = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as image:
                    images.append(preprocess(image.convert("RGB")))
            features.append(model(torch.stack(images)).numpy())
    return np.concatenate(features)


def load_domain(domain, cfg):
    """Return the features and labels of a domain, extracting and caching them on first use."""
    root = Path(cfg.DATASET.ROOT)
    network = cfg.FEATURES.NETWORK
    feature_file = root / "features" / f"{network}_{domain}.npz"

    if not feature_file.exists():
        if not (root / domain).exists():
            # Imported here so that cached features can be used without PyTorch
            from kale.utils.download import download_file_by_url

            download_file_by_url(f"{cfg.DATASET.SOURCE}/{domain}.zip", str(root), f"{domain}.zip", "zip")
        paths, labels = list_images(root, domain)
        print(f"Extracting {network} features for {len(paths)} {domain} images")
        features = extract_features(paths, network, cfg.FEATURES.BATCH_SIZE)
        feature_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(feature_file, features=features, labels=labels)

    with np.load(feature_file) as data:
        return data["features"].astype(np.float64), data["labels"]
