import numpy as np
import torch
import torch.nn.functional as F

NUM_SLICES = 32
IMAGE_SIZE = 224

def preprocess_volume(volume):

    # Same intensity clipping and scaling as training.
    volume = np.clip(volume, -200, 1500)
    volume = (volume + 200.0) / 1700.0

    indices = np.linspace(
        0,
        volume.shape[0] - 1,
        NUM_SLICES
    ).round().astype(int)

    slices = volume[indices]

    # [32, 1, H, W]
    x = torch.from_numpy(
        slices.astype(np.float32)
    ).unsqueeze(1)

    # Resize to 224 x 224.
    x = F.interpolate(
        x,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )

    # Grayscale to RGB.
    x = x.repeat(1, 3, 1, 1)

    # ImageNet normalization.
    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(1, 3, 1, 1)

    x = (x - mean) / std

    return x

