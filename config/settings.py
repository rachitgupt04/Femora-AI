from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs/bilstm_fusion_v2/checkpoints/best_model.pt"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_SLICES = 32
IMAGE_SIZE = 224
FEATURE_DIM = 768
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
