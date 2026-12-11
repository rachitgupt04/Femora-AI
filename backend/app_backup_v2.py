# backend

from pathlib import Path
from contextlib import asynccontextmanager
import io
import tempfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from torchvision.models import swin_t, Swin_T_Weights

# =========================================================
# FEMORA AI - FASTAPI BACKEND
# Research prototype only - not a validated forensic tool.
# =========================================================

BACKUP = Path(
    "/content/drive2/MyDrive/Femoral_Forensic_Project_Backup"
)

CHECKPOINT_PATH = (
    BACKUP / "outputs/bilstm_fusion_v2/checkpoints/best_model.pt"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_SLICES = 32
IMAGE_SIZE = 224
FEATURE_DIM = 768
MAX_UPLOAD_BYTES = 512 * 1024 * 1024

# Model state
swin_model = None
fusion_model = None
checkpoint_data = None
model_ready = False
load_error = None


# =========================================================
# 1. BiLSTM + ATTENTION ARCHITECTURE (EXACT V2)
# =========================================================

class AttentionPooling(nn.Module):
    def __init__(self, input_dim=256, attention_dim=128):
        super().__init__()

        self.score = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )

    def forward(self, x):
        weights = torch.softmax(self.score(x), dim=1)
        context = torch.sum(weights * x, dim=1)
        return context, weights.squeeze(-1)


class BiLSTMAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.35)

        self.attention = AttentionPooling(
            input_dim=256,
            attention_dim=128
        )

        self.shared = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.age_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.sex_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        sequence, _ = self.lstm(x)
        sequence = self.dropout(sequence)

        context, attention_weights = self.attention(sequence)
        shared = self.shared(context)

        return {
            "age": self.age_head(shared),
            "sex_logits": self.sex_head(shared),
            "attention": attention_weights
        }


# =========================================================
# 2. LOAD TRAINED MODELS
# =========================================================

def load_models():
    global swin_model, fusion_model
    global checkpoint_data, model_ready, load_error

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Trained checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    required = [
        "model_state_dict",
        "feature_mean",
        "feature_std",
        "age_mean",
        "age_std"
    ]

    missing = [k for k in required if k not in checkpoint]

    if missing:
        raise RuntimeError(
            f"Checkpoint missing required keys: {missing}"
        )

    # Load exact trained V2 fusion model.
    fusion = BiLSTMAttention().to(DEVICE)

    fusion.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    fusion.eval()

    # Load same pretrained Swin-Tiny backbone.
    weights = Swin_T_Weights.DEFAULT

    swin = swin_t(weights=weights)
    swin.head = nn.Identity()
    swin = swin.to(DEVICE)
    swin.eval()

    checkpoint_data = checkpoint
    fusion_model = fusion
    swin_model = swin

    model_ready = True
    load_error = None

    print("Femora AI models loaded successfully!")
    print("Device:", DEVICE)
    print("Architecture:", checkpoint.get("architecture"))
    print("Best epoch:", checkpoint.get("best_epoch"))


# =========================================================
# 3. FASTAPI LIFESPAN
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_ready, load_error

    try:
        load_models()

    except Exception as exc:
        model_ready = False
        load_error = str(exc)
        print("MODEL LOAD ERROR:", load_error)

    yield


app = FastAPI(
    title="Femora AI API",
    description="Research prototype for femoral CT age and sex estimation.",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Development only; restrict for deployment.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# 4. CT VOLUME LOADING
# =========================================================

def load_volume(file_bytes, filename):
    name = filename.lower()

    if name.endswith(".npy"):
        volume = np.load(
            io.BytesIO(file_bytes),
            allow_pickle=False
        )

    elif name.endswith(".nii") or name.endswith(".nii.gz"):
        import nibabel as nib

        suffix = ".nii.gz" if name.endswith(".nii.gz") else ".nii"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=True
        ) as temp:

            temp.write(file_bytes)
            temp.flush()

            nii = nib.load(temp.name)
            arr = nii.get_fdata(dtype=np.float32)

        if arr.ndim != 3:
            raise ValueError("NIfTI volume must be 3-dimensional.")

        # Convert nibabel X,Y,Z layout to Z,Y,X slices.
        volume = np.transpose(arr, (2, 1, 0))

    else:
        raise ValueError(
            "Unsupported file. Upload .npy, .nii or .nii.gz"
        )

    volume = np.asarray(volume, dtype=np.float32)

    if volume.ndim != 3:
        raise ValueError(
            f"Expected 3D CT volume, received shape {volume.shape}"
        )

    if min(volume.shape) < 2:
        raise ValueError("CT volume dimensions are too small.")

    if not np.isfinite(volume).all():
        raise ValueError("CT volume contains NaN or infinite values.")

    return volume


# =========================================================
# 5. PREPROCESS CT INTO 32 SLICES
# =========================================================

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


# =========================================================
# 6. SWIN-TINY FEATURE EXTRACTION
# =========================================================

def extract_swin_features(images):
    all_features = []

    with torch.inference_mode():

        for start in range(0, len(images), 8):
            batch = images[start:start + 8].to(DEVICE)

            features = swin_model(batch)

            all_features.append(
                features.detach().cpu()
            )

    features = torch.cat(all_features, dim=0)

    if tuple(features.shape) != (32, FEATURE_DIM):
        raise RuntimeError(
            f"Unexpected Swin features: {tuple(features.shape)}"
        )

    return features.numpy().astype(np.float32)


# =========================================================
# 7. PREDICTION
# =========================================================

def predict_from_volume(volume):

    images = preprocess_volume(volume)

    features = extract_swin_features(images)

    # Training normalization statistics.
    feature_mean = np.asarray(
        checkpoint_data["feature_mean"],
        dtype=np.float32
    )

    feature_std = np.asarray(
        checkpoint_data["feature_std"],
        dtype=np.float32
    )

    feature_std = np.maximum(feature_std, 1e-6)

    normalized = (features - feature_mean) / feature_std

    x = torch.tensor(
        normalized,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        output = fusion_model(x)

        age_standardized = output["age"].item()

        predicted_age = (
            age_standardized *
            float(checkpoint_data["age_std"]) +
            float(checkpoint_data["age_mean"])
        )

        male_probability = torch.sigmoid(
            output["sex_logits"]
        ).item()

        predicted_sex = (
            "Male" if male_probability >= 0.5
            else "Female"
        )

        attention = (
            output["attention"]
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
        )

    return {
        "predicted_age_years": round(float(predicted_age), 2),
        "predicted_sex": predicted_sex,
        "male_probability": round(float(male_probability), 4),
        "female_probability": round(float(1 - male_probability), 4),
        "attention_weights": [
            round(float(v), 6) for v in attention
        ],
        "feature_shape": list(features.shape)
    }


# =========================================================
# 8. API ROUTES
# =========================================================

@app.get("/")
def home():
    return {
        "project": "Femora AI",
        "version": "2.0.0",
        "message": "Femoral CT research API",
        "model_ready": model_ready
    }


@app.get("/health")
def health():
    return {
        "status": "ready" if model_ready else "unavailable",
        "device": str(DEVICE),
        "model_ready": model_ready,
        "error": load_error
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not model_ready:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {load_error}"
        )

    filename = file.filename or ""

    allowed = (
        filename.lower().endswith(".npy")
        or filename.lower().endswith(".nii")
        or filename.lower().endswith(".nii.gz")
    )

    if not allowed:
        raise HTTPException(
            status_code=400,
            detail="Upload only .npy, .nii or .nii.gz files."
        )

    try:
        file_bytes = await file.read()

        if len(file_bytes) == 0:
            raise ValueError("Uploaded file is empty.")

        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("Upload exceeds the 512 MB limit.")

        volume = load_volume(file_bytes, filename)

        result = predict_from_volume(volume)

        return {
            "success": True,
            "project": "Femora AI",
            "model": "Swin-Tiny + BiLSTM-Attention-v2",
            "input_filename": filename,
            "volume_shape": list(volume.shape),
            "device": str(DEVICE),
            "prediction": result,
            "disclaimer": (
                "Exploratory research prototype only. "
                "Not validated for clinical or forensic decisions."
            )
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    finally:
        await file.close()


print("Femora AI backend source loaded.")