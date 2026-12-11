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

from backend.models.fusion_model import (
    AttentionPooling,
    BiLSTMAttention
)

from backend.utils.volume_loader import load_volume
from backend.services.preprocessing import preprocess_volume

# FEMORA AI - FASTAPI BACKEND
# Research prototype only - not a validated forensic tool.
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "best_model.pt"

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



# =========================================================
# 5. PREPROCESS CT INTO 32 SLICES
# =========================================================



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