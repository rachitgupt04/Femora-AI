# FEMORA AI

Transformer Attention-Based Forensic Age and Sex Estimation
from Femoral CT Images.

## Overview

Femora AI is an exploratory research prototype that uses:
- Pretrained Swin-Tiny for CT slice feature extraction.
- BiLSTM for sequential feature fusion.
- Attention pooling.
- Multi-task age regression and sex classification.
- FastAPI backend.

## Model Architecture

Swin-Tiny -> BiLSTM -> Attention Pooling
           -> Age Regression Head
           -> Sex Classification Head

## Backend

- FastAPI
- PyTorch
- Torchvision
- NumPy
- Nibabel

## Supported Inputs

- .npy
- .nii
- .nii.gz

## API Endpoints

- GET /
- GET /health
- POST /predict

## Running

From the project root:

    uvicorn backend.app:app --host 0.0.0.0 --port 8000

API documentation:

    /docs

## Research Disclaimer

This project is an exploratory research prototype.
It is not validated for clinical or forensic decisions.
Predictions should not be used as definitive evidence.
