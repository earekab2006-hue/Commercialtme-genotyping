#!/usr/bin/env python3
"""
TME-Inferred Genotyping — API Server

Lightweight REST API for running driver mutation predictions.
Intended for due diligence demos and integration testing, not production.

Usage:
    pip install fastapi uvicorn python-multipart
    python api.py
    # Server runs on http://localhost:8000

Endpoints:
    POST /predict         — Upload expression CSV, get driver predictions
    GET  /models          — List available models and metadata
    GET  /signatures      — Return TME signature definitions
    GET  /health          — Health check
"""

import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse

# Import core functions from predict.py
from predict import load_signatures, score_tme, predict_drivers

app = FastAPI(
    title="TME-Inferred Genotyping API",
    description="Predict cancer driver mutations from bulk RNA expression via TME composition",
    version="1.0.0",
)

PKG_DIR = Path(__file__).parent
MODELS_DIR = PKG_DIR / "models" if (PKG_DIR / "models").exists() else PKG_DIR
SIGNATURES_FILE = PKG_DIR / "signatures.json"


@app.get("/health")
def health():
    """Health check."""
    model_files = list(MODELS_DIR.glob("*.joblib")) if MODELS_DIR.exists() else []
    return {
        "status": "ok",
        "models_available": len(model_files),
        "model_files": [f.name for f in model_files],
    }


@app.get("/models")
def list_models():
    """List available models with training metadata."""
    models = {}
    if not MODELS_DIR.exists():
        return {"models": {}, "note": "No models directory found. Run export first."}

    for path in sorted(MODELS_DIR.glob("*.joblib")):
        artifact = joblib.load(path)
        models[path.stem] = {
            "model_name": artifact.get("model_name", "unknown"),
            "n_features": len(artifact.get("features", [])),
            "features": artifact.get("features", []),
            "training_meta": artifact.get("training_meta", {}),
        }
    return {"models": models}


@app.get("/signatures")
def get_signatures(cancer: str = Query(None, description="Filter by cancer type")):
    """Return TME signature definitions."""
    with open(SIGNATURES_FILE) as f:
        config = json.load(f)
    if cancer:
        cancer = cancer.upper()
        if cancer not in config["cancer_types"]:
            raise HTTPException(404, f"Unknown cancer type: {cancer}")
        return config["cancer_types"][cancer]
    return config


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Gene expression matrix (CSV or TSV)"),
    cancer: str = Query(..., description="Cancer type: GBM, BRCA, LUAD, or CRC"),
    drivers: str = Query(None, description="Comma-separated driver list (default: all)"),
):
    """
    Predict driver mutation status from uploaded expression data.

    Input: Gene expression matrix (genes × samples). CSV or TSV.
    Returns: Per-sample probability scores for each driver.
    """
    cancer = cancer.upper()
    if cancer not in ["GBM", "BRCA", "LUAD", "CRC"]:
        raise HTTPException(400, f"Invalid cancer type: {cancer}")

    # Parse drivers
    driver_list = None
    if drivers:
        driver_list = [d.strip() for d in drivers.split(",")]

    # Read uploaded file
    try:
        content = await file.read()
        text = content.decode("utf-8")
        sep = "\t" if file.filename.endswith((".tsv", ".txt")) else ","
        expr = pd.read_csv(io.StringIO(text), sep=sep, index_col=0)
        if "Entrez_Gene_Id" in expr.columns:
            expr = expr.drop("Entrez_Gene_Id", axis=1)
        expr = expr.select_dtypes(include=[np.number])
    except Exception as e:
        raise HTTPException(400, f"Failed to parse expression file: {e}")

    # Load config
    try:
        cancer_config = load_signatures(cancer)
    except ValueError as e:
        raise HTTPException(400, str(e))

    # Score TME
    try:
        tme_scores, gene_coverage = score_tme(expr, cancer_config["signatures"])
    except ValueError as e:
        raise HTTPException(400, f"TME scoring failed: {e}")

    # Predict
    results = predict_drivers(tme_scores, cancer, cancer_config["drivers"], driver_list)

    if not results:
        raise HTTPException(404, "No models available for this cancer type. "
                           "Ensure .joblib files are in models/")

    # Format response
    response = {
        "cancer_type": cancer,
        "n_samples": tme_scores.shape[0],
        "n_tme_features": tme_scores.shape[1],
        "gene_coverage": {
            k: {"found": v["found"], "total": v["total"]}
            for k, v in gene_coverage.items()
        },
        "predictions": {},
    }

    for driver, data in results.items():
        probs = data["probabilities"]
        response["predictions"][driver] = {
            "probabilities": probs,
            "model_type": data["model_type"],
            "n_features_used": len(data["features_used"]),
            "n_features_missing": len(data["features_missing"]),
            "driver_info": data["driver_info"],
            "summary": {
                "mean_probability": round(np.mean(list(probs.values())), 4),
                "median_probability": round(np.median(list(probs.values())), 4),
                "n_above_0.5": sum(1 for p in probs.values() if p > 0.5),
                "n_total": len(probs),
            },
        }

    return JSONResponse(content=response)


if __name__ == "__main__":
    import uvicorn
    print("Starting TME-Inferred Genotyping API server...")
    print("Docs: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
