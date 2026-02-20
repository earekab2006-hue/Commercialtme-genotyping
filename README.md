# TME-Inferred Genotyping

**Predict cancer driver mutations from bulk RNA expression using tumor microenvironment composition signatures.**

Pan-cancer framework covering GBM, BRCA, LUAD, and CRC with 15 driver–cancer pairs, externally validated across independent cohorts and platforms.

> Baker E, Mehaffy N. *Inference of cancer driver mutations from tumor microenvironment composition: a pan-cancer study with cross-platform external validation.* Scientific Reports (submitted).

---

## Quickstart

```bash
# Predict BRCA driver mutations from expression data
python predict.py --input tumor_expression.csv --cancer BRCA

# Predict specific drivers, output as JSON
python predict.py --input samples.tsv --cancer LUAD --drivers STK11 TP53 --format json -o results.json
```

## What This Does

Takes a standard gene expression matrix (genes × samples) and outputs predicted probabilities for cancer driver mutations — without requiring separate IHC, FISH, or targeted sequencing assays.

**Input:** Bulk RNA-seq count matrix (CSV/TSV). RSEM, FPKM, or raw counts. Microarray also supported (cross-platform validated).

**Output:** Per-sample probability scores (0–1) for each driver mutation/amplification.

### Validated Performance (External Cohorts)

| Cancer | Driver | External AUC | Validation Cohort |
|--------|--------|:------------:|-------------------|
| BRCA | ERBB2 amplification | **0.980** | METABRIC (n=1,859) |
| CRC | BRAF mutation | **0.899** | GSE39582 (n=585) |
| BRCA | TP53 mutation | **0.871** | METABRIC |
| GBM | EGFR amplification | **0.794** | CPTAC-GBM (n=65) |

14/15 driver–cancer pairs achieved external validation AUC ≥ 0.65. Cross-platform validated (RNA-seq trained → microarray tested).

---

## Setup

### Option A: Docker (Recommended)

```bash
docker build -t tme-genotyping .
docker run -v /path/to/your/data:/data tme-genotyping \
    python predict.py --input /data/expression.csv --cancer BRCA
```

### Option B: Local Install

```bash
pip install -r requirements.txt
python predict.py --help
```

### Option C: API Server

```bash
pip install -r requirements.txt fastapi uvicorn python-multipart
python api.py
# → http://localhost:8000/docs
```

---

## Input Format

Gene expression matrix with:
- **Rows:** Gene symbols (HUGO nomenclature: EGFR, TP53, CD8A, etc.)
- **Columns:** Sample IDs
- **Values:** Expression levels (counts, FPKM, RSEM — log-transform applied automatically)

Example:
```
Gene,Sample_001,Sample_002,Sample_003
EGFR,1523.4,892.1,2104.7
TP53,445.2,667.8,312.9
CD8A,12.3,89.7,45.1
...
```

Accepts cBioPortal format directly (drops `Entrez_Gene_Id` column automatically).

---

## Cancer Types & Drivers

| Cancer | Drivers | TME Signatures |
|--------|---------|:--------------:|
| **GBM** | EGFR_amp, TP53 | 22 |
| **BRCA** | ERBB2_amp, TP53, CDH1, GATA3, MAP3K1, PIK3CA | 22 |
| **LUAD** | KRAS, EGFR, TP53, STK11 | 25 |
| **CRC** | KRAS, BRAF, TP53 | 27 |

---

## Model Export (Required First-Time Setup)

The trained model weights (`.joblib` files) must be generated from the Kaggle notebook:

```bash
# 1. Patch the notebook to save model artifacts
python patch_notebook.py nature__2_.ipynb

# 2. Upload nature__2__patched.ipynb to Kaggle with datasets

# 3. Run all cells on Kaggle

# 4. Download /kaggle/working/models/*.joblib

# 5. Place files in this package's models/ directory
```

See `models/README.md` for the complete list of expected model files.

---

## API Usage

```bash
# Start server
python api.py

# Predict (curl)
curl -X POST http://localhost:8000/predict \
    -F "file=@tumor_expr.csv" \
    -F "cancer=BRCA"

# List available models
curl http://localhost:8000/models

# Get signature definitions
curl http://localhost:8000/signatures?cancer=BRCA
```

Interactive docs at `http://localhost:8000/docs` (Swagger UI).

---

## Package Structure

```
tme-genotyping-pkg/
├── predict.py              # CLI inference tool
├── api.py                  # REST API server
├── signatures.json         # TME signature definitions (core IP)
├── models/                 # Trained model artifacts (.joblib)
├── patch_notebook.py       # Patches Kaggle notebook for model export
├── export_models.py        # Standalone export script
├── Dockerfile              # Container deployment
├── requirements.txt        # Pinned dependencies
├── LICENSE                 # All rights reserved (commercial license required)
└── README.md               # This file
```

---

## Licensing

This work is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Academic/non-commercial use permitted with citation. Commercial use requires a separate license agreement. See `LICENSE`.

For commercial licensing inquiries: earekab2006@gmail.com

**Patent:** Methods described herein are the subject of pending patent applications.

---

## Citation

If you use this work in your research, please cite:

```
Baker E, Mehaffy N. Inference of cancer driver mutations from tumor
microenvironment composition: a pan-cancer study with cross-platform
external validation. Scientific Reports (submitted), 2026.
```
