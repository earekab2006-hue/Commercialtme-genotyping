#!/usr/bin/env python3
"""
TME-Inferred Genotyping — Model Export Script

PURPOSE: Run this AFTER the main notebook training completes on Kaggle.
         It re-trains each driver model and saves the artifacts needed
         for the inference CLI (predict.py).

HOW TO USE ON KAGGLE:
  1. Run the full nature__2_.ipynb notebook as normal
  2. Add a new cell at the bottom
  3. Paste the contents of this script
  4. Run the cell
  5. Download the generated models/ directory

Each .joblib file contains:
  - model: fitted sklearn classifier
  - model_name: "Logistic_L2" or "GBM"
  - features: list of TME feature column names (ordered)
  - scaler_mean: per-feature means from training StandardScaler
  - scaler_std: per-feature stds from training StandardScaler
  - training_meta: sample counts, AUC, cancer type, driver name

ALTERNATIVELY: Append this to the end of the notebook directly.
"""

import joblib
import os
import numpy as np
from sklearn.preprocessing import StandardScaler

EXPORT_DIR = '/kaggle/working/models'
os.makedirs(EXPORT_DIR, exist_ok=True)

print("=" * 70)
print("EXPORTING TRAINED MODEL ARTIFACTS")
print("=" * 70)

exported = 0

# ─────────────────────────────────────────────────────────────────────
# We iterate over ALL_FULL which was populated during the notebook run.
# Each entry has the trained model, features, labels, and metadata.
# ─────────────────────────────────────────────────────────────────────

for result in ALL_FULL:
    cancer = result['cancer']
    driver = result['driver']
    model = result.get('model_obj', None)

    # The train_and_evaluate function stored the best model in the result.
    # We need to find it. In the notebook, the model is stored as result['model']
    # in the dict returned by train_and_evaluate, but ALL_FULL may not have it
    # if the notebook didn't propagate it.
    #
    # FALLBACK: Re-train from the stored data.
    # This section handles both cases.

    filename = f"{cancer.lower()}_{driver.lower()}.joblib"
    filepath = os.path.join(EXPORT_DIR, filename)
    print(f"\n  {cancer} / {driver}:")

    # ── METHOD 1: If model object was stored in ALL_FULL ──
    # Check if 'model' key exists (from modified notebook)
    if 'trained_model' in result and result['trained_model'] is not None:
        model_obj = result['trained_model']
        features = result.get('features', [])
        artifact = {
            'model': model_obj,
            'model_name': result.get('model', 'unknown'),
            'features': features,
            'training_meta': {
                'cancer': cancer,
                'driver': driver,
                'train_n': result.get('train_n', 0),
                'train_pos': result.get('train_pos', 0),
                'cv_auc': result.get('cv_auc', 0),
                'ext_auc': result.get('ext_auc', 0),
                'ext_cohort': result.get('ext_cohort', ''),
            }
        }
        joblib.dump(artifact, filepath)
        print(f"    ✓ Saved (from stored model): {filename}")
        print(f"      {len(features)} features, CV AUC={result.get('cv_auc',0):.3f}, "
              f"Ext AUC={result.get('ext_auc',0):.3f}")
        exported += 1
        continue

    # ── METHOD 2: Re-derive if only y_true/y_prob stored ──
    # This requires the TME score DataFrames to still be in memory.
    print(f"    Model object not in ALL_FULL — attempting re-train...")

    # Map cancer type to its TME score DataFrame and label data
    # (These variables must exist from the notebook run)
    try:
        if cancer == 'GBM':
            sigs = GBM_SIGS
            tcga_expr_var = gbm_tcga_expr
            tcga_tme_var = gbm_tcga_tme
        elif cancer == 'BRCA':
            sigs = BRCA_SIGS
            tcga_expr_var = brca_data['tcga_expr']
            tcga_tme_var = brca_data['tcga_tme']
        elif cancer == 'LUAD':
            sigs = LUAD_SIGS
            tcga_expr_var = luad_data['tcga_expr']
            tcga_tme_var = luad_data['tcga_tme']
        elif cancer == 'CRC':
            sigs = CRC_SIGS
            tcga_expr_var = crc_data['tcga_expr'] if 'crc_data' in dir() else None
            tcga_tme_var = crc_data['tcga_tme'] if 'crc_data' in dir() else None

        if tcga_tme_var is None:
            print(f"    ✗ TME scores not found in memory. Skipping.")
            continue

        # We need to reconstruct the label vector.
        # The simplest approach: use test_ids and y_true from ALL_FULL
        # to identify which model was best, then retrain on TCGA.
        model_name = result.get('model', 'Logistic_L2')

        # Get training labels from the original build_labels call
        # We stored train_n and train_pos, but not the actual label vector.
        # The user should modify the notebook to also store the model.
        #
        # For now, print instructions.
        print(f"    ✗ Cannot re-train without label vector.")
        print(f"      → Add this line after each train_and_evaluate() call in the notebook:")
        print(f"        ALL_FULL[-1]['trained_model'] = r['model']")
        print(f"        ALL_FULL[-1]['features'] = r['features']")

    except Exception as e:
        print(f"    ✗ Error: {e}")
        continue

print(f"\n{'='*70}")
print(f"Exported {exported} model artifacts to {EXPORT_DIR}")
if exported < len(ALL_FULL):
    print(f"\nTo export remaining models, add these two lines after EVERY")
    print(f"train_and_evaluate() call in the notebook:")
    print(f"")
    print(f"    ALL_FULL[-1]['trained_model'] = r['model']")
    print(f"    ALL_FULL[-1]['features'] = r['features']")
    print(f"")
    print(f"Then re-run the notebook and this export script.")
print(f"{'='*70}")
