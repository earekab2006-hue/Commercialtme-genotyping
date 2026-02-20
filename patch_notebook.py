#!/usr/bin/env python3
"""
TME-Inferred Genotyping — Notebook Patcher

Modifies the Kaggle notebook to:
1. Store trained model objects + feature lists in ALL_FULL
2. Add a model export cell at the end that saves .joblib artifacts

Usage:
    python patch_notebook.py nature__2_.ipynb
    # Produces: nature__2__patched.ipynb

Then run the patched notebook on Kaggle and download the models/ directory.
"""

import json
import sys
import copy

def patch_notebook(input_path: str, output_path: str = None):
    if output_path is None:
        output_path = input_path.replace(".ipynb", "_patched.ipynb")

    with open(input_path) as f:
        nb = json.load(f)

    cells = nb["cells"]
    patches_applied = 0

    # ─────────────────────────────────────────────────────────────────
    # PATCH 1: Cell 14 (GBM) — EGFR and TP53 ALL_FULL appends
    # BRCA (cell 16) already stores model_obj. GBM, LUAD, CRC do not.
    # ─────────────────────────────────────────────────────────────────

    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue

        src = "".join(cell["source"])

        # ── Patch GBM cell: add model_obj and features to ALL_FULL ──
        if "GBM  —  TCGA → CPTAC EXTERNAL VALIDATION" in src:
            old1 = "ALL_FULL.append({**ALL_RESULTS[-1], 'y_true': y_cptac_egfr[cc].values,\n                     'y_prob': r['y_prob'], 'test_ids': cc})"
            new1 = "ALL_FULL.append({**ALL_RESULTS[-1], 'y_true': y_cptac_egfr[cc].values,\n                     'y_prob': r['y_prob'], 'test_ids': cc,\n                     'model_obj': r['model'], 'features': r['features']})"

            old2 = "ALL_FULL.append({**ALL_RESULTS[-1], 'y_true': tp53_cptac[cte].values,\n                             'y_prob': r2['y_prob'], 'test_ids': cte})"
            new2 = "ALL_FULL.append({**ALL_RESULTS[-1], 'y_true': tp53_cptac[cte].values,\n                             'y_prob': r2['y_prob'], 'test_ids': cte,\n                             'model_obj': r2['model'], 'features': r2['features']})"

            new_src = src.replace(old1, new1).replace(old2, new2)
            if new_src != src:
                cell["source"] = [new_src]
                patches_applied += 1
                print(f"  ✓ Patched cell {i}: GBM — added model storage to ALL_FULL")

        # ── Patch BRCA cell: already has model_obj but missing features ──
        elif "BRCA  —  TCGA → METABRIC EXTERNAL VALIDATION" in src:
            old = "'model_obj': r['model']})"
            new = "'model_obj': r['model'], 'features': r['features']})"
            new_src = src.replace(old, new)
            if new_src != src:
                cell["source"] = [new_src]
                patches_applied += 1
                print(f"  ✓ Patched cell {i}: BRCA — added features to ALL_FULL")

        # ── Patch LUAD cell ──
        elif "LUAD  —  TCGA → GSE72094 EXTERNAL VALIDATION" in src:
            old = "ALL_FULL.append({**ALL_RESULTS[-1], 'y_true': yte.values,\n                         'y_prob': r['y_prob'], 'test_ids': cte})"
            new = "ALL_FULL.append({**ALL_RESULTS[-1], 'y_true': yte.values,\n                         'y_prob': r['y_prob'], 'test_ids': cte,\n                         'model_obj': r['model'], 'features': r['features']})"

            new_src = src.replace(old, new, 1)  # Replace first occurrence only
            if new_src != src:
                cell["source"] = [new_src]
                patches_applied += 1
                print(f"  ✓ Patched cell {i}: LUAD — added model storage to ALL_FULL")

        # ── Patch CRC cell ──
        elif "CRC  —  TCGA → GSE39582 EXTERNAL VALIDATION" in src:
            old = "ALL_FULL.append({**ALL_RESULTS[-1], 'y_true': yte.values,\n                         'y_prob': r['y_prob'], 'test_ids': cte})"
            new = "ALL_FULL.append({**ALL_RESULTS[-1], 'y_true': yte.values,\n                         'y_prob': r['y_prob'], 'test_ids': cte,\n                         'model_obj': r['model'], 'features': r['features']})"

            new_src = src.replace(old, new, 1)
            if new_src != src:
                cell["source"] = [new_src]
                patches_applied += 1
                print(f"  ✓ Patched cell {i}: CRC — added model storage to ALL_FULL")

    # ─────────────────────────────────────────────────────────────────
    # PATCH 2: Add model export cell at the end of the notebook
    # ─────────────────────────────────────────────────────────────────

    export_code = '''# ═══════════════════════════════════════════════════════════
# MODEL EXPORT — Save trained models as .joblib artifacts
# ═══════════════════════════════════════════════════════════
import joblib
import os

EXPORT_DIR = '/kaggle/working/models'
os.makedirs(EXPORT_DIR, exist_ok=True)

print("=" * 70)
print("EXPORTING MODEL ARTIFACTS")
print("=" * 70)

exported = 0
for entry in ALL_FULL:
    cancer = entry['cancer']
    driver = entry['driver']
    model_obj = entry.get('model_obj')
    features = entry.get('features')

    if model_obj is None or features is None:
        print(f"  ✗ {cancer}/{driver} — no model object stored. Skipping.")
        continue

    filename = f"{cancer.lower()}_{driver.lower()}.joblib"
    filepath = os.path.join(EXPORT_DIR, filename)

    artifact = {
        'model': model_obj,
        'model_name': entry.get('model', 'unknown'),
        'features': features,
        'training_meta': {
            'cancer': cancer,
            'driver': driver,
            'train_n': entry.get('train_n', 0),
            'train_pos': entry.get('train_pos', 0),
            'cv_auc': round(entry.get('cv_auc', 0), 4),
            'ext_auc': round(entry.get('ext_auc', 0), 4),
            'ext_cohort': entry.get('ext_cohort', ''),
            'ext_platform': entry.get('ext_platform', ''),
        }
    }
    joblib.dump(artifact, filepath)
    print(f"  ✓ {filename:40s}  CV={entry.get('cv_auc',0):.3f}  "
          f"Ext={entry.get('ext_auc',0):.3f}  ({len(features)} features)")
    exported += 1

print(f"\\n{'='*70}")
print(f"Exported {exported}/{len(ALL_FULL)} model artifacts to {EXPORT_DIR}")
print(f"Download these files and place in tme-genotyping-pkg/models/")
print(f"{'='*70}")
'''

    export_cell = {
        "cell_type": "code",
        "source": [export_code],
        "metadata": {"trusted": True},
        "outputs": [],
        "execution_count": None,
    }

    # Insert before the final summary cell
    cells.append(export_cell)
    patches_applied += 1
    print(f"  ✓ Added model export cell at end of notebook")

    # ─────────────────────────────────────────────────────────────────
    # Save patched notebook
    # ─────────────────────────────────────────────────────────────────

    nb["cells"] = cells
    with open(output_path, "w") as f:
        json.dump(nb, f, indent=1)

    print(f"\n{'='*70}")
    print(f"Applied {patches_applied} patches")
    print(f"Saved to: {output_path}")
    print(f"\nNext steps:")
    print(f"  1. Upload {output_path} to Kaggle")
    print(f"  2. Run all cells")
    print(f"  3. Download /kaggle/working/models/*.joblib")
    print(f"  4. Place .joblib files in tme-genotyping-pkg/models/")
    print(f"{'='*70}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python patch_notebook.py <notebook.ipynb> [output.ipynb]")
        sys.exit(1)
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    patch_notebook(input_path, output_path)
