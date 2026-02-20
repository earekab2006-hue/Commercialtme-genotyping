#!/usr/bin/env python3
"""
TME-Inferred Genotyping — Inference CLI

Predicts cancer driver mutation status from bulk RNA expression data using
tumor microenvironment (TME) composition signatures.

Usage:
    python predict.py --input tumor_expr.csv --cancer BRCA
    python predict.py --input samples.tsv --cancer LUAD --drivers STK11 TP53
    python predict.py --input expr.csv --cancer BRCA --format json --output results.json

Input: Gene expression matrix (genes × samples). Accepts CSV or TSV.
       Rows = gene symbols, columns = sample IDs.
       Raw counts or FPKM/RSEM; log-transform applied automatically if needed.

Output: Per-sample driver mutation probability scores with metadata.

License: CC BY-NC 4.0. Commercial use requires license. See LICENSE
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PKG_DIR = Path(__file__).parent
SIGNATURES_FILE = PKG_DIR / "signatures.json"
# Check models/ subdirectory first, fall back to package root
MODELS_DIR = PKG_DIR / "models" if (PKG_DIR / "models").exists() else PKG_DIR


def load_signatures(cancer_type: str) -> dict:
    """Load TME signature definitions for a cancer type."""
    with open(SIGNATURES_FILE) as f:
        config = json.load(f)
    if cancer_type not in config["cancer_types"]:
        available = list(config["cancer_types"].keys())
        raise ValueError(f"Unknown cancer type '{cancer_type}'. Available: {available}")
    return config["cancer_types"][cancer_type]


def load_expression(filepath: str) -> pd.DataFrame:
    """
    Load gene expression matrix. Accepts CSV or TSV.
    Returns DataFrame with genes as index, samples as columns.
    """
    sep = "\t" if filepath.endswith((".tsv", ".txt")) else ","
    expr = pd.read_csv(filepath, sep=sep, index_col=0)
    # Drop Entrez_Gene_Id column if present (cBioPortal format)
    if "Entrez_Gene_Id" in expr.columns:
        expr = expr.drop("Entrez_Gene_Id", axis=1)
    expr = expr.select_dtypes(include=[np.number])
    # Ensure genes are rows
    if expr.shape[0] < expr.shape[1]:
        print(f"  Warning: {expr.shape[0]} rows × {expr.shape[1]} cols — "
              "assuming genes are rows. Transpose with --transpose if needed.",
              file=sys.stderr)
    return expr


def score_tme(expr: pd.DataFrame, signatures: dict) -> pd.DataFrame:
    """
    Compute TME cell-type scores from expression data.
    Method: mean log2-expression of marker genes, z-normalized within cohort.
    """
    # Auto log-transform if data appears to be in raw/linear scale
    if expr.iloc[:100, :min(10, expr.shape[1])].max().max() > 1000:
        expr = np.log2(expr.clip(lower=0) + 1)

    genes_available = set(expr.index)
    scores = {}
    gene_coverage = {}

    for cell_type, markers in signatures.items():
        found = [g for g in markers if g in genes_available]
        gene_coverage[cell_type] = {"found": len(found), "total": len(markers),
                                     "missing": [g for g in markers if g not in genes_available]}
        if len(found) >= 2:
            scores[cell_type] = expr.loc[found].astype(float).mean(axis=0)

    if not scores:
        raise ValueError(
            f"No TME scores could be computed. Check gene symbol format. "
            f"Expression matrix has {expr.shape[0]} genes. "
            f"Sample gene names: {list(expr.index[:10])}"
        )

    result = pd.DataFrame(scores)
    scaled = pd.DataFrame(
        StandardScaler().fit_transform(result),
        index=result.index, columns=result.columns
    )
    return scaled, gene_coverage


def predict_drivers(tme_scores: pd.DataFrame, cancer_type: str,
                    driver_config: dict, requested_drivers: list = None) -> dict:
    """
    Run trained models to predict driver mutation probabilities.
    Returns dict of {driver: {sample_id: probability}}.
    """
    results = {}
    available_drivers = list(driver_config.keys())

    if requested_drivers:
        drivers_to_run = [d for d in requested_drivers if d in available_drivers]
        missing = [d for d in requested_drivers if d not in available_drivers]
        if missing:
            print(f"  Warning: drivers not available for {cancer_type}: {missing}",
                  file=sys.stderr)
    else:
        drivers_to_run = available_drivers

    for driver in drivers_to_run:
        model_path = MODELS_DIR / f"{cancer_type.lower()}_{driver.lower()}.joblib"
        if not model_path.exists():
            print(f"  Warning: model file not found: {model_path}", file=sys.stderr)
            continue

        artifact = joblib.load(model_path)
        model = artifact["model"]
        feature_cols = artifact["features"]
        training_meta = artifact.get("training_meta", {})

        # Align features
        available_features = [f for f in feature_cols if f in tme_scores.columns]
        missing_features = [f for f in feature_cols if f not in tme_scores.columns]

        if len(available_features) < len(feature_cols) * 0.5:
            print(f"  Warning: {driver} — too many missing features "
                  f"({len(missing_features)}/{len(feature_cols)}). Skipping.",
                  file=sys.stderr)
            continue

        X = tme_scores[available_features].values
        # Pad missing features with zeros (neutral z-score)
        if missing_features:
            full_X = np.zeros((X.shape[0], len(feature_cols)))
            for i, f in enumerate(feature_cols):
                if f in available_features:
                    col_idx = available_features.index(f)
                    full_X[:, i] = X[:, col_idx]
            X = full_X

        probabilities = model.predict_proba(X)[:, 1]

        results[driver] = {
            "probabilities": dict(zip(tme_scores.index.tolist(),
                                       probabilities.tolist())),
            "model_type": artifact.get("model_name", "unknown"),
            "features_used": available_features,
            "features_missing": missing_features,
            "training_meta": training_meta,
            "driver_info": driver_config[driver],
        }

    return results


def format_output(results: dict, cancer_type: str, gene_coverage: dict,
                  output_format: str = "table") -> str:
    """Format prediction results for output."""
    if output_format == "json":
        output = {
            "cancer_type": cancer_type,
            "gene_coverage": {k: {"found": v["found"], "total": v["total"]}
                              for k, v in gene_coverage.items()},
            "predictions": results,
        }
        return json.dumps(output, indent=2)

    # Table format
    lines = []
    lines.append(f"\n{'='*70}")
    lines.append(f"TME-Inferred Genotyping Results — {cancer_type}")
    lines.append(f"{'='*70}\n")

    # Gene coverage summary
    total_sigs = len(gene_coverage)
    full_coverage = sum(1 for v in gene_coverage.items() if v[1]["found"] == v[1]["total"])
    lines.append(f"TME Signature Coverage: {full_coverage}/{total_sigs} signatures "
                 f"with full gene coverage\n")

    if not results:
        lines.append("No models available. Ensure .joblib files are in models/\n")
        return "\n".join(lines)

    # Get sample IDs from first driver
    first_driver = list(results.keys())[0]
    sample_ids = list(results[first_driver]["probabilities"].keys())

    # Header
    driver_names = list(results.keys())
    header = f"{'Sample':<20s}" + "".join(f"{d:>15s}" for d in driver_names)
    lines.append(header)
    lines.append("-" * len(header))

    # Per-sample scores
    for sid in sample_ids:
        row = f"{str(sid):<20s}"
        for driver in driver_names:
            prob = results[driver]["probabilities"].get(sid, float("nan"))
            row += f"{prob:>15.3f}"
        lines.append(row)

    lines.append(f"\n{'─'*70}")
    lines.append("Scores are predicted probabilities (0–1) of driver mutation/amplification.")
    lines.append("Higher values indicate greater likelihood of the alteration being present.")
    lines.append(f"{'─'*70}\n")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="TME-Inferred Genotyping: predict driver mutations from RNA expression",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py --input tumor_expr.csv --cancer BRCA
  python predict.py --input samples.tsv --cancer LUAD --drivers STK11 TP53
  python predict.py --input expr.csv --cancer BRCA --format json -o results.json

Cancer types: GBM, BRCA, LUAD, CRC
        """,
    )
    parser.add_argument("--input", "-i", required=True,
                        help="Gene expression matrix (genes × samples). CSV or TSV.")
    parser.add_argument("--cancer", "-c", required=True, choices=["GBM", "BRCA", "LUAD", "CRC"],
                        help="Cancer type.")
    parser.add_argument("--drivers", "-d", nargs="*", default=None,
                        help="Specific drivers to predict (default: all for cancer type).")
    parser.add_argument("--format", "-f", default="table", choices=["table", "json"],
                        help="Output format.")
    parser.add_argument("--output", "-o", default=None,
                        help="Output file (default: stdout).")
    parser.add_argument("--transpose", action="store_true",
                        help="Transpose input matrix (if samples are rows).")

    args = parser.parse_args()

    # Load config
    cancer_config = load_signatures(args.cancer)
    print(f"Cancer type: {cancer_config['name']}", file=sys.stderr)
    print(f"Signatures: {cancer_config['n_signatures']} cell-type programs", file=sys.stderr)
    print(f"Available drivers: {list(cancer_config['drivers'].keys())}", file=sys.stderr)

    # Load expression data
    print(f"Loading expression data from {args.input}...", file=sys.stderr)
    expr = load_expression(args.input)
    if args.transpose:
        expr = expr.T
    print(f"  {expr.shape[0]} genes × {expr.shape[1]} samples", file=sys.stderr)

    # Score TME
    print("Computing TME scores...", file=sys.stderr)
    tme_scores, gene_coverage = score_tme(expr, cancer_config["signatures"])
    print(f"  {tme_scores.shape[1]} TME features computed for {tme_scores.shape[0]} samples",
          file=sys.stderr)

    # Predict
    print("Running driver prediction models...", file=sys.stderr)
    results = predict_drivers(tme_scores, args.cancer,
                              cancer_config["drivers"], args.drivers)

    # Output
    output = format_output(results, args.cancer, gene_coverage, args.format)
    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        print(f"Results written to {args.output}", file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()
