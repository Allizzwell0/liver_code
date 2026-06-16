#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create synthetic radiomics features only for testing the modeling code.

This file is not for scientific results. Use 01_extract_radiomics.py for real CT features.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clinical_csv", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--n_features", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    clinical = pd.read_csv(args.clinical_csv, dtype={"case_id": str})
    rng = np.random.default_rng(args.seed)
    rows = []
    for _, r in clinical.iterrows():
        case_id = str(r["case_id"])
        row = {
            "case_id": case_id,
            "img_liver_volume_ml": float(rng.normal(1400, 180)),
            "img_tumor_volume_ml": float(abs(rng.normal(120, 60))),
            "img_background_liver_volume_ml": float(rng.normal(1280, 170)),
        }
        row["img_tumor_liver_ratio"] = row["img_tumor_volume_ml"] / max(row["img_liver_volume_ml"], 1.0)
        for i in range(args.n_features):
            row[f"rad_tumor_demo_{i:03d}"] = float(rng.normal())
        for i in range(args.n_features):
            row[f"rad_liver_demo_{i:03d}"] = float(rng.normal())
        rows.append(row)
    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved synthetic radiomics for code test only: {args.out_csv}")


if __name__ == "__main__":
    main()
