#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge cleaned clinical table and radiomics feature table by case_id."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clinical_csv", required=True)
    p.add_argument("--radiomics_csv", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--join", choices=["inner", "left"], default="inner")
    return p.parse_args()


def norm_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def main() -> None:
    args = parse_args()
    clinical = pd.read_csv(args.clinical_csv, dtype={"case_id": str})
    radiomics = pd.read_csv(args.radiomics_csv, dtype={"case_id": str})
    clinical["case_id"] = norm_id(clinical["case_id"])
    radiomics["case_id"] = norm_id(radiomics["case_id"])

    master = clinical.merge(radiomics, on="case_id", how=args.join, validate="one_to_one")
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"clinical rows: {len(clinical)}")
    print(f"radiomics rows: {len(radiomics)}")
    print(f"master rows: {len(master)}")
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
