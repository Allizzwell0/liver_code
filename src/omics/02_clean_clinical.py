#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean clinical Excel and create outcome labels.

This script reads by exact Excel column letters from config/clinical_columns.json.
It does not select columns by duplicated Chinese header names.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.append(str(THIS_DIR))
from utils import (  # noqa: E402
    clean_categorical,
    load_json,
    make_dcb_label,
    make_orr_label,
    read_excel_by_column_config,
    to_numeric_series,
    values_to_months,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--excel", required=True)
    p.add_argument("--config", default=str(THIS_DIR / "config" / "clinical_columns.json"))
    p.add_argument("--out_csv", required=True)
    p.add_argument("--os_source", choices=["primary", "followup"], default="primary",
                   help="primary uses F/G; followup uses DM/DN. The config validates exact headers.")
    p.add_argument("--dcb_months", type=float, default=6.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_json(args.config)
    df = read_excel_by_column_config(args.excel, cfg)

    baseline_specs = cfg["baseline_features"]
    out = pd.DataFrame({"case_id": df["case_id"]})

    for name, spec in baseline_specs.items():
        col = f"clin_{name}"
        typ = spec.get("type", "categorical")
        if typ == "numeric":
            out[col] = to_numeric_series(df[name])
        elif typ == "date":
            out[col] = to_numeric_series(df[name])
        else:
            out[col] = clean_categorical(df[name])

    out["best_response_raw"] = df["best_response"].astype("string").str.strip()
    out["orr_label"] = make_orr_label(df["best_response"])

    treatment_start = to_numeric_series(df["treatment_start_date"])
    pfs_time_direct = values_to_months(df["pfs_time"])
    pfs_from_date = values_to_months(df["progression_date"], start_values=treatment_start)
    out["pfs_months"] = pfs_time_direct.fillna(pfs_from_date)
    out["pfs_event"] = to_numeric_series(df["pfs_event"])

    if args.os_source == "primary":
        os_event_col = "os_event_primary"
        os_time_col = "os_time_primary"
    else:
        os_event_col = "os_event_followup"
        os_time_col = "os_time_followup"
    out["os_months"] = values_to_months(df[os_time_col], start_values=treatment_start)
    out["os_event"] = to_numeric_series(df[os_event_col])

    out["dcb_label"] = make_dcb_label(df["best_response"], out["pfs_months"], threshold_months=args.dcb_months)
    out["mortality_12m_label"] = np.where(
        (out["os_event"] == 1) & (out["os_months"] <= 12.0),
        1.0,
        np.where(out["os_months"] >= 12.0, 0.0, np.nan),
    )

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    summary = {
        "rows": int(len(out)),
        "orr_available": int(out["orr_label"].notna().sum()),
        "pfs_available": int((out["pfs_months"].notna() & out["pfs_event"].notna()).sum()),
        "os_available": int((out["os_months"].notna() & out["os_event"].notna()).sum()),
        "mortality_12m_available": int(out["mortality_12m_label"].notna().sum()),
        "os_source": args.os_source,
        "config": str(args.config),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
