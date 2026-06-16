#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for radiomics-clinical modeling pipeline."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


EXCEL_EPOCH = pd.Timestamp("1899-12-30")


def excel_col_to_idx(col: str) -> int:
    col = str(col).strip().upper()
    if not re.fullmatch(r"[A-Z]+", col):
        raise ValueError(f"Invalid Excel column: {col!r}")
    n = 0
    for ch in col:
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n - 1


def normalize_case_id(x: Any) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float):
        if np.isfinite(x) and float(x).is_integer():
            return str(int(x))
        return str(x).strip()
    s = str(x).strip()
    if re.fullmatch(r"\d+\.0", s):
        return s[:-2]
    return s


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_excel_by_column_config(excel_path: str | Path, config: Dict[str, Any]) -> pd.DataFrame:
    """Read an Excel sheet by exact column letters and validate header text.

    This avoids relying on duplicated Chinese headers such as 肿瘤数量 / 肿瘤大小.
    """
    sheet_name = config.get("sheet_name", 0)
    raw = pd.read_excel(excel_path, sheet_name=sheet_name, header=None, dtype=object, engine="openpyxl")
    if raw.empty:
        raise ValueError("Excel sheet is empty")

    fields: Dict[str, Dict[str, Any]] = {}
    fields["case_id"] = config["id_column"]
    fields.update(config.get("baseline_features", {}))
    fields.update(config.get("outcomes", {}))

    out = pd.DataFrame()
    errors: List[str] = []
    for name, spec in fields.items():
        idx = excel_col_to_idx(spec["column"])
        expected = str(spec["header"])
        actual = "" if idx >= raw.shape[1] else str(raw.iat[0, idx]).strip()
        if actual != expected:
            errors.append(f"{name}: column {spec['column']} expected header {expected!r}, got {actual!r}")
        out[name] = raw.iloc[1:, idx].reset_index(drop=True) if idx < raw.shape[1] else np.nan

    if errors:
        msg = "Clinical Excel header validation failed:\n" + "\n".join(errors)
        raise ValueError(msg)

    out["case_id"] = out["case_id"].map(normalize_case_id)
    out = out[out["case_id"] != ""].copy()
    return out


def _scalar_to_number(x: Any) -> float:
    if x is None or pd.isna(x):
        return float("nan")
    if isinstance(x, pd.Timestamp):
        return float((x - EXCEL_EPOCH) / pd.Timedelta(days=1))
    if hasattr(x, "year") and hasattr(x, "month") and hasattr(x, "day") and not isinstance(x, str):
        try:
            ts = pd.Timestamp(x)
            return float((ts - EXCEL_EPOCH) / pd.Timedelta(days=1))
        except Exception:
            pass
    if isinstance(x, str):
        xs = x.strip()
        if xs in {"", "NA", "N/A", "nan", "None"}:
            return float("nan")
        try:
            return float(xs)
        except Exception:
            return float("nan")
    try:
        return float(x)
    except Exception:
        return float("nan")


def to_numeric_series(s: pd.Series) -> pd.Series:
    return s.map(_scalar_to_number).astype(float)


def excel_serial_to_datetime(s: pd.Series) -> pd.Series:
    vals = to_numeric_series(s)
    return EXCEL_EPOCH + pd.to_timedelta(vals, unit="D")


def values_to_months(values: pd.Series, start_values: pd.Series | None = None) -> pd.Series:
    """Convert values into months.

    Rules:
    - If `values` looks like Excel dates and `start_values` is provided, return date difference / 30.4375.
    - If `values` looks like durations in days, return days / 30.4375.
    - If `values` already looks like months, return unchanged.
    """
    v = to_numeric_series(values)
    if start_values is not None:
        st = to_numeric_series(start_values)
        date_like = (v.dropna() > 20000).mean() > 0.5 if v.notna().any() else False
        start_like = (st.dropna() > 20000).mean() > 0.5 if st.notna().any() else False
        if date_like and start_like:
            diff_days = v - st
            return diff_days / 30.4375
    if not v.notna().any():
        return v
    median = float(v.dropna().median())
    if median > 120:
        return v / 30.4375
    return v


def normalize_response(x: Any) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).strip().upper()
    s = s.replace(" ", "")
    aliases = {
        "完全缓解": "CR",
        "部分缓解": "PR",
        "稳定": "SD",
        "疾病稳定": "SD",
        "进展": "PD",
        "疾病进展": "PD",
    }
    return aliases.get(s, s)


def make_orr_label(response: pd.Series) -> pd.Series:
    r = response.map(normalize_response)
    out = pd.Series(np.nan, index=response.index, dtype="float")
    out[r.isin(["CR", "PR"])] = 1.0
    out[r.isin(["SD", "PD"])] = 0.0
    return out


def make_dcb_label(response: pd.Series, pfs_months: pd.Series, threshold_months: float = 6.0) -> pd.Series:
    r = response.map(normalize_response)
    out = pd.Series(np.nan, index=response.index, dtype="float")
    eligible = r.isin(["CR", "PR", "SD", "PD"]) & pfs_months.notna()
    out[eligible] = 0.0
    out[r.isin(["CR", "PR", "SD"]) & (pfs_months >= threshold_months)] = 1.0
    return out


def clean_categorical(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})


def drop_high_missing_columns(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    keep = []
    for c in df.columns:
        miss = float(df[c].isna().mean())
        if miss <= threshold:
            keep.append(c)
    return df[keep].copy()


def remove_high_corr_numeric(df: pd.DataFrame, threshold: float = 0.70) -> Tuple[pd.DataFrame, List[str]]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) <= 1:
        return df.copy(), []
    corr = df[num_cols].corr(method="pearson").abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return df.drop(columns=to_drop), to_drop


def split_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    clinical = [c for c in df.columns if c.startswith("clin_")]
    radiomics = [c for c in df.columns if c.startswith("rad_") or c.startswith("img_")]
    integrated = clinical + radiomics
    return clinical, radiomics, integrated


def safe_float(x: Any) -> float:
    try:
        y = float(x)
        if math.isfinite(y):
            return y
    except Exception:
        pass
    return float("nan")
