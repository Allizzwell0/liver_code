#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train Cox survival models for PFS or OS and create risk groups.

Outputs per feature group:
  <time_col>_<group>_risk.csv
  <time_col>_<group>_km.png
  <time_col>_metrics.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
sys.path.append(str(THIS_DIR))
from utils import drop_high_missing_columns, remove_high_corr_numeric, split_feature_columns  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--master", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--time_col", default="pfs_months", choices=["pfs_months", "os_months"])
    p.add_argument("--event_col", default=None, help="Default: pfs_event for pfs_months, os_event for os_months")
    p.add_argument("--max_missing", type=float, default=0.25)
    p.add_argument("--corr_threshold", type=float, default=0.70)
    p.add_argument("--max_features", type=int, default=12)
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--penalizer", type=float, default=0.1)
    return p.parse_args()


def import_lifelines():
    try:
        from lifelines import CoxPHFitter, KaplanMeierFitter
        from lifelines.statistics import logrank_test
        from lifelines.utils import concordance_index
    except Exception as e:
        raise RuntimeError("lifelines is required. Install with: pip install lifelines") from e
    return CoxPHFitter, KaplanMeierFitter, logrank_test, concordance_index


def to_design_matrix(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("string").str.strip()
    X = pd.get_dummies(X, dummy_na=False)
    if X.shape[1] == 0:
        return X
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    arr = imputer.fit_transform(X)
    arr = scaler.fit_transform(arr)
    return pd.DataFrame(arr, columns=X.columns, index=X.index)


def prepare_features(df: pd.DataFrame, cols: List[str], args) -> pd.DataFrame:
    X = df[cols].copy()
    X = drop_high_missing_columns(X, args.max_missing)
    num = X.select_dtypes(include=[np.number]).copy()
    other = X[[c for c in X.columns if c not in num.columns]].copy()
    num, _ = remove_high_corr_numeric(num, threshold=args.corr_threshold)
    X = pd.concat([num, other], axis=1)
    return to_design_matrix(X)


def select_features_univariate(X: pd.DataFrame, time: pd.Series, event: pd.Series, max_features: int, penalizer: float) -> List[str]:
    CoxPHFitter, _, _, concordance_index = import_lifelines()
    scores = []
    for c in X.columns:
        tmp = pd.DataFrame({"time": time, "event": event, c: X[c]}).dropna()
        if tmp[c].std() <= 1e-8 or tmp["event"].nunique() < 2:
            continue
        try:
            cph = CoxPHFitter(penalizer=penalizer)
            cph.fit(tmp, duration_col="time", event_col="event")
            risk = cph.predict_partial_hazard(tmp).values.ravel()
            ci = float(concordance_index(tmp["time"], -risk, tmp["event"]))
            scores.append((abs(ci - 0.5), c))
        except Exception:
            continue
    scores.sort(reverse=True)
    return [c for _, c in scores[:max_features]]


def fit_cox(X: pd.DataFrame, time: pd.Series, event: pd.Series, penalizer: float):
    CoxPHFitter, _, _, _ = import_lifelines()
    train = pd.concat([time.rename("time"), event.rename("event"), X], axis=1).dropna()
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(train, duration_col="time", event_col="event")
    return cph


def save_km_plot(df: pd.DataFrame, out_png: Path, title: str) -> float:
    _, KaplanMeierFitter, logrank_test, _ = import_lifelines()
    import matplotlib.pyplot as plt

    low = df[df["risk_group"] == "low"]
    high = df[df["risk_group"] == "high"]
    fig, ax = plt.subplots(figsize=(7, 5))
    kmf = KaplanMeierFitter()
    if len(low) > 0:
        kmf.fit(low["time"], event_observed=low["event"], label="low-risk")
        kmf.plot(ax=ax)
    if len(high) > 0:
        kmf.fit(high["time"], event_observed=high["event"], label="high-risk")
        kmf.plot(ax=ax)
    p_value = float("nan")
    if len(low) > 0 and len(high) > 0:
        lr = logrank_test(low["time"], high["time"], event_observed_A=low["event"], event_observed_B=high["event"])
        p_value = float(lr.p_value)
    ax.set_title(f"{title}\nlog-rank p={p_value:.4g}" if np.isfinite(p_value) else title)
    ax.set_xlabel("months")
    ax.set_ylabel("survival probability")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return p_value


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    event_col = args.event_col or ("pfs_event" if args.time_col == "pfs_months" else "os_event")

    _, _, _, concordance_index = import_lifelines()
    df = pd.read_csv(args.master)
    clinical_cols, radiomics_cols, integrated_cols = split_feature_columns(df)
    feature_sets = {"clinical": clinical_cols, "radiomics": radiomics_cols, "integrated": integrated_cols}

    metrics = []
    for group, cols in feature_sets.items():
        cols = [c for c in cols if c in df.columns]
        needed = ["case_id", args.time_col, event_col] if "case_id" in df.columns else [args.time_col, event_col]
        work = df[needed + cols].copy().dropna(subset=[args.time_col, event_col])
        work = work[work[args.time_col] > 0].copy()
        if len(cols) == 0 or work[event_col].nunique() < 2 or len(work) < 8:
            print(f"Skip {group}: not enough data or no features")
            continue
        X_all = prepare_features(work, cols, args)
        if X_all.shape[1] == 0:
            print(f"Skip {group}: no usable features")
            continue
        time = work[args.time_col].astype(float)
        event = work[event_col].astype(int)
        cv = int(max(2, min(args.cv, len(work))))
        kf = KFold(n_splits=cv, shuffle=True, random_state=args.seed)
        oof_risk = pd.Series(np.nan, index=work.index, dtype=float)

        for train_pos, test_pos in kf.split(work):
            train_idx = work.index[train_pos]
            test_idx = work.index[test_pos]
            selected = select_features_univariate(X_all.loc[train_idx], time.loc[train_idx], event.loc[train_idx], args.max_features, args.penalizer)
            if not selected:
                continue
            cph = fit_cox(X_all.loc[train_idx, selected], time.loc[train_idx], event.loc[train_idx], args.penalizer)
            oof_risk.loc[test_idx] = cph.predict_partial_hazard(X_all.loc[test_idx, selected]).values.ravel()

        ok = oof_risk.notna()
        if ok.sum() < 5:
            print(f"Skip {group}: cross-validation produced too few predictions")
            continue
        ci = float(concordance_index(time.loc[ok], -oof_risk.loc[ok], event.loc[ok]))

        selected_final = select_features_univariate(X_all, time, event, args.max_features, args.penalizer)
        cph_final = fit_cox(X_all[selected_final], time, event, args.penalizer)
        joblib.dump({"model": cph_final, "features": selected_final, "raw_feature_columns": cols, "time_col": args.time_col, "event_col": event_col}, out_dir / f"{args.time_col}_{group}_cox_model.joblib")

        risk_df = pd.DataFrame({
            "case_id": work["case_id"].values if "case_id" in work.columns else work.index.astype(str),
            "time": time.values,
            "event": event.values,
            "oof_risk": oof_risk.values,
        })
        threshold = float(np.nanmedian(risk_df["oof_risk"]))
        risk_df["risk_group"] = np.where(risk_df["oof_risk"] >= threshold, "high", "low")
        risk_csv = out_dir / f"{args.time_col}_{group}_risk.csv"
        risk_df.to_csv(risk_csv, index=False, encoding="utf-8-sig")
        p_value = save_km_plot(risk_df.dropna(subset=["oof_risk"]), out_dir / f"{args.time_col}_{group}_km.png", f"{args.time_col} {group}")

        metrics.append({"feature_group": group, "n": int(len(work)), "events": int(event.sum()), "cv": cv, "c_index_oof": ci, "logrank_p": p_value, "selected_features": ";".join(selected_final)})

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(out_dir / f"{args.time_col}_metrics.csv", index=False, encoding="utf-8-sig")
    print(metrics_df.to_string(index=False))
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
