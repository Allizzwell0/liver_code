#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train response classification models for ORR/DCB/12-month mortality.

Feature groups:
  clinical: columns starting with clin_
  radiomics: columns starting with rad_ or img_
  integrated: clinical + radiomics
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

THIS_DIR = Path(__file__).resolve().parent
sys.path.append(str(THIS_DIR))
from utils import drop_high_missing_columns, remove_high_corr_numeric, split_feature_columns  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--master", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--label", default="orr_label", choices=["orr_label", "dcb_label", "mortality_12m_label"])
    p.add_argument("--max_missing", type=float, default=0.25)
    p.add_argument("--corr_threshold", type=float, default=0.70)
    p.add_argument("--max_features", type=int, default=20)
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    try:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)]), categorical_cols),
        ],
        remainder="drop",
    )


def build_pipeline(X: pd.DataFrame, max_features: int) -> Pipeline:
    n_raw = max(1, X.shape[1])
    k = max(1, min(int(max_features), n_raw))
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(X)),
            ("variance", VarianceThreshold(threshold=0.0)),
            ("select", SelectKBest(score_func=f_classif, k=k)),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", random_state=0)),
        ]
    )


def valid_cv(y: pd.Series, requested: int) -> int:
    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError(f"Label must have two classes; got {counts.to_dict()}")
    return int(max(2, min(requested, counts.min())))


def evaluate_predictions(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "n": int(len(y_true)),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
    }


def prepare_features(df: pd.DataFrame, cols: List[str], args) -> Tuple[pd.DataFrame, List[str]]:
    X = df[cols].copy()
    X = drop_high_missing_columns(X, args.max_missing)
    numeric = X.select_dtypes(include=[np.number]).copy()
    non_numeric = X[[c for c in X.columns if c not in numeric.columns]].copy()
    numeric, dropped_corr = remove_high_corr_numeric(numeric, threshold=args.corr_threshold)
    X = pd.concat([numeric, non_numeric], axis=1)
    return X, dropped_corr


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.master)
    if args.label not in df.columns:
        raise ValueError(f"Label column not found: {args.label}")

    clinical_cols, radiomics_cols, integrated_cols = split_feature_columns(df)
    feature_sets = {
        "clinical": clinical_cols,
        "radiomics": radiomics_cols,
        "integrated": integrated_cols,
    }

    metrics_rows = []
    pred_table = df[["case_id", args.label]].copy() if "case_id" in df.columns else df[[args.label]].copy()
    for group, cols in feature_sets.items():
        cols = [c for c in cols if c in df.columns]
        work = df[[args.label] + cols].copy().dropna(subset=[args.label])
        y = work[args.label].astype(int)
        if len(cols) == 0:
            print(f"Skip {group}: no feature columns")
            continue
        cv = valid_cv(y, args.cv)
        X, dropped_corr = prepare_features(work, cols, args)
        if X.shape[1] == 0:
            print(f"Skip {group}: no usable feature columns")
            continue
        pipe = build_pipeline(X, args.max_features)
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=args.seed)
        prob = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba")[:, 1]
        met = evaluate_predictions(y.to_numpy(), prob)
        met.update({"feature_group": group, "cv": cv, "used_features_before_onehot": int(X.shape[1]), "dropped_high_corr": len(dropped_corr)})
        metrics_rows.append(met)

        pipe.fit(X, y)
        joblib.dump({"model": pipe, "features": X.columns.tolist(), "label": args.label}, out_dir / f"{args.label}_{group}_model.joblib")
        pred_col = f"{args.label}_{group}_oof_prob"
        pred_table.loc[work.index, pred_col] = prob

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(out_dir / f"{args.label}_metrics.csv", index=False, encoding="utf-8-sig")
    pred_table.to_csv(out_dir / f"{args.label}_predictions.csv", index=False, encoding="utf-8-sig")
    print(metrics.to_string(index=False))
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
