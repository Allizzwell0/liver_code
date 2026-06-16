#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QC summary for unlabeled liver/tumor segmentation outputs.

Expected file names from current inference scripts:
  <case_id>_pred_liver.npy       from infer.py
  <case_id>_prob_liver.npy       optional, from infer.py --save_prob
  <case_id>_tumor_pred.npy       from infer_tumor_full.py
  <case_id>_tumor_prob.npy       optional, from infer_tumor_full.py --save_prob
  <case_id>_pred_seg.npy         optional, from infer_tumor_full.py --save_seg

The script does not need ground-truth labels. It reports simple volume and
probability checks that are useful before exporting masks or extracting radiomics.
"""
from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pred_liver_dir", required=True, help="Directory containing <case_id>_pred_liver.npy")
    p.add_argument("--pred_tumor_dir", required=True, help="Directory containing <case_id>_tumor_pred.npy")
    p.add_argument("--out_csv", required=True)
    p.add_argument("--preproc_dir", default=None, help="Optional directory containing <case_id>.pkl for spacing lookup")
    p.add_argument("--spacing_zyx", type=float, nargs=3, default=None, metavar=("SZ", "SY", "SX"), help="Optional voxel spacing in Z Y X order")
    return p.parse_args()


def case_id_from_liver_path(path: Path) -> str:
    suffix = "_pred_liver.npy"
    name = path.name
    if not name.endswith(suffix):
        raise ValueError(f"Unexpected liver prediction filename: {name}; expected suffix {suffix}")
    return name[: -len(suffix)]


def load_mask(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    arr = np.load(path)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D mask at {path}, got shape={arr.shape}")
    return (arr > 0).astype(np.uint8)


def maybe_load_prob(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D probability at {path}, got shape={arr.shape}")
    return arr


def spacing_from_pkl(preproc_dir: Optional[Path], case_id: str) -> Optional[Tuple[float, float, float]]:
    if preproc_dir is None:
        return None
    pkl_path = preproc_dir / f"{case_id}.pkl"
    if not pkl_path.is_file():
        return None
    with open(pkl_path, "rb") as f:
        props = pickle.load(f)
    if isinstance(props, dict) and "target_spacing_zyx" in props:
        sp = props["target_spacing_zyx"]
        if len(sp) == 3:
            return float(sp[0]), float(sp[1]), float(sp[2])
    return None


def bbox_size(mask: np.ndarray) -> Tuple[int, int, int, int, int, int, int, int, int]:
    idx = np.where(mask > 0)
    if idx[0].size == 0:
        return (-1, -1, -1, -1, -1, -1, 0, 0, 0)
    z0, z1 = int(idx[0].min()), int(idx[0].max())
    y0, y1 = int(idx[1].min()), int(idx[1].max())
    x0, x1 = int(idx[2].min()), int(idx[2].max())
    return z0, z1, y0, y1, x0, x1, z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1


def prob_stats(prob: Optional[np.ndarray], prefix: str) -> Dict[str, float]:
    if prob is None:
        return {
            f"{prefix}_prob_min": np.nan,
            f"{prefix}_prob_max": np.nan,
            f"{prefix}_prob_mean": np.nan,
            f"{prefix}_prob_frac_gt_0_1": np.nan,
            f"{prefix}_prob_frac_gt_0_5": np.nan,
        }
    return {
        f"{prefix}_prob_min": float(np.nanmin(prob)),
        f"{prefix}_prob_max": float(np.nanmax(prob)),
        f"{prefix}_prob_mean": float(np.nanmean(prob)),
        f"{prefix}_prob_frac_gt_0_1": float(np.mean(prob > 0.1)),
        f"{prefix}_prob_frac_gt_0_5": float(np.mean(prob > 0.5)),
    }


def main() -> None:
    args = parse_args()
    liver_dir = Path(args.pred_liver_dir)
    tumor_dir = Path(args.pred_tumor_dir)
    preproc_dir = Path(args.preproc_dir) if args.preproc_dir else None

    liver_paths = sorted(liver_dir.glob("*_pred_liver.npy"))
    if not liver_paths:
        raise RuntimeError(f"No *_pred_liver.npy files found in {liver_dir}")

    rows = []
    for liver_path in liver_paths:
        case_id = case_id_from_liver_path(liver_path)
        tumor_path = tumor_dir / f"{case_id}_tumor_pred.npy"
        seg_path = tumor_dir / f"{case_id}_pred_seg.npy"
        liver_prob_path = liver_dir / f"{case_id}_prob_liver.npy"
        tumor_prob_path = tumor_dir / f"{case_id}_tumor_prob.npy"

        liver = load_mask(liver_path)
        tumor = load_mask(tumor_path) if tumor_path.is_file() else np.zeros_like(liver, dtype=np.uint8)
        if tumor.shape != liver.shape:
            z = min(tumor.shape[0], liver.shape[0])
            y = min(tumor.shape[1], liver.shape[1])
            x = min(tumor.shape[2], liver.shape[2])
            tumor = tumor[:z, :y, :x]
            liver = liver[:z, :y, :x]

        spacing = None
        if args.spacing_zyx is not None:
            spacing = tuple(float(v) for v in args.spacing_zyx)
        else:
            spacing = spacing_from_pkl(preproc_dir, case_id)

        if spacing is None:
            voxel_ml = np.nan
        else:
            voxel_ml = float(spacing[0] * spacing[1] * spacing[2] / 1000.0)

        liver_vox = int(liver.sum())
        tumor_vox = int(tumor.sum())
        tumor_inside_liver_vox = int(((tumor > 0) & (liver > 0)).sum())
        tumor_outside_liver_vox = int(((tumor > 0) & (liver == 0)).sum())
        z0, z1, y0, y1, x0, x1, bz, by, bx = bbox_size(liver)
        tz0, tz1, ty0, ty1, tx0, tx1, tbz, tby, tbx = bbox_size(tumor)

        row: Dict[str, object] = {
            "case_id": case_id,
            "shape_zyx": "x".join(str(v) for v in liver.shape),
            "spacing_zyx": "" if spacing is None else "x".join(f"{v:.8g}" for v in spacing),
            "liver_voxels": liver_vox,
            "tumor_voxels": tumor_vox,
            "liver_volume_ml": np.nan if np.isnan(voxel_ml) else liver_vox * voxel_ml,
            "tumor_volume_ml": np.nan if np.isnan(voxel_ml) else tumor_vox * voxel_ml,
            "tumor_liver_ratio": np.nan if liver_vox == 0 else tumor_vox / liver_vox,
            "tumor_inside_liver_voxels": tumor_inside_liver_vox,
            "tumor_outside_liver_voxels": tumor_outside_liver_vox,
            "tumor_outside_liver_frac": np.nan if tumor_vox == 0 else tumor_outside_liver_vox / tumor_vox,
            "liver_bbox_z0": z0,
            "liver_bbox_z1": z1,
            "liver_bbox_y0": y0,
            "liver_bbox_y1": y1,
            "liver_bbox_x0": x0,
            "liver_bbox_x1": x1,
            "liver_bbox_size_z": bz,
            "liver_bbox_size_y": by,
            "liver_bbox_size_x": bx,
            "tumor_bbox_z0": tz0,
            "tumor_bbox_z1": tz1,
            "tumor_bbox_y0": ty0,
            "tumor_bbox_y1": ty1,
            "tumor_bbox_x0": tx0,
            "tumor_bbox_x1": tx1,
            "tumor_bbox_size_z": tbz,
            "tumor_bbox_size_y": tby,
            "tumor_bbox_size_x": tbx,
            "has_combined_seg": int(seg_path.is_file()),
        }
        row.update(prob_stats(maybe_load_prob(liver_prob_path), "liver"))
        row.update(prob_stats(maybe_load_prob(tumor_prob_path), "tumor"))
        rows.append(row)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] QC summary saved: {out_csv} | cases={len(rows)}")


if __name__ == "__main__":
    main()
