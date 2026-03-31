#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate liver Dice from saved predictions (pred_liver.npy) against *_seg.b2nd.
Skips unlabeled cases automatically.

Supports label mapping:
  liver_label default 1
  tumor_label default 2
  liver_include_tumor default 1 (LiTS-style liver mask = liver OR tumor)
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import blosc2


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preproc_dir", required=True)
    p.add_argument("--pred_liver_dir", required=True)
    p.add_argument("--out_csv", default=None)
    p.add_argument("--liver_label", type=int, default=1)
    p.add_argument("--tumor_label", type=int, default=2)
    p.add_argument("--liver_include_tumor", type=int, default=1, choices=[0, 1])
    return p.parse_args()


def dice(pred01: np.ndarray, gt01: np.ndarray, eps: float = 1e-5) -> float:
    p = (pred01 > 0).astype(np.float32)
    g = (gt01 > 0).astype(np.float32)
    ps, gs = float(p.sum()), float(g.sum())
    if gs == 0 and ps == 0:
        return 1.0
    if gs == 0 and ps > 0:
        return 0.0
    inter = float((p * g).sum())
    return float((2 * inter + eps) / (ps + gs + eps))


def load_seg(preproc_dir: Path, cid: str) -> np.ndarray:
    seg_b = blosc2.open(urlpath=str(preproc_dir / f"{cid}_seg.b2nd"), mode="r", dparams={"nthreads": 1})
    seg = seg_b[:].astype(np.int16)
    if seg.ndim == 4:
        seg = seg[0]
    return seg


def main():
    args = parse_args()
    preproc_dir = Path(args.preproc_dir)
    pred_dir = Path(args.pred_liver_dir)

    case_ids = [p.stem for p in sorted(preproc_dir.glob("*.pkl"))]
    rows = []
    for cid in case_ids:
        seg_path = preproc_dir / f"{cid}_seg.b2nd"
        if not seg_path.is_file():
            continue

        pred_path = pred_dir / f"{cid}_pred_liver.npy"
        if not pred_path.is_file():
            pred_path = pred_dir / f"{cid}_liver_pred.npy"
        if not pred_path.is_file():
            continue

        seg = load_seg(preproc_dir, cid)
        if int(args.liver_include_tumor) == 1:
            gt = ((seg == int(args.liver_label)) | (seg == int(args.tumor_label))).astype(np.uint8)
        else:
            gt = (seg == int(args.liver_label)).astype(np.uint8)

        pred = (np.load(pred_path) > 0).astype(np.uint8)
        Z, Y, X = gt.shape
        pred = pred[:Z, :Y, :X]

        d = dice(pred, gt)
        rows.append((cid, d, int(gt.sum()), int(pred.sum())))

    if not rows:
        print("[WARN] No labeled cases evaluated.")
        return

    vals = [r[1] for r in rows]
    print(f"[Liver Dice] cases={len(vals)} mean={float(np.mean(vals)):.6f} std={float(np.std(vals)):.6f}")

    if args.out_csv:
        import csv
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["case", "liver_dice", "gt_vox", "pred_vox"])
            w.writerows(rows)
        print("saved:", args.out_csv)


if __name__ == "__main__":
    main()