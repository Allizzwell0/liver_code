#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate tumor full-volume Dice on labeled cases (LiTS-style preproc with *_seg.b2nd).
Uses liver predictions from liver_dir to define ROI bbox.

Fixes:
- define backbone/mednext_* from checkpoint
- robust state_dict loading (module./net.)
- allow tumor_label / liver_label mapping for personal datasets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple, List, Optional

import blosc2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.unet3D import UNet3D
from tumor_postprocess import TumorPostprocessConfig, postprocess_tumor_prob


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preproc_dir", type=str, required=True)
    p.add_argument("--ckpt_tumor", type=str, required=True)
    p.add_argument("--liver_dir", type=str, required=True, help="contains <case>_pred_liver.npy and optionally <case>_prob_liver.npy")

    p.add_argument("--out_dir", type=str, default="eval_tumor_full")
    p.add_argument("--split", type=str, choices=["all", "train", "val"], default="val")
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_cases", type=int, default=-1)

    p.add_argument("--patch_size", type=int, nargs=3, default=[96, 160, 160])
    p.add_argument("--stride", type=int, nargs=3, default=[48, 80, 80])
    p.add_argument("--bbox_margin", type=int, default=24)

    p.add_argument("--postprocess_json", type=str, default=None)

    # postprocess if no json
    p.add_argument("--thr", type=float, default=0.425)
    p.add_argument("--use_hysteresis", type=int, default=0, choices=[0, 1])
    p.add_argument("--q_high", type=float, default=99.5)
    p.add_argument("--seed_floor", type=float, default=0.5)
    p.add_argument("--low_ratio", type=float, default=0.5)
    p.add_argument("--low_floor", type=float, default=0.2)
    p.add_argument("--min_cc", type=int, default=50)
    p.add_argument("--tubular_aspect", type=float, default=0.0)
    p.add_argument("--tubular_thickness", type=int, default=0)

    # label mapping
    p.add_argument("--liver_label", type=int, default=1)
    p.add_argument("--tumor_label", type=int, default=2)
    p.add_argument("--liver_include_tumor", type=int, default=1, choices=[0, 1])

    p.add_argument("--save_npy", action="store_true")
    return p.parse_args()


def list_case_ids(preproc_dir: Path, split: str, train_ratio: float, seed: int) -> List[str]:
    case_ids = [p.stem for p in sorted(preproc_dir.glob("*.pkl"))]
    if split == "all":
        return case_ids
    import random
    rng = random.Random(seed)
    rng.shuffle(case_ids)
    n_train = int(len(case_ids) * train_ratio)
    return case_ids[:n_train] if split == "train" else case_ids[n_train:]


def load_case_b2nd(preproc_dir: Path, case_id: str) -> np.ndarray:
    data_b = blosc2.open(urlpath=str(preproc_dir / f"{case_id}.b2nd"), mode="r", dparams={"nthreads": 1})
    return data_b[:].astype(np.float32)


def load_seg_b2nd(preproc_dir: Path, case_id: str) -> np.ndarray:
    seg_b = blosc2.open(urlpath=str(preproc_dir / f"{case_id}_seg.b2nd"), mode="r", dparams={"nthreads": 1})
    seg = seg_b[:].astype(np.int16)
    if seg.ndim == 4:
        seg = seg[0]
    return seg


def _load_liver_from_dir(liver_dir: Path, case_id: str):
    m = None
    p = liver_dir / f"{case_id}_pred_liver.npy"
    if p.is_file():
        m = np.load(p).astype(np.uint8)
    else:
        p2 = liver_dir / f"{case_id}_liver_pred.npy"
        if p2.is_file():
            m = np.load(p2).astype(np.uint8)

    prob = None
    pprob = liver_dir / f"{case_id}_prob_liver.npy"
    if pprob.is_file():
        prob = np.load(pprob).astype(np.float32)
    return m, prob


def bbox_from_mask(mask: np.ndarray, margin: int) -> Optional[Tuple[int, int, int, int, int, int]]:
    idx = np.where(mask > 0)
    if idx[0].size == 0:
        return None
    z0, z1 = int(idx[0].min()), int(idx[0].max())
    y0, y1 = int(idx[1].min()), int(idx[1].max())
    x0, x1 = int(idx[2].min()), int(idx[2].max())
    z0 -= margin; y0 -= margin; x0 -= margin
    z1 += margin; y1 += margin; x1 += margin
    Z, Y, X = mask.shape
    z0 = max(0, min(z0, Z - 1)); z1 = max(0, min(z1, Z - 1))
    y0 = max(0, min(y0, Y - 1)); y1 = max(0, min(y1, Y - 1))
    x0 = max(0, min(x0, X - 1)); x1 = max(0, min(x1, X - 1))
    return z0, z1, y0, y1, x0, x1


def pad_to_min(volume: torch.Tensor, patch: Tuple[int, int, int]) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    _, _, Z, Y, X = volume.shape
    pz, py, px = patch
    pad_z = max(0, pz - Z)
    pad_y = max(0, py - Y)
    pad_x = max(0, px - X)
    if pad_z or pad_y or pad_x:
        volume = F.pad(volume, (0, pad_x, 0, pad_y, 0, pad_z))
    return volume, (Z, Y, X)


@torch.inference_mode()
def sliding_window_prob(volume, model, patch_size, stride, num_classes):
    model.eval()
    volume, orig = pad_to_min(volume, patch_size)
    _, _, Z, Y, X = volume.shape
    pz, py, px = patch_size
    sz, sy, sx = stride

    prob = torch.zeros((num_classes, Z, Y, X), device=volume.device, dtype=torch.float32)
    w = torch.zeros((1, Z, Y, X), device=volume.device, dtype=torch.float32)

    z_starts = list(range(0, max(Z - pz + 1, 1), sz))
    y_starts = list(range(0, max(Y - py + 1, 1), sy))
    x_starts = list(range(0, max(X - px + 1, 1), sx))
    if z_starts[-1] + pz < Z:
        z_starts.append(Z - pz)
    if y_starts[-1] + py < Y:
        y_starts.append(Y - py)
    if x_starts[-1] + px < X:
        x_starts.append(X - px)

    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                patch = volume[:, :, z0:z0+pz, y0:y0+py, x0:x0+px]
                out = model(patch)
                logits = out["logits"] if isinstance(out, dict) else (out[0] if isinstance(out, (tuple, list)) else out)
                probs = torch.softmax(logits, dim=1)[0]
                prob[:, z0:z0+pz, y0:y0+py, x0:x0+px] += probs
                w[:, z0:z0+pz, y0:y0+py, x0:x0+px] += 1.0

    prob = prob / torch.clamp_min(w, 1.0)
    oZ, oY, oX = orig
    return prob[:, :oZ, :oY, :oX]


def load_model(ckpt_path: str, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    in_channels = int(ckpt.get("in_channels", 1))
    num_classes = int(ckpt.get("num_classes", 2))
    use_coords = bool(ckpt.get("use_coords", False))
    use_sdf_head = bool(ckpt.get("use_sdf_head", False))

    backbone = str(ckpt.get("backbone", "unet")).lower()
    mednext_k = int(ckpt.get("mednext_k", 7))
    mednext_expansion = int(ckpt.get("mednext_expansion", 4))
    mednext_blocks = int(ckpt.get("mednext_blocks", 2))

    model = UNet3D(
        in_channels=in_channels,
        num_classes=num_classes,
        base_filters=32,
        dropout_p=float(ckpt.get("dropout_p", 0.0)),
        use_coords=use_coords,
        use_sdf_head=use_sdf_head,
        backbone=backbone,
        mednext_k=mednext_k,
        mednext_expansion=mednext_expansion,
        mednext_blocks=mednext_blocks,
    ).to(device)

    sd = ckpt["model_state"]
    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model_has_net = any(k.startswith("net.") for k in model.state_dict().keys())
    sd_has_net = any(k.startswith("net.") for k in sd.keys())
    if model_has_net and (not sd_has_net):
        sd = {("net." + k): v for k, v in sd.items()}
    elif (not model_has_net) and sd_has_net:
        sd = {k.replace("net.", "", 1): v for k, v in sd.items()}

    model.load_state_dict(sd, strict=True)
    model.eval()
    meta = dict(in_channels=in_channels, num_classes=num_classes)
    return model, meta


def dice(pred01: np.ndarray, gt01: np.ndarray, eps: float = 1e-5) -> float:
    p = (pred01 > 0).astype(np.float32)
    g = (gt01 > 0).astype(np.float32)
    ps = float(p.sum()); gs = float(g.sum())
    if gs == 0 and ps == 0:
        return 1.0
    if gs == 0 and ps > 0:
        return 0.0
    inter = float((p * g).sum())
    return float((2 * inter + eps) / (ps + gs + eps))


def main():
    args = parse_args()
    blosc2.set_nthreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preproc_dir = Path(args.preproc_dir)
    liver_dir = Path(args.liver_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, meta = load_model(args.ckpt_tumor, device)
    tumor_in_ch = int(meta["in_channels"])

    # postprocess cfg
    if args.postprocess_json:
        j = json.load(open(args.postprocess_json, "r", encoding="utf-8"))
        cfgd = j["cfg"] if isinstance(j, dict) and ("cfg" in j) else j
        cfg = TumorPostprocessConfig(**cfgd)
    else:
        cfg = TumorPostprocessConfig(
            thr=float(args.thr),
            use_hysteresis=bool(args.use_hysteresis),
            q_high=float(args.q_high),
            seed_floor=float(args.seed_floor),
            low_ratio=float(args.low_ratio),
            low_floor=float(args.low_floor),
            min_cc=int(args.min_cc),
            tubular_aspect=float(args.tubular_aspect),
            tubular_thickness=int(args.tubular_thickness),
        )
    print("[Tumor] postprocess cfg:", cfg)

    patch_size = tuple(args.patch_size)
    stride = tuple(args.stride)

    case_ids = list_case_ids(preproc_dir, args.split, args.train_ratio, args.seed)
    if args.max_cases > 0:
        case_ids = case_ids[: args.max_cases]

    print(f"[Eval] split={args.split} cases={len(case_ids)}")

    dices = []
    for cid in tqdm(case_ids, desc="Eval-Tumor", unit="case"):
        seg_path = preproc_dir / f"{cid}_seg.b2nd"
        if not seg_path.is_file():
            continue  # skip unlabeled

        img_np = load_case_b2nd(preproc_dir, cid)
        seg = load_seg_b2nd(preproc_dir, cid)

        # GT masks with label mapping
        gt_tumor = (seg == int(args.tumor_label)).astype(np.uint8)
        if int(args.liver_include_tumor) == 1:
            gt_liver = ((seg == int(args.liver_label)) | (seg == int(args.tumor_label))).astype(np.uint8)
        else:
            gt_liver = (seg == int(args.liver_label)).astype(np.uint8)

        liver_pred, liver_prob = _load_liver_from_dir(liver_dir, cid)
        if liver_pred is None:
            raise FileNotFoundError(f"Missing liver_pred for {cid} in {liver_dir}")
        Z, Y, X = gt_liver.shape
        liver_pred = liver_pred[:Z, :Y, :X].astype(np.uint8)

        b = bbox_from_mask(liver_pred, margin=int(args.bbox_margin))
        if b is None:
            pred_tumor = np.zeros_like(gt_tumor, dtype=np.uint8)
        else:
            z0, z1, y0, y1, x0, x1 = b
            img_roi = img_np[:, z0:z1+1, y0:y1+1, x0:x1+1]

            if tumor_in_ch == 1:
                in_roi = img_roi
            else:
                # prior channel
                if liver_prob is not None:
                    prior_full = liver_prob[:Z, :Y, :X].astype(np.float32)
                else:
                    prior_full = liver_pred.astype(np.float32)
                prior_roi = prior_full[z0:z1+1, y0:y1+1, x0:x1+1][None, ...]
                in_roi = np.concatenate([img_roi, prior_roi], axis=0)

            vol_roi = torch.from_numpy(in_roi[None, ...]).to(device)
            prob_roi = sliding_window_prob(vol_roi, model, patch_size, stride, num_classes=2)
            prob_t = prob_roi[1].detach().cpu().numpy().astype(np.float32)

            prob_full = np.zeros_like(gt_tumor, dtype=np.float32)
            prob_full[z0:z1+1, y0:y1+1, x0:x1+1] = prob_t
            pred_tumor = postprocess_tumor_prob(prob_full, liver_pred.astype(np.uint8), cfg).astype(np.uint8)

            if args.save_npy:
                np.save(out_dir / f"{cid}_tumor_pred.npy", pred_tumor.astype(np.uint8))
                np.save(out_dir / f"{cid}_tumor_gt.npy", gt_tumor.astype(np.uint8))

        d = dice(pred_tumor, gt_tumor)
        dices.append(d)

    if dices:
        print("============================================================")
        print(f"[Tumor Dice] split={args.split} cases={len(dices)}")
        print(f"  Mean={float(np.mean(dices)):.6f}  Std={float(np.std(dices)):.6f}")
        print("============================================================")
    else:
        print("[WARN] No labeled cases evaluated.")


if __name__ == "__main__":
    main()