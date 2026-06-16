#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full-volume tumor inference with sliding window, using liver predictions to define ROI bbox.

Outputs (per case):
  - <out_dir>/<case>_tumor_pred.npy  (uint8 0/1, Z,Y,X)
  - <out_dir>/<case>_tumor_prob.npy  (float32 0..1, Z,Y,X)  [if --save_prob]
  - <out_dir>/<case>_pred_seg.npy    (uint8 labelmap 0/1/2) [if --save_seg]

Key updates:
- robust state_dict loading (module./net. prefixes)
- --no_postprocess option (direct argmax)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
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
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--ckpt_tumor", type=str, required=True)
    p.add_argument("--liver_dir", type=str, required=True)

    p.add_argument("--case_id", type=str, default=None)
    p.add_argument("--patch_size", type=int, nargs=3, default=[96, 160, 160])
    p.add_argument("--stride", type=int, nargs=3, default=[48, 80, 80])

    p.add_argument("--bbox_margin", type=int, default=24)

    p.add_argument("--tumor_prior_type", type=str, default="prob", choices=["prob", "mask"],
                   help="if tumor model expects 2ch input, use liver prior as prob or mask")

    p.add_argument("--liver_bbox_from", type=str, default="mask", choices=["mask", "prob", "union"])
    p.add_argument("--liver_prob_thr", type=float, default=0.1)

    p.add_argument("--postprocess_json", type=str, default=None)
    p.add_argument("--no_postprocess", action="store_true", help="直接 argmax 输出，不做任何后处理")

    # CLI postprocess (used if no json)
    p.add_argument("--thr", type=float, default=0.425)
    p.add_argument("--use_hysteresis", type=int, default=0, choices=[0, 1])
    p.add_argument("--q_high", type=float, default=99.5)
    p.add_argument("--seed_floor", type=float, default=0.5)
    p.add_argument("--low_ratio", type=float, default=0.5)
    p.add_argument("--low_floor", type=float, default=0.2)
    p.add_argument("--min_cc", type=int, default=50)
    p.add_argument("--tubular_aspect", type=float, default=0.0)
    p.add_argument("--tubular_thickness", type=int, default=0)

    p.add_argument("--save_prob", action="store_true")
    p.add_argument("--save_seg", action="store_true", help="save combined seg012 (0 bg / 1 liver / 2 tumor)")
    p.add_argument("--use_amp", type=int, default=1, choices=[0, 1])
    return p.parse_args()


def get_logits(model_out):
    if isinstance(model_out, dict):
        return model_out["logits"]
    if isinstance(model_out, (tuple, list)):
        return model_out[0]
    return model_out


def autocast_cuda(enabled: bool):
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type="cuda", enabled=True)
    except Exception:
        return torch.cuda.amp.autocast(enabled=True)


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
def sliding_window_prob(volume, model, patch_size, stride, num_classes, use_amp: bool):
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
                with autocast_cuda(use_amp):
                    out = model(patch)
                    logits = get_logits(out)
                    probs = torch.softmax(logits, dim=1)[0]
                prob[:, z0:z0+pz, y0:y0+py, x0:x0+px] += probs
                w[:, z0:z0+pz, y0:y0+py, x0:x0+px] += 1.0

    prob = prob / torch.clamp_min(w, 1.0)
    oZ, oY, oX = orig
    return prob[:, :oZ, :oY, :oX]


def load_case_b2nd(preproc_dir: Path, case_id: str) -> np.ndarray:
    data_b = blosc2.open(urlpath=str(preproc_dir / f"{case_id}.b2nd"), mode="r", dparams={"nthreads": 1})
    img = data_b[:].astype(np.float32)
    return img


def list_case_ids(preproc_dir: Path) -> List[str]:
    return [p.stem for p in sorted(preproc_dir.glob("*.pkl"))]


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

    # robust state_dict loading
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
    meta = dict(in_channels=in_channels, num_classes=num_classes, tumor_prior_type=str(ckpt.get("tumor_prior_type", "prob")))
    return model, meta


def main():
    args = parse_args()
    blosc2.set_nthreads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.use_amp) and (device.type == "cuda")
    print("Using device:", device, "use_amp=", use_amp)

    preproc_dir = Path(args.preproc_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    liver_dir = Path(args.liver_dir)

    model, meta = load_model(args.ckpt_tumor, device)
    tumor_in_ch = int(meta["in_channels"])
    print(f"=> Tumor ckpt={args.ckpt_tumor}")
    print(f"   tumor_in_ch={tumor_in_ch}")

    # postprocess cfg
    cfg = None
    if (not args.no_postprocess):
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

    case_ids = [args.case_id] if args.case_id else list_case_ids(preproc_dir)
    print(f"Found {len(case_ids)} case(s).")

    for case_id in tqdm(case_ids, desc="Infer-Tumor", unit="case"):
        img_np = load_case_b2nd(preproc_dir, case_id)  # (C,Z,Y,X)
        Z, Y, X = img_np.shape[1:]

        liver_pred, liver_prob = _load_liver_from_dir(liver_dir, case_id)
        if liver_pred is None:
            raise FileNotFoundError(f"Missing liver_pred for {case_id} in {liver_dir}")

        liver_pred = liver_pred[:Z, :Y, :X].astype(np.uint8)
        if liver_prob is not None:
            liver_prob = liver_prob[:Z, :Y, :X].astype(np.float32)

        # bbox source
        if args.liver_bbox_from == "mask" or liver_prob is None:
            liver_for_bbox = liver_pred
        elif args.liver_bbox_from == "prob":
            liver_for_bbox = (liver_prob >= float(args.liver_prob_thr)).astype(np.uint8)
        else:  # union
            liver_for_bbox = ((liver_pred > 0) | (liver_prob >= float(args.liver_prob_thr))).astype(np.uint8)

        b = bbox_from_mask(liver_for_bbox, margin=int(args.bbox_margin))
        if b is None:
            tumor_pred = np.zeros((Z, Y, X), dtype=np.uint8)
            tumor_prob = np.zeros((Z, Y, X), dtype=np.float32)
        else:
            z0, z1, y0, y1, x0, x1 = b
            img_roi = img_np[:, z0:z1+1, y0:y1+1, x0:x1+1]  # (C,z,y,x)

            # build tumor input
            if tumor_in_ch == 1:
                in_roi = img_roi
            else:
                if args.tumor_prior_type == "prob":
                    if liver_prob is None:
                        prior_full = liver_pred.astype(np.float32)
                    else:
                        prior_full = liver_prob.astype(np.float32)
                else:
                    prior_full = liver_pred.astype(np.float32)

                prior_roi = prior_full[z0:z1+1, y0:y1+1, x0:x1+1][None, ...]  # (1,z,y,x)
                in_roi = np.concatenate([img_roi, prior_roi], axis=0)  # (2,z,y,x)

            vol_roi = torch.from_numpy(in_roi[None, ...]).to(device)  # (1,C,z,y,x)
            prob_roi = sliding_window_prob(vol_roi, model, patch_size, stride, num_classes=2, use_amp=use_amp)
            prob_t = prob_roi[1].detach().cpu().numpy().astype(np.float32)  # (z,y,x)

            tumor_prob = np.zeros((Z, Y, X), dtype=np.float32)
            tumor_prob[z0:z1+1, y0:y1+1, x0:x1+1] = prob_t

            if args.no_postprocess:
                tumor_pred = (tumor_prob >= 0.5).astype(np.uint8)
            else:
                tumor_pred = postprocess_tumor_prob(tumor_prob, liver_pred.astype(np.uint8), cfg).astype(np.uint8)

        np.save(out_dir / f"{case_id}_tumor_pred.npy", tumor_pred.astype(np.uint8))
        if args.save_prob:
            np.save(out_dir / f"{case_id}_tumor_prob.npy", tumor_prob.astype(np.float32))

        if args.save_seg:
            seg012 = liver_pred.astype(np.uint8)
            seg012[tumor_pred > 0] = 2
            np.save(out_dir / f"{case_id}_pred_seg.npy", seg012.astype(np.uint8))

    print(f"[DONE] saved to: {out_dir}")


if __name__ == "__main__":
    main()