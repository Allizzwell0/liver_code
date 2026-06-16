#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract radiomics features from CT + segmentation files.

Input CSV must contain exact columns:
  case_id,ct_path,seg_path

Expected segmentation labels by default:
  0 = background
  1 = liver
  2 = tumor

Output can be merged with a clinical table for response / PFS / OS modeling.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--case_map", required=True, help="CSV with exact columns: case_id,ct_path,seg_path")
    p.add_argument("--out_csv", required=True)
    p.add_argument("--liver_label", type=int, default=1)
    p.add_argument("--tumor_label", type=int, default=2)
    p.add_argument("--liver_include_tumor", type=int, default=1, choices=[0, 1])
    p.add_argument("--bin_width", type=float, default=25.0)
    p.add_argument("--force2D", type=int, default=0, choices=[0, 1])
    p.add_argument("--enable_wavelet", type=int, default=1, choices=[0, 1])
    return p.parse_args()


def require_optional_packages():
    try:
        import SimpleITK as sitk
        from radiomics import featureextractor
    except Exception as e:
        raise RuntimeError(
            "This script requires SimpleITK and pyradiomics. Install them first: pip install SimpleITK pyradiomics"
        ) from e
    return sitk, featureextractor


def binary_mask_image(sitk, reference_img, mask: np.ndarray):
    out = sitk.GetImageFromArray(mask.astype(np.uint8))
    out.CopyInformation(reference_img)
    return out


def clean_feature_dict(features: Dict, prefix: str) -> Dict[str, float]:
    clean: Dict[str, float] = {}
    for k, v in features.items():
        if str(k).startswith("diagnostics_"):
            continue
        try:
            if hasattr(v, "item"):
                v = v.item()
        except Exception:
            pass
        if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
            clean[f"rad_{prefix}_{k}"] = float(v)
    return clean


def main() -> None:
    args = parse_args()
    sitk, featureextractor = require_optional_packages()

    case_map = pd.read_csv(args.case_map)
    required = ["case_id", "ct_path", "seg_path"]
    missing = [c for c in required if c not in case_map.columns]
    if missing:
        raise ValueError(f"case_map is missing exact columns: {missing}")

    settings = {
        "binWidth": float(args.bin_width),
        "resampledPixelSpacing": None,
        "interpolator": sitk.sitkBSpline,
        "force2D": bool(args.force2D),
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.enableAllFeatures()
    if bool(args.enable_wavelet):
        extractor.enableImageTypes(Original={}, Wavelet={})
    else:
        extractor.enableImageTypes(Original={})

    rows = []
    for _, row in case_map.iterrows():
        case_id = str(row["case_id"])
        ct_path = Path(str(row["ct_path"]))
        seg_path = Path(str(row["seg_path"]))
        if not ct_path.is_file():
            raise FileNotFoundError(f"CT not found for case_id={case_id}: {ct_path}")
        if not seg_path.is_file():
            raise FileNotFoundError(f"Segmentation not found for case_id={case_id}: {seg_path}")

        image = sitk.ReadImage(str(ct_path))
        seg_img = sitk.ReadImage(str(seg_path))
        seg_arr = sitk.GetArrayFromImage(seg_img)

        tumor_mask = seg_arr == int(args.tumor_label)
        if int(args.liver_include_tumor) == 1:
            liver_mask = (seg_arr == int(args.liver_label)) | (seg_arr == int(args.tumor_label))
            background_liver_mask = seg_arr == int(args.liver_label)
        else:
            liver_mask = seg_arr == int(args.liver_label)
            background_liver_mask = liver_mask & (~tumor_mask)

        rec: Dict[str, float | str] = {"case_id": case_id}
        spacing_xyz = np.array(seg_img.GetSpacing(), dtype=float)
        voxel_ml = float(np.prod(spacing_xyz) / 1000.0)
        tumor_vox = int(tumor_mask.sum())
        liver_vox = int(liver_mask.sum())
        rec["tumor_volume_ml"] = tumor_vox * voxel_ml
        rec["liver_volume_ml"] = liver_vox * voxel_ml
        rec["tumor_liver_ratio"] = rec["tumor_volume_ml"] / rec["liver_volume_ml"] if rec["liver_volume_ml"] > 0 else np.nan

        with tempfile.TemporaryDirectory() as tmp:
            for prefix, mask_arr in [
                ("tumor", tumor_mask),
                ("liver", liver_mask),
                ("background_liver", background_liver_mask),
            ]:
                if int(mask_arr.sum()) == 0:
                    continue
                mask_img = binary_mask_image(sitk, seg_img, mask_arr)
                mask_path = Path(tmp) / f"{case_id}_{prefix}.nii.gz"
                sitk.WriteImage(mask_img, str(mask_path), useCompression=True)
                feats = extractor.execute(str(ct_path), str(mask_path), label=1)
                rec.update(clean_feature_dict(feats, prefix))

        rows.append(rec)

    out = pd.DataFrame(rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(json.dumps({"n_cases": len(out), "n_features": int(out.shape[1] - 1), "out_csv": str(out_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
