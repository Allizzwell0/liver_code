#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract PyRadiomics features from CT and predicted segmentation.

Input case_map CSV columns:
    case_id,ct_path,seg_path

The segmentation label map must use:
    0 background
    1 liver/background liver
    2 tumor

Output columns:
    case_id
    img_liver_volume_ml, img_tumor_volume_ml, img_background_liver_volume_ml, img_tumor_liver_ratio
    rad_liver_*, rad_tumor_*, rad_background_liver_*
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--case_map", required=True, help="CSV with columns: case_id,ct_path,seg_path")
    p.add_argument("--out_csv", required=True)
    p.add_argument("--liver_label", type=int, default=1)
    p.add_argument("--tumor_label", type=int, default=2)
    p.add_argument("--bin_width", type=float, default=25.0)
    p.add_argument("--resampled_spacing", type=float, nargs=3, default=None,
                   help="Optional SimpleITK x y z spacing, e.g. 0.8 0.8 1.5. Omit if images are already resampled.")
    p.add_argument("--enable_wavelet", type=int, default=1, choices=[0, 1])
    p.add_argument("--force2d", type=int, default=0, choices=[0, 1])
    p.add_argument("--minimum_roi_voxels", type=int, default=16)
    return p.parse_args()


def make_extractor(args):
    try:
        from radiomics import featureextractor
    except Exception as e:
        raise RuntimeError("PyRadiomics is not installed. Install with: pip install pyradiomics SimpleITK") from e

    settings = {
        "binWidth": float(args.bin_width),
        "normalize": False,
        "interpolator": "sitkBSpline",
        "label": 1,
        "force2D": bool(args.force2d),
    }
    if args.resampled_spacing is not None:
        settings["resampledPixelSpacing"] = [float(x) for x in args.resampled_spacing]

    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()
    for cls in ["firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]:
        extractor.enableFeatureClassByName(cls)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    if int(args.enable_wavelet) == 1:
        extractor.enableImageTypeByName("Wavelet")
    return extractor


def binary_mask_image(seg_img, mask_np: np.ndarray):
    import SimpleITK as sitk
    mask_img = sitk.GetImageFromArray(mask_np.astype(np.uint8))
    mask_img.CopyInformation(seg_img)
    return mask_img


def extract_one_region(extractor, ct_img, seg_img, mask_np: np.ndarray, prefix: str, min_voxels: int) -> Dict[str, float]:
    features: Dict[str, float] = {}
    voxel_count = int(mask_np.sum())
    features[f"img_{prefix}_voxel_count"] = voxel_count
    spacing = np.array(ct_img.GetSpacing(), dtype=float)  # x,y,z mm
    features[f"img_{prefix}_volume_ml"] = float(voxel_count * np.prod(spacing) / 1000.0)
    if voxel_count < int(min_voxels):
        return features

    mask_img = binary_mask_image(seg_img, mask_np)
    try:
        result = extractor.execute(ct_img, mask_img, label=1)
    except Exception as e:
        logging.warning("Radiomics extraction failed for %s: %s", prefix, e)
        return features

    for key, val in result.items():
        if key.startswith("diagnostics_"):
            continue
        try:
            if isinstance(val, np.ndarray):
                if val.size != 1:
                    continue
                val = val.item()
            features[f"rad_{prefix}_{key}"] = float(val)
        except Exception:
            continue
    return features


def read_images(ct_path: str, seg_path: str):
    import SimpleITK as sitk
    ct_img = sitk.ReadImage(str(ct_path))
    seg_img = sitk.ReadImage(str(seg_path))
    if ct_img.GetSize() != seg_img.GetSize():
        raise ValueError(f"CT/seg size mismatch: CT={ct_img.GetSize()} SEG={seg_img.GetSize()}")
    seg_np = sitk.GetArrayFromImage(seg_img).astype(np.int16)  # z,y,x
    return ct_img, seg_img, seg_np


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    case_map = pd.read_csv(args.case_map, dtype={"case_id": str})
    required = {"case_id", "ct_path", "seg_path"}
    missing = required - set(case_map.columns)
    if missing:
        raise ValueError(f"case_map missing columns: {sorted(missing)}")

    extractor = make_extractor(args)
    rows = []
    for _, row in case_map.iterrows():
        case_id = str(row["case_id"]).strip()
        ct_path = Path(str(row["ct_path"]))
        seg_path = Path(str(row["seg_path"]))
        logging.info("Extracting %s", case_id)
        if not ct_path.is_file():
            raise FileNotFoundError(f"CT not found for {case_id}: {ct_path}")
        if not seg_path.is_file():
            raise FileNotFoundError(f"Seg not found for {case_id}: {seg_path}")

        ct_img, seg_img, seg_np = read_images(ct_path, seg_path)
        tumor = seg_np == int(args.tumor_label)
        liver_all = (seg_np == int(args.liver_label)) | tumor
        background_liver = seg_np == int(args.liver_label)

        out: Dict[str, float | str] = {"case_id": case_id}
        out.update(extract_one_region(extractor, ct_img, seg_img, liver_all, "liver", args.minimum_roi_voxels))
        out.update(extract_one_region(extractor, ct_img, seg_img, background_liver, "background_liver", args.minimum_roi_voxels))
        out.update(extract_one_region(extractor, ct_img, seg_img, tumor, "tumor", args.minimum_roi_voxels))
        liver_vol = float(out.get("img_liver_volume_ml", np.nan))
        tumor_vol = float(out.get("img_tumor_volume_ml", np.nan))
        out["img_tumor_liver_ratio"] = tumor_vol / liver_vol if np.isfinite(liver_vol) and liver_vol > 0 else np.nan
        rows.append(out)

    out_df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    logging.info("Saved: %s", args.out_csv)


if __name__ == "__main__":
    main()
