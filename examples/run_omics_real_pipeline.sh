#!/usr/bin/env bash
set -euo pipefail

EXCEL=${EXCEL:-/path/to/副本ICC患者列表.xlsx}
CASE_MAP=${CASE_MAP:-data/case_map.csv}
OUT=${OUT:-outputs/omics_real}
mkdir -p "$OUT"

python src/omics/01_extract_radiomics.py \
  --case_map "$CASE_MAP" \
  --out_csv "$OUT/radiomics_features.csv" \
  --liver_label 1 \
  --tumor_label 2 \
  --bin_width 25 \
  --resampled_spacing 0.8 0.8 1.5 \
  --enable_wavelet 1

python src/omics/02_clean_clinical.py \
  --excel "$EXCEL" \
  --config src/omics/config/clinical_columns.json \
  --out_csv "$OUT/clinical_clean.csv" \
  --os_source primary

python src/omics/03_merge_master_table.py \
  --clinical_csv "$OUT/clinical_clean.csv" \
  --radiomics_csv "$OUT/radiomics_features.csv" \
  --out_csv "$OUT/master_table.csv"

python src/omics/04_train_response_models.py \
  --master "$OUT/master_table.csv" \
  --out_dir "$OUT/response_orr" \
  --label orr_label \
  --cv 5

python src/omics/05_train_survival_models.py \
  --master "$OUT/master_table.csv" \
  --out_dir "$OUT/survival_pfs" \
  --time_col pfs_months \
  --event_col pfs_event \
  --cv 5

python src/omics/05_train_survival_models.py \
  --master "$OUT/master_table.csv" \
  --out_dir "$OUT/survival_os" \
  --time_col os_months \
  --event_col os_event \
  --cv 5

printf '\nReal pipeline finished. Outputs: %s\n' "$OUT"
