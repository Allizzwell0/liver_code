#!/usr/bin/env bash
set -euo pipefail

EXCEL=${EXCEL:-/path/to/副本ICC患者列表.xlsx}
OUT=${OUT:-outputs/omics_demo}
mkdir -p "$OUT"

python src/omics/02_clean_clinical.py \
  --excel "$EXCEL" \
  --config src/omics/config/clinical_columns.json \
  --out_csv "$OUT/clinical_clean.csv" \
  --os_source primary

python src/omics/00_make_demo_radiomics_from_clinical.py \
  --clinical_csv "$OUT/clinical_clean.csv" \
  --out_csv "$OUT/demo_radiomics_features.csv"

python src/omics/03_merge_master_table.py \
  --clinical_csv "$OUT/clinical_clean.csv" \
  --radiomics_csv "$OUT/demo_radiomics_features.csv" \
  --out_csv "$OUT/master_table_demo.csv"

python src/omics/04_train_response_models.py \
  --master "$OUT/master_table_demo.csv" \
  --out_dir "$OUT/response_orr" \
  --label orr_label \
  --cv 5

printf '\nDemo finished. Outputs: %s\n' "$OUT"
