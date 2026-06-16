# Liver / Tumor 3D Segmentation Pipeline

本仓库用于肝脏与肿瘤三维分割，当前代码围绕 **nnUNetv2 预处理后的 `.b2nd` 数据** 组织，支持：

- liver coarse：全体积肝脏粗分割；
- liver refine：基于肝脏 bbox 的二阶段精分；
- tumor：基于肝脏 ROI 的肿瘤分割，可追加 liver prior 通道；
- full-volume inference / evaluation；
- `.npy` 分割结果导出为 3D Slicer 可读的 `.nrrd`；
- 未标注数据体素级 QC；
- 基于分割结果的 PyRadiomics 特征提取扩展。

---

## 1. 目录结构

```text
.
├── readme.md
├── requirements.txt
└── src
    ├── train.py
    ├── infer.py
    ├── infer_tumor_full.py
    ├── eval_liver_full.py
    ├── eval_liver_from_pred.py
    ├── eval_tumor_full.py
    ├── tune_tumor_postprocess.py
    ├── tumor_postprocess.py
    ├── eval_unlabeled_qc.py
    ├── export_nrrd.py
    ├── export_nrrd_from_pkl.py
    ├── make_seg_gif.py
    ├── compare.py
    ├── visualize_b2nd_compare.py
    ├── dataload
    │   ├── lits_datasets.py
    │   ├── preprocess_ct_data.py
    │   └── reorient_to_RAS.py
    ├── debug_scripts
    │   ├── debug_liver_postprocess.py
    │   └── sweep_liver_bbox.py
    ├── models
    │   └── unet3D.py
    └── radiomics
        └── extract_pyradiomics.py
```

---

## 2. 环境准备

建议在独立 conda 环境中安装。仓库给出的是最小依赖，CUDA 版 PyTorch 请按本机 CUDA 版本安装。

```bash
pip install -r requirements.txt
```

如果需要使用 nnUNetv2 的数据预处理流程，设置环境变量：

```bash
export nnUNet_raw="/home/my/data/liver_data/nnUNet_data/raw"
export nnUNet_preprocessed="/home/my/data/liver_data/nnUNet_data/preprocessed"
export nnUNet_results="/home/my/data/liver_data/nnUNet_data/results"
```

检查：

```bash
echo $nnUNet_raw
echo $nnUNet_preprocessed
echo $nnUNet_results
```

可选：指定显卡。

```bash
export CUDA_VISIBLE_DEVICES=0
```

---

## 3. 数据约定

### 3.1 nnUNetv2 预处理数据

训练、评估和推理脚本默认读取 nnUNetv2 预处理目录：

```bash
export PREPROC_DIR="/home/my/data/liver_data/nnUNet_data/preprocessed/Dataset003_Liver/nnUNetPlans_3d_fullres"
```

目录内每个病例需要满足：

```text
<case_id>.b2nd
<case_id>.pkl
<case_id>_seg.b2nd       # 训练/评估需要；无标注推理可以没有
```

`.b2nd` 图像数组形状：

```text
(C, Z, Y, X)
```

LiTS 风格标签约定：

```text
0 = background
1 = liver
2 = tumor
```

肝脏二分类训练时，代码使用 `seg > 0` 作为 liver；肿瘤二分类训练时，代码使用 `seg == 2` 作为 tumor。

### 3.2 自己的 NRRD 数据

如果已有 `.nrrd` CT，可用 `src/dataload/preprocess_ct_data.py` 转换成当前训练/推理脚本可读的 `.b2nd`。

无标注数据：

```bash
cd src
python dataload/preprocess_ct_data.py \
  --input_nrrd /home/my/data/liver_data/self_data/RAS_CT/1_RAS.nrrd \
  --plans_json /home/my/data/liver_data/nnUNet_data/preprocessed/Dataset003_Liver/nnUNetPlans.json \
  --case_id my_case001 \
  --out_dir /home/my/data/liver_data/self_data/prepocessed_data
```

有标注数据：

```bash
cd src
python dataload/preprocess_ct_data.py \
  --input_nrrd /home/my/data/liver_data/self_data/RAS_CT/7_RAS.nrrd \
  --seg_nrrd /home/my/data/liver_data/self_data/RAS_CT/7_seg_RAS.nrrd \
  --plans_json /home/my/data/liver_data/nnUNet_data/preprocessed/Dataset003_Liver/nnUNetPlans.json \
  --case_id my_case007 \
  --out_dir /home/my/data/liver_data/self_data/prepocessed_data/seg_data
```

如果需要先统一方向到 RAS：

```bash
cd src
python dataload/reorient_to_RAS.py \
  --input /home/my/data/liver_data/self_data/origin_CT \
  --output /home/my/data/liver_data/self_data/RAS_CT
```

---

## 4. 模型结构

入口模型为：

```text
src/models/unet3D.py::UNet3D
```

`--backbone` 支持：

```text
unet
mednext
```

训练 checkpoint 会保存以下模型重建所需信息：

```text
in_channels
num_classes
backbone
mednext_k
mednext_expansion
mednext_blocks
use_coords
use_sdf_head
```

因此推理脚本会直接从 checkpoint 读取这些字段并重建网络。

---

## 5. 三阶段训练流程

下面命令均在 `src` 目录执行。

```bash
cd src
export PREPROC_DIR="/home/my/data/liver_data/nnUNet_data/preprocessed/Dataset003_Liver/nnUNetPlans_3d_fullres"
```

### 5.1 liver coarse

目标：全体积粗定位肝脏，使用正样本/困难负样本采样抑制把全身组织分成肝脏的问题。

```bash
python train.py \
  --preproc_dir $PREPROC_DIR \
  --stage liver \
  --save_dir train_logs/liver_coarse_v2 \
  --epochs 400 \
  --batch_size 2 \
  --lr 3e-4 \
  --num_workers 4 \
  --patch_size 96 160 160 \
  --train_ratio 0.8 \
  --seed 0 \
  --use_priors 0 \
  --liver_use_bbox 0 \
  --liver_loss focal_tversky \
  --liver_alpha_fp 0.75 \
  --liver_gamma 1.33 \
  --liver_pos_ratio 0.5 \
  --liver_hardneg_ratio 0.4 \
  --liver_body_minfrac 0.15 \
  --dropout_p 0.1 \
  --use_amp 1
```

断点继续：

```bash
python train.py \
  --preproc_dir $PREPROC_DIR \
  --stage liver \
  --save_dir train_logs/liver_coarse_v2 \
  --epochs 400 \
  --batch_size 2 \
  --lr 3e-4 \
  --num_workers 4 \
  --patch_size 96 160 160 \
  --train_ratio 0.8 \
  --seed 0 \
  --use_priors 0 \
  --liver_use_bbox 0 \
  --liver_loss focal_tversky \
  --liver_alpha_fp 0.75 \
  --liver_gamma 1.33 \
  --liver_pos_ratio 0.5 \
  --liver_hardneg_ratio 0.4 \
  --liver_body_minfrac 0.15 \
  --dropout_p 0.1 \
  --use_amp 1 \
  --resume train_logs/liver_coarse_v2/liver_last.pth
```

### 5.2 生成 liver coarse 预测

用于 liver refine 和 tumor 训练的 bbox / prior。

```bash
python infer.py \
  --preproc_dir $PREPROC_DIR \
  --out_dir train_logs/liver_coarse_v2/pred_liver \
  --ckpt_coarse train_logs/liver_coarse_v2/liver_best.pth \
  --patch_size 96 160 160 \
  --stride 48 80 80 \
  --bbox_margin 24 \
  --thr 0.5 \
  --save_prob
```

输出：

```text
train_logs/liver_coarse_v2/pred_liver/<case_id>_pred_liver.npy
train_logs/liver_coarse_v2/pred_liver/<case_id>_prob_liver.npy
```

### 5.3 liver refine

目标：在肝脏 ROI 内做精分。当前代码中的 refine 训练使用 `--liver_use_bbox 1`，bbox 来自 GT liver。

```bash
python train.py \
  --preproc_dir $PREPROC_DIR \
  --stage liver \
  --save_dir train_logs/liver_refine_v2 \
  --epochs 400 \
  --batch_size 2 \
  --lr 2e-4 \
  --num_workers 4 \
  --patch_size 96 160 160 \
  --train_ratio 0.8 \
  --seed 0 \
  --use_priors 1 \
  --liver_use_bbox 1 \
  --liver_bbox_margin 16 \
  --pretrained train_logs/liver_coarse_v2/liver_best.pth \
  --use_amp 1
```

### 5.4 生成给 tumor 使用的 liver 预测

```bash
python infer.py \
  --preproc_dir $PREPROC_DIR \
  --out_dir train_logs/pred_liver_for_tumor \
  --ckpt_coarse train_logs/liver_coarse_v2/liver_best.pth \
  --ckpt_refine train_logs/liver_refine_v2/liver_best.pth \
  --patch_size 96 160 160 \
  --stride 48 80 80 \
  --bbox_margin 24 \
  --thr 0.5 \
  --save_prob
```

### 5.5 tumor

目标：在肝脏 ROI 中分割肿瘤。`--tumor_add_liver_prior 1` 时输入通道变为 `CT + liver prior`。

```bash
python train.py \
  --preproc_dir $PREPROC_DIR \
  --stage tumor \
  --save_dir train_logs/tumor_mednext_v2 \
  --epochs 800 \
  --batch_size 1 \
  --lr 3e-4 \
  --num_workers 4 \
  --patch_size 96 160 160 \
  --train_ratio 0.8 \
  --seed 0 \
  --backbone mednext \
  --mednext_k 7 \
  --mednext_expansion 4 \
  --mednext_blocks 2 \
  --tumor_use_pred_liver 1 \
  --tumor_pred_liver_dir train_logs/pred_liver_for_tumor \
  --tumor_pred_bbox_ratio 0.7 \
  --tumor_pred_bbox_from union \
  --tumor_pred_prob_thr 0.10 \
  --tumor_add_liver_prior 1 \
  --tumor_prior_type prob \
  --tumor_bbox_margin 24 \
  --tumor_pos_ratio 0.6 \
  --tumor_hardneg_ratio 0.3 \
  --tumor_min_pos_vox 64 \
  --tumor_pos_retries 20 \
  --tumor_hardneg_lowfrac 0.6 \
  --tumor_hardneg_lowq 10 \
  --tumor_loss focal_tversky \
  --tumor_alpha 0.3 \
  --tumor_gamma 1.33 \
  --tumor_bce_w 0.5 \
  --tumor_tv_w 0.5 \
  --tumor_use_sdf 0 \
  --use_amp 1 \
  --grad_clip 12
```

---

## 6. 完整体积评估

### 6.1 liver full-volume Dice

单阶段评估：

```bash
python eval_liver_full.py \
  --preproc_dir $PREPROC_DIR \
  --ckpt train_logs/liver_coarse_v2/liver_best.pth \
  --out_dir train_logs/eval_v2/liver_coarse_val \
  --split val \
  --train_ratio 0.8 \
  --seed 0 \
  --patch_size 96 160 160 \
  --stride 48 80 80 \
  --thr 0.5 \
  --save_npy
```

coarse + refine 评估：

```bash
python eval_liver_full.py \
  --preproc_dir $PREPROC_DIR \
  --ckpt_coarse train_logs/liver_coarse_v2/liver_best.pth \
  --ckpt_refine train_logs/liver_refine_v2/liver_best.pth \
  --out_dir train_logs/eval_v2/liver_cascade_val \
  --split val \
  --train_ratio 0.8 \
  --seed 0 \
  --patch_size 96 160 160 \
  --stride 48 80 80 \
  --bbox_margin 24 \
  --thr 0.5 \
  --save_npy
```

若已经用 `infer.py` 保存了 liver 预测，也可以直接计算 Dice：

```bash
python eval_liver_from_pred.py \
  --preproc_dir $PREPROC_DIR \
  --pred_liver_dir train_logs/eval_v2/pred_liver \
  --out_csv train_logs/eval_v2/liver_val_metrics.csv \
  --liver_label 1 \
  --tumor_label 2 \
  --liver_include_tumor 1
```

### 6.2 搜索 tumor 后处理参数

`tune_tumor_postprocess.py` 需要已有 `<case_id>_tumor_prob.npy`。

```bash
python tune_tumor_postprocess.py \
  --preproc_dir $PREPROC_DIR \
  --prob_dir train_logs/tumor_val_prob \
  --liver_dir train_logs/pred_liver_for_tumor \
  --split val \
  --train_ratio 0.8 \
  --seed 0 \
  --metric weighted \
  --alpha 0.7 \
  --out_json train_logs/tumor_val_prob/best_tumor_postprocess.json
```

### 6.3 tumor full-volume Dice

```bash
python eval_tumor_full.py \
  --preproc_dir $PREPROC_DIR \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir train_logs/eval_v2/pred_liver \
  --out_dir train_logs/eval_v2/eval_tumor \
  --split val \
  --train_ratio 0.8 \
  --seed 0 \
  --patch_size 96 160 160 \
  --stride 48 80 80 \
  --bbox_margin 24 \
  --postprocess_json train_logs/tumor_val_prob/best_tumor_postprocess.json \
  --save_npy
```

如果自己的数据标签不是 LiTS 编码，可用精确标签映射。例如 `2=liver`、`1=tumor`：

```bash
python eval_liver_from_pred.py \
  --preproc_dir /home/my/data/liver_data/self_data/prepocessed_data/seg_data \
  --pred_liver_dir /home/my/data/liver_data/my_eval_outs/v2/pred_liver \
  --liver_label 2 \
  --tumor_label 1 \
  --liver_include_tumor 1 \
  --out_csv /home/my/data/liver_data/my_eval_outs/v2/self_liver_metrics.csv

python eval_tumor_full.py \
  --preproc_dir /home/my/data/liver_data/self_data/prepocessed_data/seg_data \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir /home/my/data/liver_data/my_eval_outs/v2/pred_liver \
  --out_dir /home/my/data/liver_data/my_eval_outs/v2/self_tumor_eval \
  --split all \
  --patch_size 96 160 160 \
  --stride 48 80 80 \
  --bbox_margin 24 \
  --postprocess_json train_logs/tumor_val_prob/best_tumor_postprocess.json \
  --liver_label 2 \
  --tumor_label 1 \
  --liver_include_tumor 1 \
  --save_npy
```

---

## 7. 对自己的无标注数据进行分割

```bash
cd src
export MY_PREPROC_DIR="/home/my/data/liver_data/self_data/prepocessed_data"
export OUT_SELF="/home/my/data/liver_data/my_eval_outs/v2"
```

### 7.1 liver 推理

```bash
python infer.py \
  --preproc_dir $MY_PREPROC_DIR \
  --out_dir $OUT_SELF/pred_liver \
  --ckpt_coarse train_logs/liver_coarse_v2/liver_best.pth \
  --ckpt_refine train_logs/liver_refine_v2/liver_best.pth \
  --patch_size 96 160 160 \
  --stride 48 80 80 \
  --bbox_margin 24 \
  --thr 0.5 \
  --save_prob
```

输出：

```text
$OUT_SELF/pred_liver/<case_id>_pred_liver.npy
$OUT_SELF/pred_liver/<case_id>_prob_liver.npy
```

### 7.2 tumor 推理

为了减少肿瘤在背景区域的误检，默认建议先使用 `--liver_bbox_from mask`。如果 liver probability 经过检查稳定，再尝试 `union`。

```bash
python infer_tumor_full.py \
  --preproc_dir $MY_PREPROC_DIR \
  --out_dir $OUT_SELF/pred_tumor \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir $OUT_SELF/pred_liver \
  --patch_size 96 160 160 \
  --stride 48 80 80 \
  --bbox_margin 24 \
  --liver_bbox_from mask \
  --tumor_prior_type prob \
  --postprocess_json train_logs/tumor_val_prob/best_tumor_postprocess.json \
  --save_prob \
  --save_seg
```

输出：

```text
$OUT_SELF/pred_tumor/<case_id>_tumor_pred.npy
$OUT_SELF/pred_tumor/<case_id>_tumor_prob.npy
$OUT_SELF/pred_tumor/<case_id>_pred_seg.npy     # 0 background / 1 liver / 2 tumor
```

### 7.3 无标注结果 QC

```bash
python eval_unlabeled_qc.py \
  --pred_liver_dir $OUT_SELF/pred_liver \
  --pred_tumor_dir $OUT_SELF/pred_tumor \
  --preproc_dir $MY_PREPROC_DIR \
  --out_csv $OUT_SELF/qc_summary.csv
```

如果没有 `preproc_dir`，也可以手动指定体素间距：

```bash
python eval_unlabeled_qc.py \
  --pred_liver_dir $OUT_SELF/pred_liver \
  --pred_tumor_dir $OUT_SELF/pred_tumor \
  --spacing_zyx 1.0 0.767578125 0.767578125 \
  --out_csv $OUT_SELF/qc_summary.csv
```

---

## 8. 可视化与导出

### 8.1 生成 GIF

```bash
python make_seg_gif.py \
  --img_b2nd $MY_PREPROC_DIR/my_case001.b2nd \
  --seg_npy $OUT_SELF/pred_tumor/my_case001_pred_seg.npy \
  --out_gif $OUT_SELF/gif/my_case001_z.gif \
  --axis z \
  --fps 8
```

### 8.2 导出到 Slicer：使用手动 spacing

`export_nrrd.py` 保留了原来的手动 spacing 方式。

```bash
python export_nrrd.py \
  --orig_ct /home/my/data/liver_data/self_data/RAS_CT/1_RAS.nrrd \
  --seg_npy $OUT_SELF/pred_tumor/my_case001_pred_seg.npy \
  --spacing 1.0 0.767578125 0.767578125 \
  --out_seg $OUT_SELF/slicer/my_case001_seg_on_orig.nrrd
```

### 8.3 导出到 Slicer：使用预处理 pkl 几何信息

推荐优先使用新增的 `export_nrrd_from_pkl.py`，它直接读取 `preprocess_ct_data.py` 生成的 `<case_id>.pkl` 中保存的预处理几何信息。

```bash
python export_nrrd_from_pkl.py \
  --case_pkl $MY_PREPROC_DIR/my_case001.pkl \
  --seg_npy $OUT_SELF/pred_tumor/my_case001_pred_seg.npy \
  --reference_ct /home/my/data/liver_data/self_data/RAS_CT/1_RAS.nrrd \
  --out_seg $OUT_SELF/slicer/my_case001_seg_on_orig.nrrd
```

---

## 9. 分割结果扩展到影像组学

`infer_tumor_full.py --save_seg` 生成的 `<case_id>_pred_seg.npy` 是预处理空间的标签图。要做影像组学，建议先导出到与 CT 对齐的 `.nrrd`，再提取特征。

准备一个 `case_map.csv`：

```csv
case_id,ct_path,seg_path
my_case001,/home/my/data/liver_data/self_data/RAS_CT/1_RAS.nrrd,/home/my/data/liver_data/my_eval_outs/v2/slicer/my_case001_seg_on_orig.nrrd
```

提取 PyRadiomics 特征：

```bash
python radiomics/extract_pyradiomics.py \
  --case_map /home/my/data/liver_data/my_eval_outs/v2/case_map.csv \
  --out_csv /home/my/data/liver_data/my_eval_outs/v2/radiomics_features.csv \
  --liver_label 1 \
  --tumor_label 2 \
  --liver_include_tumor 1 \
  --bin_width 25
```

输出字段包括：

```text
case_id
rad_tumor_*
rad_liver_*
rad_background_liver_*
tumor_volume_ml
liver_volume_ml
tumor_liver_ratio
```

该 CSV 可以继续与患者临床表合并，进入疗效 / PFS / OS 预测模型。

---

## 10. 训练曲线

```bash
tensorboard --logdir train_logs --port 6006
```

---

## 11. 当前代码的重点优化方向

1. **推理与评估的滑窗逻辑重复较多**：`infer.py`、`infer_tumor_full.py`、`eval_liver_full.py`、`eval_tumor_full.py` 都有类似实现，后续可抽到 `src/utils/infer_utils.py`。
2. **几何导出应优先依赖 pkl**：手动传 spacing 容易把方向、origin 或 spacing 对错；新增 `export_nrrd_from_pkl.py` 已经把这一块独立出来。
3. **肿瘤推理 ROI 默认建议保守**：外部数据上先使用 `--liver_bbox_from mask`，确认 liver probability 没有背景高值后再使用 `union`。
4. **无标注数据要做 QC**：新增 `eval_unlabeled_qc.py` 可以快速发现肝体积异常、肿瘤体积异常、tumor/liver 比例异常等问题。
5. **影像组学前必须人工抽检 mask**：尤其是肿瘤 mask，明显错误的分割不要进入 radiomics 建模。

## 影像组学 + 临床信息 + 疗效/生存建模扩展

分割流程完成后，可继续使用 `src/omics/` 下的脚本提取影像组学、合并临床 Excel，并训练 ORR/PFS/OS 模型。完整说明见：

```text
README_radiomics_clinical_modeling.md
```
