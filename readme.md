# liver相关
这部分医学分割任务的相关命令

使用nnUNet需要设置环境变量，暂时未写进source，每次开终端手动设置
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

对MSD数据进行预处理，直接调用nnUNet标准库
```bash
nnUNetv2_convert_MSD_dataset \
    -i /home/my/data/liver_data/MSD/Task03_Liver

# fingerprint
nnUNetv2_extract_fingerprint -d 3

# plan
nnUNetv2_plan_experiment -d 3 -c 3d_fullres

#prepocess
nnUNetv2_preprocess -d 3 -c 3d_fullres --verify_dataset_integrity

```

写入预处理后数据路径
```bash
PREPROC_DIR=//home/my/data/liver_data/nnUNet_data/preprocessed/Dataset003_Liver/nnUNetPlans_3d_fullres
```

换卡了这里不用管了，但第二张比较空
由于cuda0正在WM，故需要将训练放在另一张显卡上：
```bash
export CUDA_VISIBLE_DEVICES=1
```

训练脚本为src下的train.py
可以终止，从last/best继续训练
分为两阶段进行，先是liver，然后tumor
新加bbox采样以及更改坐标输入方式（归一化后输入网络）

改成三阶段，定位-精分-肿瘤
```bash
# liver 最后一项是中断后可以重新加载权重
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


# 第二阶段准备
python infer.py \
  --preproc_dir $PREPROC_DIR \
  --out_dir train_logs/liver_coarse/pred_liver \
  --ckpt_coarse train_logs/liver_coarse/liver_best.pth \
  --bbox_margin 24 \
  --save_prob

# 常规训练 GT
python train.py \
  --preproc_dir $PREPROC_DIR \
  --stage liver \
  --save_dir train_logs/liver_refine \
  --epochs 500 \
  --batch_size 2 \
  --lr 2e-4 \
  --num_workers 4 \
  --patch_size 128 128 128 \
  --train_ratio 0.8 \
  --seed 0 \
  --liver_use_bbox 1 \
  --liver_bbox_margin 16 \
  --resume train_logs/liver_refine/liver_last.pth


# 一阶段结果加入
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

# tumor之前使用自训网络进行liver裁剪
python infer.py \
  --preproc_dir $PREPROC_DIR \
  --out_dir train_logs/pred_liver_for_tumor \
  --ckpt_coarse train_logs/liver_coarse/liver_best.pth \
  --ckpt_refine train_logs/liver_refine/liver_best.pth \
  --bbox_margin 24 \
  --save_prob

# tumor 
python train.py \
  --preproc_dir $PREPROC_DIR \
  --stage tumor \
  --save_dir train_logs/lits_tumor_attn \ 
  --epochs 1000 \
  --batch_size 2 \
  --lr 1e-3 \
  --num_workers 4 \
  --patch_size 96 160 160 \
  --train_ratio 0.8 \
  --seed 0 \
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
  --resume train_logs/lits_tumor_attn/tumor_last.pth



```

训练时的eval是随机patch计算的，最后对模型进行完整的eval：
```bash
# 仅评估liver_coarse
# python eval_liver_full.py \
#   --preproc_dir $PREPROC_DIR \
#   --ckpt train_logs/liver_coarse/liver_best.pth \
#   --out_dir /home/my/data/liver_data/eval_outputs/liver_coarse_val \
#   --split val --train_ratio 0.8 --seed 0 \
#   --patch_size 128 128 128 --stride 64 64 64 \
#   --thr 0.5

# # 评估liver-cascade
# python eval_liver_full.py \
#   --preproc_dir $PREPROC_DIR \
#   --ckpt_coarse train_logs/liver_coarse/liver_best.pth \
#   --ckpt_refine train_logs/liver_refine/liver_best.pth \
#   --out_dir /home/my/data/liver_data/eval_outputs/liver_cascade_val \
#   --split val --train_ratio 0.8 --seed 0 \
#   --patch_size 128 128 128 --stride 64 64 64 \
#   --bbox_margin 24 \
#   --thr 0.5

# # 评估liver-refine上限
# python eval_liver_full.py \
#   --preproc_dir $PREPROC_DIR \
#   --ckpt_coarse train_logs/liver_coarse/liver_best.pth \
#   --ckpt_refine train_logs/liver_refine/liver_best.pth \
#   --out_dir /home/my/data/liver_data/eval_outputs/liver_refine_gtbbox_val \
#   --split val --train_ratio 0.8 --seed 0 \
#   --patch_size 128 128 128 --stride 64 64 64 \
#   --bbox_margin 24 \
#   --use_gt_bbox \
#   --thr 0.5

```

得到完整模型参数后，会进行两段式infer，输入为处理后的数据，输出为liver_mask, tumor_mask, 3class_mask
```bash
# 有标注时，先进行裁剪，在进行tumor分割
export OUT_EVAL=train_logs/eval_v2
# 1) liver 推理（保存 pred+prob）
python infer.py \
  --preproc_dir $PREPROC_DIR \
  --out_dir $OUT_EVAL/pred_liver \
  --ckpt_coarse train_logs/liver_coarse_v2/liver_best.pth \
  --ckpt_refine train_logs/liver_refine_v2/liver_best.pth \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --thr 0.5 \
  --save_prob

python eval_liver_from_pred.py \
  --preproc_dir $PREPROC_DIR \
  --pred_liver_dir $OUT_EVAL/pred_liver \
  --out_csv $OUT_EVAL/liver_val_metrics.csv

# 在 val 上自动搜索后处理参数
python tune_tumor_postprocess.py \
  --preproc_dir $PREPROC_DIR \
  --prob_dir train_logs/tumor_val_prob \
  --liver_dir train_logs/pred_liver_for_tumor \
  --split val --train_ratio 0.8 --seed 0 \
  --metric weighted --alpha 0.7 \
  --out_json best_tumor_postprocess.json

# 用该 json 在 LiTS val 上评估
# 3) tumor Dice（val split）
python eval_tumor_full.py \
  --preproc_dir $PREPROC_DIR \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir $OUT_EVAL/pred_liver \
  --out_dir $OUT_EVAL/eval_tumor \
  --split val --train_ratio 0.8 --seed 0 \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --postprocess_json train_logs/tumor_val_prob/best_tumor_postprocess.json \
  --save_npy

# GT数据测上限
python eval_tumor_full.py \
  --preproc_dir $PREPROC_DIR \
  --liver_dir /home/my/data/liver_data/eval_outputs/pred_liver_for_tumor_val \
  --ckpt_tumor train_logs/lits_tumor_bbox/tumor_best.pth \
  --out_dir /home/my/data/liver_data/eval_outputs/tumor_val_gtbbox \
  --split val --train_ratio 0.8 --seed 0 \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --use_gt_liver_bbox \
  --thr 0.5 \
  --min_cc 20

# 无标注时过程类似

export MY_PREPROC_DIR=/home/my/data/liver_data/self_data/prepocessed_data
export OUT_ROOT=/home/my/data/liver_data/my_eval_outs
export LIVER_OUT=$OUT_ROOT/pred_liver
export TUMOR_OUT=$OUT_ROOT/pred_tumor

# liver（coarse->refine）
export MY_PREPROC_DIR=/home/my/data/liver_data/self_data/prepocessed_data
export OUT_SELF=/home/my/data/liver_data/my_eval_outs/v2

# 1) liver
python infer.py \
  --preproc_dir $MY_PREPROC_DIR \
  --out_dir $OUT_SELF/pred_liver \
  --ckpt_coarse train_logs/liver_coarse_v2/liver_best.pth \
  --ckpt_refine train_logs/liver_refine_v2/liver_best.pth \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --thr 0.5 \
  --save_prob

# 2) tumor（输出 tumor_pred + pred_seg 给 Slicer）
python infer_tumor_full.py \
  --preproc_dir $MY_PREPROC_DIR \
  --out_dir $OUT_SELF/pred_tumor \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir $OUT_SELF/pred_liver \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --liver_bbox_from union --liver_prob_thr 0.10 \
  --tumor_prior_type prob \
  --postprocess_json train_logs/tumor_val_prob/best_tumor_postprocess_stage2.json \
  --save_prob \
  --save_seg

# 无label的分割体素统计
python eval_unlabeled_qc.py \
  --pred_liver_dir /home/my/data/liver_data/my_eval_outs/pred_liver \
  --pred_tumor_dir /home/my/data/liver_data/my_eval_outs/pred_tumor \
  --out_csv /home/my/data/liver_data/my_eval_outs/qc_summary.csv

# liver dice（例如 liver_label=2, tumor_label=1）
python eval_liver_from_pred.py \
  --preproc_dir $MY_PREPROC_DIR/seg_data \
  --pred_liver_dir $OUT_SELF/pred_liver \
  --liver_label 2 \
  --tumor_label 1 \
  --liver_include_tumor 1 \
  --out_csv $OUT_SELF/self_liver_metrics.csv

# tumor dice（同样 label 映射）
python eval_tumor_full.py \
  --preproc_dir $MY_PREPROC_DIR/seg_data \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir $OUT_SELF/pred_liver \
  --split all \
  --liver_label 2 --tumor_label 1 --liver_include_tumor 1
```

查看训练曲线：
```bash
tensorboard --logdir train_logs --port 6006
```

后续想在模型基础上对自己的数据（CT .nrrd）进行一些测试，此处记录数据预处理及输入方式
预处理代码保存在dataload下，使用方法：
发现存在不同医学图像方向不同的情况，比如现在使用的LiTS数据集是RAS，对预处理部分增加方向选项
```bash
# 无标注数据
python dataload/preprocess_ct_data.py \
  --input_nrrd /home/my/data/liver_data/self_data/RAS_CT/1_RAS.nrrd \
  --plans_json /home/my/data/liver_data/nnUNet_data/preprocessed/Dataset003_Liver/nnUNetPlans.json \
  --case_id my_case001 \
  --out_dir /home/my/data/liver_data/self_data/prepocessed_data \

# 标注数据
python dataload/preprocess_ct_data.py \
  --input_nrrd /home/my/data/liver_data/self_data/RAS_CT/7_RAS.nrrd \
  --seg_nrrd /home/my/data/liver_data/self_data/RAS_CT/7_seg_RAS.nrrd\
  --plans_json /home/my/data/liver_data/nnUNet_data/preprocessed/Dataset003_Liver/nnUNetPlans.json \
  --case_id my_case007 \
  --out_dir /home/my/data/liver_data/self_data/prepocessed_data/seg_data \
  --no_ras
```
同时增加新的脚本，对nrrd转换坐标
```bash
python dataload/reorient_to_RAS.py \
    --input /home/my/data/liver_data/self_data/origin_CT \
    --output /home/my/data/liver_data/self_data/RAS_CT
```

完成上述处理后，在推理前重新设置PREPROC_DIR
```bash
PREPROC_DIR=//home/my/data/liver_data/self_data/prepocessed_data
```

之后infer命令可使用

发现重采样处理后原CT和seg并不能对应，后续进行debug，现在直接在本地slicer查看验证，此外生成对应的gif，方便查看
```bash
  python make_seg_gif.py \
    --img_b2nd /home/my/data/liver_data/self_data/prepocessed_data/my_case001.b2nd \
    --seg_npy  /home/my/data/liver_data/eval_outputs/my_data/my_case001_pred_3class.npy \
    --out_gif  /home/my/data/liver_data/eval_outputs/gif/my_case_001_z.gif \
    --axis z --fps 8
```

为了3Dslicer可以查看，将数据和推理结果合成nrrd文件：
```bash
python export_nrrd.py \
    --orig_ct /home/my/data/liver_data/self_data/RAS_CT/1_RAS.nrrd \
    --seg_npy /home/my/data/liver_data/my_eval_outs/v2/pred_tumor/my_case001_pred_seg.npy \
    --spacing 1.0 0.767578125 0.767578125 \
    --out_seg /home/my/data/liver_data/my_eval_outs/slicer/my_case001_seg_on_orig.nrrd
```

记录新编号与原编号关系：
1-6 2-8 3-9 4-14

新加脚本用于对比liver分割效果
```bash

PREPROC_DIR=/home/my/data/liver_data/nnUNet_data/preprocessed/Dataset003_Liver/nnUNetPlans_3d_fullres
python compare.py \
  --preproc_dir $PREPROC_DIR \
  --ckpt train_logs/lits_3dfullres_like/liver_best.pth \
  --out_dir /home/my/data/liver_data/eval_outputs/compare \
  --split val \
  --patch_size 128 128 128 \
  --stride 64 64 64 \
    --seed 0 \
  --max_cases 10 \
  --run_totalseg 
```

---

## Tumor 后处理升级（可运行版）

当前 `src/tumor_postprocess.py` 已扩展为两层后处理：

1. **基础后处理**
   - 固定阈值或 hysteresis
   - `min_cc`
   - `tubular_aspect / tubular_thickness`

2. **囊肿样假阳性过滤（single-phase）**
   - 直接从预处理后的 `.b2nd` 和对应 `.pkl` 里恢复**近似 HU**
   - 对每个 tumor 连通域联合判断：
     - `median HU`
     - `p95 HU`
     - `std HU`
     - `bbox axis ratio`
     - `peak / mean tumor prob` 保护高置信真实肿瘤

### 新增后处理参数

```bash
--use_cyst_filter 1 \
--cyst_hu_median_max 20 \
--cyst_hu_p95_max 35 \
--cyst_hu_std_max 12 \
--cyst_axis_ratio_max 2.5 \
--cyst_score_min 3 \
--cyst_min_voxels 50 \
--cyst_peak_prob_protect 0.90 \
--cyst_mean_prob_protect 0.75
```

说明：
- 这里的 HU 不是原始 NIfTI 直接读出的 HU，而是根据 `preprocess_ct_data.py` 保存到 `.pkl` 里的 `nnunet_stats`，从归一化后的 `.b2nd` **近似反推**得到的 clipped-HU。
- 对 simple cyst 这种“近水密度、均匀、规则”的假阳性抑制通常有效。
- 默认仍可不启用；开启后建议先在 val 上调参。

### 推荐的 val 调参流程

先保存 liver 结果与 tumor prob：

```bash
python infer.py \
  --preproc_dir $PREPROC_DIR \
  --out_dir train_logs/eval_post_v3/pred_liver \
  --ckpt_coarse train_logs/liver_coarse_v2/liver_best.pth \
  --ckpt_refine train_logs/liver_refine_v2/liver_best.pth \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --thr 0.5 \
  --save_prob

python infer_tumor_full.py \
  --preproc_dir $PREPROC_DIR \
  --out_dir train_logs/eval_post_v3/tumor_prob \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir train_logs/eval_post_v3/pred_liver \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --no_postprocess \
  --save_prob
```

然后自动搜索后处理参数（`fast` 预设已经会比较“无囊肿过滤”和“有囊肿过滤”）：

```bash
python tune_tumor_postprocess.py \
  --preproc_dir $PREPROC_DIR \
  --prob_dir train_logs/eval_post_v3/tumor_prob \
  --liver_dir train_logs/eval_post_v3/pred_liver \
  --split val --train_ratio 0.8 --seed 0 \
  --metric weighted --alpha 0.7 \
  --preset fast \
  --out_json best_tumor_postprocess_v3.json
```

如果想细调囊肿过滤参数，改为 `custom`，例如：

```bash
python tune_tumor_postprocess.py \
  --preproc_dir $PREPROC_DIR \
  --prob_dir train_logs/eval_post_v3/tumor_prob \
  --liver_dir train_logs/eval_post_v3/pred_liver \
  --split val --train_ratio 0.8 --seed 0 \
  --metric weighted --alpha 0.7 \
  --preset custom \
  --disable_hysteresis \
  --disable_tubular \
  --thr_list 0.35,0.4,0.425,0.45 \
  --min_cc_list 20,50,100 \
  --use_cyst_filter_list 0,1 \
  --cyst_hu_median_max_list 18,20,25 \
  --cyst_hu_p95_max_list 30,35,40 \
  --cyst_hu_std_max_list 10,12,15 \
  --cyst_axis_ratio_max_list 2.2,2.5,3.0 \
  --cyst_score_min_list 3,4 \
  --out_json best_tumor_postprocess_custom.json
```

### 使用最佳后处理在 val 上完整评估

```bash
python eval_tumor_full.py \
  --preproc_dir $PREPROC_DIR \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir train_logs/eval_post_v3/pred_liver \
  --out_dir train_logs/eval_post_v3/eval_tumor \
  --split val --train_ratio 0.8 --seed 0 \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --postprocess_json train_logs/eval_post_v3/tumor_prob/best_tumor_postprocess_v3.json \
  --save_npy
```

### 没有 JSON 时也可以直接手动启用囊肿过滤

```bash
python infer_tumor_full.py \
  --preproc_dir $PREPROC_DIR \
  --out_dir $OUT_SELF/pred_tumor \
  --ckpt_tumor train_logs/tumor_mednext_v2/tumor_best.pth \
  --liver_dir $OUT_SELF/pred_liver \
  --patch_size 96 160 160 --stride 48 80 80 \
  --bbox_margin 24 \
  --thr 0.425 \
  --min_cc 50 \
  --use_cyst_filter 1 \
  --cyst_hu_median_max 20 \
  --cyst_hu_p95_max 35 \
  --cyst_hu_std_max 12 \
  --cyst_axis_ratio_max 2.5 \
  --cyst_score_min 3 \
  --cyst_min_voxels 50 \
  --cyst_peak_prob_protect 0.90 \
  --cyst_mean_prob_protect 0.75 \
  --save_prob \
  --save_seg
```

### 当前推荐默认值

对于 LiTS / 单期增强 CT，建议先从下面这组起步：

```json
{
  "thr": 0.425,
  "use_hysteresis": false,
  "min_cc": 50,
  "tubular_aspect": 0.0,
  "tubular_thickness": 0,
  "use_cyst_filter": true,
  "cyst_hu_median_max": 20.0,
  "cyst_hu_p95_max": 35.0,
  "cyst_hu_std_max": 12.0,
  "cyst_axis_ratio_max": 2.5,
  "cyst_score_min": 3,
  "cyst_min_voxels": 50,
  "cyst_peak_prob_protect": 0.90,
  "cyst_mean_prob_protect": 0.75
}
```

如果发现误删真实肿瘤：
- 先提高 `cyst_score_min`
- 或降低过滤强度（例如放宽 `cyst_hu_p95_max` / `cyst_hu_std_max`）
- 或提高 `cyst_peak_prob_protect`

# 新增脚本自动推理调参后处理：
```bash
# 在lits数据集上进行infer，tune以及使用最好的params进行eval
bash run_tumor_pipeline_lits.sh infer
bash run_tumor_pipeline_lits.sh tune
bash run_tumor_pipeline_lits.sh eval
# 在自建数据集上进行infer
# 注意存在 unlabeled 和 labeled 两种
bash run_selfdata_pipeline.sh all
# 或者
bash run_selfdata_pipeline.sh infer_liver
bash run_selfdata_pipeline.sh infer_tumor
bash run_selfdata_pipeline.sh export

```