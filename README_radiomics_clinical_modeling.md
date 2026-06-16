# CT 分割结果扩展到影像组学 + 临床信息 + 疗效/生存风险建模

本说明从零开始解释：已经有 CT 肝脏/肿瘤分割结果后，如何把分割结果变成可建模的表格数据，如何合并临床 Excel，最后训练疗效与生存风险模型。

## 1. 总体流程

```text
原始 CT
  ↓ RAS 对齐 + 预处理
肝脏/肿瘤自动分割
  ↓ 输出 pred_seg：0=背景，1=肝脏，2=肿瘤
Slicer 质控
  ↓ 合格的 CT + seg
PyRadiomics 提取特征
  ↓ radiomics_features.csv
清洗临床 Excel
  ↓ clinical_clean.csv
按 case_id 合并
  ↓ master_table.csv
机器学习建模
  ↓ ORR/DCB/12个月死亡分类模型 + PFS/OS Cox 生存模型
```

影像组学的核心思想是：不要只看 CT 图像，而是把肿瘤、肝脏、背景肝实质区域里的形状、灰度、纹理、wavelet 特征转成数值。随后这些数值可以和年龄、分期、AFP、CA199、治疗方案等临床信息一起进入机器学习模型。

## 2. 本项目新增文件

```text
src/omics/
  config/clinical_columns.json
  utils.py
  00_make_demo_radiomics_from_clinical.py
  01_extract_radiomics.py
  02_clean_clinical.py
  03_merge_master_table.py
  04_train_response_models.py
  05_train_survival_models.py
examples/
  case_map_template.csv
```

`clinical_columns.json` 使用 Excel 列字母和精确表头校验字段，例如：

```text
B = id
AA = 最佳评效
CI = 事件
CJ = 进展时间
F = OS状态
G = OS时间
DM = OS事件
DN = OS时间
```

表中部分表头重复出现，例如 `肿瘤数量`、`肿瘤大小`、`TNM分期`、`OS时间`。因此脚本不按表头名字选列，而是按列字母读取并校验表头，避免把治疗后字段混入治疗前模型。

## 3. 环境安装

建议新建环境：

```bash
cd /path/to/liver_code-main
pip install -r requirements.txt
```

如果服务器 CUDA 环境已有 PyTorch，不要重复安装 torch；按你当前 CUDA 版本安装匹配的 torch 即可。

影像组学需要：

```bash
pip install SimpleITK pyradiomics
```

生存模型需要：

```bash
pip install lifelines
```

## 4. 第一步：完成分割并导出可用于影像组学的 seg

先使用原来的分割流程得到：

```text
<case_id>_pred_liver.npy
<case_id>_tumor_pred.npy
<case_id>_pred_seg.npy
```

其中 `<case_id>_pred_seg.npy` 应为：

```text
0 = background
1 = liver
2 = tumor
```

然后导出到和 CT 对齐的 NRRD/NIfTI。已有脚本：

```bash
python src/export_nrrd_from_pkl.py \
  --preproc_dir /home/my/data/liver_data/self_data/prepocessed_data \
  --case_id 16197514 \
  --pred_seg /home/my/data/liver_data/my_eval_outs/pred_tumor/16197514_pred_seg.npy \
  --out_seg /home/my/data/liver_data/my_eval_outs/slicer/16197514_pred_seg.nrrd
```

导出后用 3D Slicer 检查。如果肝脏明显包含胃、脾、肾、骨骼，或肿瘤在黑色背景里大量出现，这个病例先不要进入影像组学建模。

## 5. 第二步：准备 case_map.csv

影像组学脚本需要一个三列表格：

```csv
case_id,ct_path,seg_path
16197514,/path/to/16197514_CT.nrrd,/path/to/16197514_pred_seg.nrrd
16624879,/path/to/16624879_CT.nrrd,/path/to/16624879_pred_seg.nrrd
```

`case_id` 必须与临床 Excel 的 `B=id` 一致。

可以复制模板：

```bash
cp examples/case_map_template.csv data/case_map.csv
```

## 6. 第三步：提取影像组学特征

```bash
mkdir -p outputs/omics
python src/omics/01_extract_radiomics.py \
  --case_map data/case_map.csv \
  --out_csv outputs/omics/radiomics_features.csv \
  --liver_label 1 \
  --tumor_label 2 \
  --bin_width 25 \
  --resampled_spacing 0.8 0.8 1.5 \
  --enable_wavelet 1
```

输出包含：

```text
img_liver_volume_ml
img_tumor_volume_ml
img_background_liver_volume_ml
img_tumor_liver_ratio
rad_liver_*
rad_background_liver_*
rad_tumor_*
```

推荐先对 3-5 个病例运行，确认没有 CT/seg 尺寸不一致、seg 标签错误、肿瘤体素过少等问题，再批量运行全部病例。

## 7. 第四步：清洗临床 Excel 并构造标签

```bash
python src/omics/02_clean_clinical.py \
  --excel /path/to/副本ICC患者列表.xlsx \
  --config src/omics/config/clinical_columns.json \
  --out_csv outputs/omics/clinical_clean.csv \
  --os_source primary
```

`--os_source primary` 使用：

```text
F = OS状态
G = OS时间
```

如果你的最终数据字典规定使用后段随访字段，则改成：

```bash
--os_source followup
```

此时使用：

```text
DM = OS事件
DN = OS时间
```

脚本生成的结局字段：

```text
orr_label              CR/PR = 1，SD/PD = 0
pfs_months             PFS 月数
pfs_event              进展事件
os_months              OS 月数
os_event               OS 事件
dcb_label              CR/PR/SD 且 PFS >= 6个月 = 1
mortality_12m_label    12个月死亡标签
```

注意：治疗后才知道的字段不会进入 `clin_*` 特征列，例如最佳评效、PFS、OS、AE、下一线治疗等。

## 8. 第五步：合并临床与影像组学

```bash
python src/omics/03_merge_master_table.py \
  --clinical_csv outputs/omics/clinical_clean.csv \
  --radiomics_csv outputs/omics/radiomics_features.csv \
  --out_csv outputs/omics/master_table.csv \
  --join inner
```

`master_table.csv` 是最终建模表。列前缀含义：

```text
clin_*   临床治疗前特征
img_*    从分割 mask 直接计算的体积/比例特征
rad_*    PyRadiomics 特征
*_label  分类标签
*_months 生存时间
*_event  生存事件
```

## 9. 第六步：训练疗效分类模型

训练 ORR 模型：

```bash
python src/omics/04_train_response_models.py \
  --master outputs/omics/master_table.csv \
  --out_dir outputs/omics/models_response_orr \
  --label orr_label \
  --max_missing 0.25 \
  --corr_threshold 0.70 \
  --max_features 20 \
  --cv 5
```

也可以训练：

```bash
--label dcb_label
--label mortality_12m_label
```

脚本会分别训练三组模型：

```text
clinical    只用临床特征
radiomics   只用影像组学/体积特征
integrated  临床 + 影像组学
```

输出：

```text
orr_label_metrics.csv
orr_label_predictions.csv
orr_label_clinical_model.joblib
orr_label_radiomics_model.joblib
orr_label_integrated_model.joblib
```

重点看：

```text
AUC
PR-AUC
F1
sensitivity
specificity
```

如果 integrated 明显优于 clinical，说明影像组学提供了额外信息。

## 10. 第七步：训练 PFS/OS 生存风险模型

PFS：

```bash
python src/omics/05_train_survival_models.py \
  --master outputs/omics/master_table.csv \
  --out_dir outputs/omics/models_survival_pfs \
  --time_col pfs_months \
  --event_col pfs_event \
  --max_missing 0.25 \
  --corr_threshold 0.70 \
  --max_features 12 \
  --cv 5
```

OS：

```bash
python src/omics/05_train_survival_models.py \
  --master outputs/omics/master_table.csv \
  --out_dir outputs/omics/models_survival_os \
  --time_col os_months \
  --event_col os_event \
  --max_missing 0.25 \
  --corr_threshold 0.70 \
  --max_features 12 \
  --cv 5
```

输出：

```text
pfs_months_metrics.csv
pfs_months_clinical_risk.csv
pfs_months_radiomics_risk.csv
pfs_months_integrated_risk.csv
pfs_months_integrated_km.png
```

重点看：

```text
C-index
log-rank p
KM 曲线中 high-risk 和 low-risk 是否分开
```

## 11. 没有 CT 时先测试代码闭环

如果还没批量导出 CT/seg，可以先用合成影像组学特征测试代码能否跑通：

```bash
python src/omics/02_clean_clinical.py \
  --excel /path/to/副本ICC患者列表.xlsx \
  --config src/omics/config/clinical_columns.json \
  --out_csv outputs/omics/clinical_clean.csv \
  --os_source primary

python src/omics/00_make_demo_radiomics_from_clinical.py \
  --clinical_csv outputs/omics/clinical_clean.csv \
  --out_csv outputs/omics/demo_radiomics_features.csv

python src/omics/03_merge_master_table.py \
  --clinical_csv outputs/omics/clinical_clean.csv \
  --radiomics_csv outputs/omics/demo_radiomics_features.csv \
  --out_csv outputs/omics/master_table_demo.csv

python src/omics/04_train_response_models.py \
  --master outputs/omics/master_table_demo.csv \
  --out_dir outputs/omics/demo_response \
  --label orr_label \
  --cv 5
```

这个测试只验证代码流程，不能作为科研结果。

## 12. 最后汇报时建议展示

```text
1. 分割质控图：CT + liver/tumor mask overlay
2. radiomics 特征数量：tumor/liver/background_liver 分别多少个
3. master_table 样本数：临床病例数、影像成功提取病例数、合并后病例数
4. ORR：clinical vs radiomics vs integrated 的 AUC/PR-AUC/F1
5. PFS/OS：clinical vs radiomics vs integrated 的 C-index
6. integrated 模型的 KM 曲线：high-risk vs low-risk
7. 特征重要性：模型最终选择的 clinical/radiomics 特征
```

## 13. 重要限制

当前样本量较小，高维影像组学特征很容易过拟合。因此必须：

```text
缺失率过滤
高相关特征过滤
限制最终特征数量
交叉验证
分割质控
```

这个项目当前应定位为回顾性探索模型。正式临床应用必须有独立外部验证队列。
