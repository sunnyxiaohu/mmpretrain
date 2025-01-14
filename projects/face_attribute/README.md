# 人脸属性 Project

在这添加人脸属性项目的说明
人脸属性识别是一个多分类任务。

该项目支持基于MMRazor进行NAS搜索、量化部署。如需MMRazor里对应的功能，应在环境中安装MMRazor。

```bash
git clone git@192.168.8.60:system/algorithm/mmrazor_superacme.git
cd mmrazor_superacme && git checkout main_dev && pip install -e .
```

## Usage

### Setup Environment
和mmclassification通用的安装步骤一致。

集群`10.10.27.95`上也有参考环境：`/home/wangshiguang/envs/pt1.13`

### Data Preparation
1. 预训练模型放置于共享网盘: `/faceid-data/datasets/cv_train/face/attribute/pretrain_models/mbface_10.pt`

2. 训练测试数据在集群`10.10.27.95`上: `/mnt/ssd/jpyang-data/face_attributes`; `10.10.27.77`上: `/mnt/ssd/face_attributes/`

### Training commands

```bash
bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/mobilefacenet_scale1.0_emd512_faceattribute_v01.py 8
```

### QAT量化训练
```
bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/lsq_superacme_mobilefacenet_faceattribute_v01.py 8
```
### Deploy commands
```
bash tools/dist_test.sh projects/face_attribute/configs/mobilefacenet/lsq_superacme_mobilefacenet_faceattribute_v01.py work_dirs/lsq_superacme_mobilefacenet_faceattribute_v01/epoch_50.pth 1
```


### NAS+MQ全流程
#### step1: 训练超网
```
bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/nasmq_mobilefacenet_supernet_scale1.0_emd512_faceattribute_v01.py 8
```
#### step2: 搜索子网
```
bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v01.py 8 --cfg-options load_from=work_dirs/nasmq_mobilefacenet_supernet_scale1.0_emd512_faceattribute_v01/epoch_25.pth
```
#### step3: 微调子网
```
bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/nasmq_mobilefacenet_subnet_scale1.0_emd512_faceattribute_v01.py 8 --cfg-options model.fix_subnet=work_dirs/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/best_fix_subnet_by_module_name.yaml model.architecture.fix_subnet=work_dirs/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/best_fix_subnet.yaml load_from=/home/wangshiguang/NAS-MQBench/mmclassification_superacme/work_dirs/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/subnet_20231129_0235.pth
```
#### step4: 部署子网
```
bash tools/dist_test.sh projects/face_attribute/configs/mobilefacenet/nasmq_mobilefacenet_subnet_scale1.0_emd512_faceattribute_v01.py work_dirs/nasmq_mobilefacenet_subnet_scale1.0_emd512_faceattribute_v01.py/epoch_25.pth 1 --cfg-options model.fix_subnet=work_dirs/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/best_fix_subnet_by_module_name.yaml model.architecture.fix_subnet=work_dirs/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/best_fix_subnet.yaml test_dataloader.batch_size=1
```

## Results

|                  | age_mae            | age_ca3            | age_ca5           | eyesopen_top1      | gender_top1         | glass_top1           | mask_top1           | smile_top1          | ddr_io   | sram_io | params   | ddr_occup | sram_occp | fps       | 备注          |
|------------------|--------------------|--------------------|-------------------|--------------------|---------------------|----------------------|---------------------|---------------------|----------|---------|----------|-----------|-----------|-----------|---------------|
| Baseline         | 3.1812             | 0.6271             | 0.8028            | 97.5438            | 97.2572             | 97.7121              | 99.8109             | 94.2834             |          |         |          |           |           |           |               |
| PTQ-W8A8-KL      | 3.2474             | 0.6164             | 0.7964            | 97.0782            | 97.1601             | 97.6984              | 99.8109             | 94.1042             | 2.0456   | 0       | 1.9953   | 1.9953    | 0         | 1906.1498 |               |
| PTQ-W8A8-KLASYM  | 3.2481             | 0.6193             |  0.7968           | 97.1877            | 97.1740             | 97.7053              | 99.8109             | 94.1607             | 2.0456   | 0       | 1.9953   | 1.9953    | 0         | 2050.6127 |               |
| PTQ- W4A8-KLASYM | 8.2136             | 0.2987             | 0.4516            | 89.6092            | 67.7551             | 96.0637              | 92.1631             | 83.8394             | 1.0957   | 0       | 1.0454   | 1.0454    | 0         | 3210.3552 |               |
| LSQ- W4A8        | 3.1854 (3.1513)    | 0.6188 (0.6250)    | 0.8037 (0.8089)   | 96.8134 (96.774)   | 96.7623 (96.653)    | 97.5309  (97.500)    | 99.7754 (99.775)    | 94.3693  (94.241)   | 1.0918   | 0       | 1.0415   | 1.0415    | 0         | -         | 50ep          |
| LSQ- WMPA8       | 3.1087   (3.1227)  | 0.6276 (0.6305)    | 0.8137 (0.8133)   | 96.6216 (96.6922)  | 96.8595 (96.910)    | 97.5480 (97.4829)    | 99.7872 (99.7871)   | 94.1828  (94.0937)  | 1.1074   | 0       | 1.0571   | 1.0571    | 0         | 3341.1389 | age输出层8bit |
| LSQ- WMPA8-asym  | 3.1180  (3.1140)   | 0.6331  (0.6302)   | 0.8155  (0.8131)  | 96.6490  (96.6648) | 96.6999   (96.718)  | 97.4112  (97.5171)   | 99.7636   (99.787） | 94.2147  (94.2508） | 1.1074   | 0       | 1.0571   | 1.0571    | 0         | 3341.1389 | act非对称量化 |

`()`内的数据为torch伪量化的结果.

## Citation
在这添加一些做项目过程中用到的参考文献，代码等，方便后续查阅。
<!-- Replace to the citation of the paper your project refers to. -->

```bibtex
@misc{2020mmclassification,
    title={OpenMMLab's Image Classification Toolbox and Benchmark},
    author={MMClassification Contributors},
    howpublished = {\url{https://github.com/open-mmlab/mmclassification}},
    year={2020}
}
```
