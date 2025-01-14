## 人脸属性搜索

### 0. 数据及环境路径介绍

数据：主要依赖人脸识别和人脸属性数据，视各自机器不同，放在不同的ssd目录下

环境：`10.10.27.77:/home/chenzhixuan/anaconda3/envs/py375_bak` copy from 俊培

在此基础之上，依赖mmrazor工具包，分支：`http://192.168.8.60/system/algorithm/mmrazor_superacme/-/tree/main_dev_facerecog1`

### 1. 流程

主要分为四步：超网训练，子网搜索，子网预训练，子网finetune

#### 1.1 超网训练

主要依赖搜索空间: `projects/face_attribute/configs/search_space/spos_supernet_mobilefacenet_attr.py`

```
bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/mobilefacenet_supernet_scale1.0_emd512_faceattribute_v01.py 8
```

#### 1.2 子网搜索

```
bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/mobilefacenet_search_scale1.0_emd512_faceattribute_v01.py 8 --cfg-options load_from=${超网模型地址}
```

#### 1.3 子网预训练

注意填写subnet config中的yaml路径，检查人脸识别超网中数据路径

```
bash tools/dist_train.sh projects/face-recognition/configs/mobilefacenet_subnet_scale1.0_emd512_faceid_v01.py 8
```

#### 1.4 子网finetune

```
bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/mobilefacenet_subnet_scale1.0_emd512_faceattribute_v01.py 8
```
#### 1.5 浮点精度测试(把`test_cfg`部分注释掉)
```
bash tools/dist_test.sh projects/face_attribute/configs/mobilefacenet/mobilefacenet_subnet_scale1.0_emd512_faceattribute_v01.py 8 none --cfg-options model.fix_subnet=/alg-secure-data/models/chenzhixuan/exp_6/best_fix_subnet_20231107.yaml model.init_cfg.checkpoint=/alg-secure-data/models/chenzhixuan/exp_6/face_attr_subnet_epo100_20231107.pth
```
#### 1.5 定点转换精度、性能测试
```
bash tools/dist_test.sh projects/face_attribute/configs/mobilefacenet/mobilefacenet_subnet_scale1.0_emd512_faceattribute_v01.py 1 none --cfg-options model.fix_subnet=/alg-secure-data/models/chenzhixuan/exp_6/best_fix_subnet_20231107.yaml model.init_cfg.checkpoint=/alg-secure-data/models/chenzhixuan/exp_6/face_attr_subnet_epo100_20231107.pth model.cfg.backbone.fp16=False test_cfg.estimator_cfg.heronmodel_cfg.num_infer=None
```
#### 1.6 PTQ(mmrazor)
```
bash tools/dist_test.sh projects/face_attribute/configs/mobilefacenet/ptq_superacme_mobilefacenet_subnet_scale1.0_emd512_faceattribute_v01.py 8 none --cfg-options model.architecture.fix_subnet=/alg-secure-data/models/chenzhixuan/exp_6/best_fix_subnet_20231107.yaml model.architecture.init_cfg.checkpoint=/alg-secure-data/models/chenzhixuan/exp_6/face_attr_subnet_epo100_20231107.pth
```
### 2. 结果

训好的子网模型subnet_v01路径： `/faceid-work/models/chenzhixuan/face_attr_subnet_epo100_20231107.pth`

对应搜索到的结构yaml路径： `/faceid-work/models/chenzhixuan/best_fix_subnet_20231107.yaml`

对应实验结果：

| | age_matric/mae | age_metric/ca3 | age_metric/ca5 | eyesopen_accuracy/top1 | gender_accuracy/top1 | glass_accuracy/top1 | mask_accuracy/top1 | smile_accuracy/top1 | performance |
|---|---|---|---|---|---|---|---|---|---|
baseline | 3.1238 | 0.6334 | 0.8081 | 97.2679 | 97.2965 | 97.6710 | 99.7990 | 94.3932 | fix_subnet.ddr_io: 2.0456  fix_subnet.sram_io: 0.0000  fix_subnet.params: 1.9953  fix_subnet.ddr_occp: 1.9953  fix_subnet.sram_occp: 0.0000  fix_subnet.fps: 2059.2332
subnet_v01 | 3.1287 | 0.6291 | 0.8103 | 96.9846 | 96.9727 | 97.4761 | 99.7280 | 94.2606 | fix_subnet.ddr_io: 1.5506  fix_subnet.sram_io: 0.0000  fix_subnet.params: 1.5004  fix_subnet.ddr_occp: 1.5004  fix_subnet.sram_occp: 0.0000  fix_subnet.fps: 2444.0551

