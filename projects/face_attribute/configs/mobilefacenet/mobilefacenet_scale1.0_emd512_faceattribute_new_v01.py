
default_scope = 'mmcls'
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
find_unused_parameters = True
launcher = 'pytorch'
load_from = None
resume = False
log_level = 'INFO'

# 自定义的模块在这里统一导入(所在定义文件的项目相对路径)
custom_imports = dict(
    imports =[
    'projects.face_attribute.models.backbones.mobilefacenet',
    'projects.face_attribute.models.heads.age_regression_head',
    'projects.face_attribute.models.heads.multi_task_head',
    'projects.face_attribute.models.losses.age_estimation_loss',
    'projects.face_attribute.evaluation.metrics.age_estimation',
    'projects.face_attribute.mmrazor.heron_estimator',
    'projects.face_attribute.datasets.transforms.processing',
])

pretrained="/alg-secure-data/datasets/cv_train/face/attribute/pretrain_models/mbface_10.pt"
init_cfg=dict(type='Pretrained', checkpoint=pretrained)

# init_cfg=None


data_preprocessor = dict(
    type='mmcls.ClsDataPreprocessor',
    mean=[123.675, 116.28, 103.53,],
    std=[58.395, 57.12, 57.375,],
    to_rgb=True)

inchannels=512
model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(type='MobileFaceNet', embedding_size=512, out_h=7, out_w=7, scale=1, init_cfg=init_cfg),
    head=dict(
        type='MultiTaskHeadv2',
        task_heads=dict(
            age=dict(
                in_channels=inchannels,
                mid_channels=[256, 256],
                loss=dict(loss_weight=2.0, begin=0, end=101, type='AgeDexLoss'),
                num_classes=101,
                type='AgeRegressionHead'),
            eyesopen=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                type='StackedLinearClsHead'),
            gender=dict(
                in_channels=inchannels,
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                type='LinearClsHead'),
            glass=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                type='StackedLinearClsHead'),
            mask=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                type='StackedLinearClsHead'),
            smile=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                type='StackedLinearClsHead'),
            face_expression=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=5.0, type='CrossEntropyLoss'),
                num_classes=7,
                topk=(1, ),
                type='StackedLinearClsHead'),),
        ),
    neck=None, #dict(type='GlobalAveragePooling'),
    type='ImageClassifier')
optim_wrapper = dict(optimizer=dict(lr=0.0008, momentum=0.9, type='SGD', weight_decay=5e-05))
param_scheduler = [dict(type='CosineAnnealingLR', eta_min=1e-5, by_epoch=True)]
#param_scheduler = dict(by_epoch=True, gamma=0.98, step_size=1, type='StepLR')
randomness = dict(deterministic=False, seed=None)

dataset_type = 'MultiTaskDataset'
train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=1)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(scale=112, type='Resize'),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(type='RandomApply', transforms=[dict(type='RandomAffine', degrees=0, scale=(0.8, 1), translate=(0.2, 0.2))], prob=0.7),
    dict(type='RandomGrayscale', prob=0.5, keep_channels=True),
    dict(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5, type='ColorJitter'),
    dict(type='RandomApply', transforms=[
            dict(type='RandomChoice', transforms=[
                    dict(type='GaussianBlur', kernel_size=9),
                    dict(type='GaussianBlur', kernel_size=7),
                    dict(type='GaussianBlur', kernel_size=5),
                    dict(type='GaussianBlur', kernel_size=3)])], prob=0.7),
    dict(erase_prob=0.4, type='RandomErasing'),
    dict(type='PackMultiTaskInputs', meta_keys=('sample_idx','img_path','ori_shape','img_shape','scale_factor','flip','flip_direction',)),
]

train_dataloader = dict(
    batch_size=64,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        type=dataset_type,
        #ann_file='/mnt/ssd/face_attributes/LFWA+/lfwa_train.json',
        #data_root='/mnt/ssd/face_attributes/LFWA+/train/',
        #ann_file='/mnt/ssd/face_attributes/appa_set/appa_train.json',
        #data_root='/mnt/ssd/face_attributes/appa_set/train/',
        ann_file='/mnt/ssd/face_attributes/train_new.json',
        data_root='/mnt/ssd/face_attributes/',
        pipeline=train_pipeline
        ),
    sampler=dict(shuffle=True, type='DefaultSampler'))

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(scale=112, type='Resize'),
    dict(type='PackMultiTaskInputs', meta_keys=('sample_idx','img_path','ori_shape','img_shape','scale_factor','flip','flip_direction',)),
]

val_cfg = dict()
val_dataloader = dict(
    batch_size=64,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        type='MultiTaskDataset',
        #ann_file='/mnt/ssd/face_attributes/LFWA+/lfwa_valid.json',
        #data_root='/mnt/ssd/face_attributes/LFWA+/valid/',
        #ann_file='/mnt/ssd/face_attributes/appa_set/appa_valid.json',
        #data_root='/mnt/ssd/face_attributes/appa_set/valid/',
        ann_file='/mnt/ssd/face_attributes/valid_new.json',
        data_root='/mnt/ssd/face_attributes/',
        pipeline=test_pipeline
        ),
    sampler=dict(shuffle=False, type='DefaultSampler'))

val_evaluator = dict(
        type='MultiTasksMetric',
        task_metrics=dict(
            age=[dict(type='AgeEstimationMetric')],
            eyesopen=[
                dict(topk=(1, ), type='Accuracy'),
            ],
            gender=[
                dict(topk=(1, ), type='Accuracy'),
            ],
            glass=[
                dict(topk=(1, ), type='Accuracy'),
            ],
            mask=[
                dict(topk=(1, ), type='Accuracy'),
            ],
            smile=[
                dict(topk=(1, ), type='Accuracy'),
            ],
            face_expression=[
                dict(topk=(1, ), type='Accuracy'),
                dict(type='ConfusionMatrix')
            ]),
        )

#test_cfg = dict()
test_dataloader = val_dataloader
test_evaluator = val_evaluator

default_hooks = dict(
    checkpoint=dict(interval=5, type='CheckpointHook'),
    logger=dict(interval=100, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'))

test_cfg = dict(
    type='mmrazor.SubnetExportValLoop',
    evaluate_fixed_subnet=True,
    calibrate_sample_num=0,
    estimator_cfg=dict(
        type='mmrazor.HERONResourceEstimator',
        heronmodel_cfg=dict(
            type='mmrazor.HERONModelWrapperv2',
            is_quantized=False,
            work_dir='work_dirs/mobilefacenet_scale1.0_emd512_faceattribute_new_v01',
            mnn_quant_json='projects/face_attribute/mmrazor/heron_files/config_ptq.json',
            # Uncomment and adjust `num_infer` for QoR
            num_infer=None,
            infer_metric=test_evaluator,
            # Use netron to checkout outputs_mapping.
            outputs_mapping = {
                '245': 'smile',
                '232': 'age',
                '235': 'eyesopen',
                '236': 'gender',
                '239': 'glass',
                '242': 'mask',
                '248': 'face_expression',
            }
        )))
