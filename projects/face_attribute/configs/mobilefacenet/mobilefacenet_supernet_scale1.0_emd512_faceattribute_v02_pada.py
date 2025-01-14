
#from platform import architecture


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


_base_ = ['../search_space/spos_supernet_cspdarknet_attr_v2.py']

# 自定义的模块在这里统一导入(所在定义文件的项目相对路径)
custom_imports = dict(
    imports =[
    'projects.face_attribute.models.backbones.searchable_cspdarknet',
    'projects.face_attribute.models.heads.age_regression_head',
    'projects.face_attribute.models.heads.multi_task_head',
    'projects.face_attribute.models.losses.age_estimation_loss',
    'projects.face_attribute.evaluation.metrics.age_estimation',
    'projects.face_attribute.mmrazor.models.architectures.ops.csplayer_darknet_series',
    'projects.face_attribute.mmrazor.models.architectures.ops.csplayer_mobiledets',
    'projects.face_attribute.mmrazor.models.architectures.ops.csplayer_mobilenet',
    'projects.face_attribute.mmrazor.models.algorithms.spos_pada',
])


inchannels=512

architecture = dict(
    _scope_='mmcls',
    type='ImageClassifier',
    backbone=_base_.nas_backbone, # jump to search space
    head=dict(
        type='mmcls.MultiTaskHeadv2',
        task_heads=dict(
            age=dict(
                in_channels=inchannels,
                mid_channels=[256, 256],
                loss=dict(loss_weight=10.0, begin=0, end=101, type='AgeDexLoss'),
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
                loss=dict(loss_weight=5.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                type='StackedLinearClsHead')),
        ),
    neck=None, #dict(type='GlobalAveragePooling'),
    
    )

# model = dict(
#     type='mmrazor.SPOS',
#     architecture=architecture,
#     mutator=dict(type='mmrazor.NasMutator')
# )

model = dict(
    type='mmrazor.SPOSPADA',
    architecture=architecture,
    #mutator=dict(type='mmrazor.NasMutator_prob')
    mutator=dict(type='mmrazor.NasMutator')
)

model_wrapper_cfg = dict(
    type='mmrazor.SPOSPADA_DDP',
    broadcast_buffers=False,
    find_unused_parameters=True,
    search_stages = 4,
    update_sum = 120000,
    update_freq = 1000,
    )


optim_wrapper = dict(optimizer=dict(lr=0.00008, momentum=0.9, type='SGD', weight_decay=5e-05))
param_scheduler = [dict(type='CosineAnnealingLR', eta_min=1e-5, by_epoch=True)]
#param_scheduler = dict(by_epoch=True, gamma=0.98, step_size=1, type='StepLR')
randomness = dict(deterministic=False, seed=None)


data_preprocessor = dict(
    type='mmcls.ClsDataPreprocessor',
    mean=[123.675, 116.28, 103.53,],
    std=[58.395, 57.12, 57.375,],
    to_rgb=True)

dataset_type = 'MultiTaskDataset'
train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=1)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(scale=112, type='Resize'),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(type='PackMultiTaskInputs', meta_keys=('sample_idx','img_path','ori_shape','img_shape','scale_factor','flip','flip_direction',)),
]

train_dataloader = dict(
    batch_size=64,
    num_workers=8,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        type=dataset_type,
        ann_file='/home/chenzhixuan/data/face_attr/train.json',
        data_root='/home/chenzhixuan/data/face_attr/',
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
        ann_file='/home/chenzhixuan/data/face_attr/valid.json',
        data_root='/home/chenzhixuan/data/face_attr/',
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
            ]),
        )

test_cfg = dict()
test_dataloader = val_dataloader
test_evaluator = val_evaluator

default_hooks = dict(
    checkpoint=dict(interval=5, type='CheckpointHook'),
    logger=dict(interval=100, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    sync=dict(type='SyncBuffersHook'))
