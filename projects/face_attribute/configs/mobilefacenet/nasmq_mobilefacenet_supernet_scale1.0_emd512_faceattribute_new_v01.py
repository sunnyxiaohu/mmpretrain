
from platform import architecture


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


_base_ = ['../search_space/spos_supernet_mobilefacenet_attr.py']

# 自定义的模块在这里统一导入(所在定义文件的项目相对路径)
custom_imports = dict(
    imports =[
    'projects.face_attribute.models.backbones.searchable_mobilefacenet',
    'projects.face_attribute.models.heads.age_regression_head',
    'projects.face_attribute.models.heads.multi_task_head',
    'projects.face_attribute.models.losses.age_estimation_loss',
    'projects.face_attribute.evaluation.metrics.age_estimation',
    'projects.face_attribute.mmrazor.heron_estimator',
    'projects.face_attribute.mmrazor.superacme_quantizer',
    'projects.face_attribute.mmrazor.mm_architecture',
    'projects.face_attribute.datasets.transforms.processing',
])

pretrained= '/alg-secure-data/models/chenzhixuan/exp_6_depth0_supernet/faceid_pretrain.pth'
init_cfg=dict(type='Pretrained', checkpoint=pretrained, prefix='architecture.')

data_preprocessor = dict(
    type='mmcls.ClsDataPreprocessor',
    mean=[123.675, 116.28, 103.53,],
    std=[58.395, 57.12, 57.375,],
    to_rgb=True)
inchannels=512
_base_.nas_backbone.fp16=False
architecture = dict(
    init_cfg=init_cfg,
    _scope_='mmcls',
    type='mmrazor.SearchableImageClassifier',
    data_preprocessor=data_preprocessor,
    backbone=_base_.nas_backbone, # jump to search space
    head=dict(
        type='mmcls.MultiTaskHeadv2',
        task_heads=dict(
            age=dict(
                in_channels=inchannels,
                mid_channels=[256, 256],
                loss=dict(loss_weight=2.0, begin=0, end=101, type='AgeDexLoss'),
                num_classes=101,
                search_space=_base_.age_head_mid_channels,
                type='AgeRegressionHeadv2'),
            eyesopen=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                search_space=_base_.eyesopen_head_mid_channels,
                type='StackedLinearClsHeadv2'),
            gender=dict(
                in_channels=inchannels,
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                type='LinearClsHeadv2'),
            glass=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                search_space=_base_.glass_head_mid_channels,
                type='StackedLinearClsHeadv2'),
            mask=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                search_space=_base_.mask_head_mid_channels,
                type='StackedLinearClsHeadv2'),
            smile=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=1.0, type='CrossEntropyLoss'),
                num_classes=2,
                topk=(1, ),
                search_space=_base_.smile_head_mid_channels,
                type='StackedLinearClsHeadv2'),
            face_expression=dict(
                in_channels=inchannels,
                mid_channels=[256],
                loss=dict(loss_weight=5.0, type='CrossEntropyLoss'),
                num_classes=7,
                topk=(1, ),
                search_space=_base_.face_expression_mid_channels,
                type='StackedLinearClsHeadv2')),                
        ),
    neck=None, #dict(type='GlobalAveragePooling'),
    connect_head=dict(connect_with_backbone='backbone.last_mutable_channels')
    )

global_qconfig = dict(
    w_observer=dict(type='mmrazor.PerChannelBatchLSQObserver'),
    a_observer=dict(type='mmrazor.BatchLSQObserver'),
    w_fake_quant=dict(type='mmrazor.DynamicBatchLearnableFakeQuantize'),
    a_fake_quant=dict(type='mmrazor.DynamicBatchLearnableFakeQuantize'),
    w_qscheme=dict(
        qdtype='qint8', bit=4 , is_symmetry=True, param_share_mode=4, M=0.01),
    a_qscheme=dict(qdtype='qint8', bit=8, is_symmetry=False, zero_point_trainable=True, param_share_mode=4, M=0.01),
)

qmodel = dict(
    _scope_='mmrazor',
    type='mmrazor.MMArchitectureQuantv2',
    data_preprocessor=data_preprocessor,
    architecture=architecture,
    float_checkpoint=None,
    input_shapes=(1, 3, 112, 112),
    quantizer=dict(
        type='mmrazor.SuperAcmeQuantizerv2',
        global_qconfig=global_qconfig,
        quant_bits_skipped_module_names=[
            # 'backbone.conv1.conv',
            'head.task_heads.age.layers.2.fc',
            'head.task_heads.face_expression.layers.1.fc',
        ],
        w_bits=[4, 8],
        a_bits=[4, 8],
        default_skipped_bit=8,
        tracer=dict(
            type='mmrazor.CustomTracer',
            skipped_module_classes=[
                'mmrazor.models.architectures.dynamic_ops.bricks.dynamic_conv.BigNasConv2d',
                'mmrazor.models.architectures.dynamic_ops.bricks.dynamic_function.DynamicInputResizer',
                'mmrazor.models.architectures.dynamic_ops.bricks.dynamic_linear.DynamicLinear',
                'mmrazor.models.architectures.dynamic_ops.bricks.dynamic_norm.DynamicBatchNorm1d',
                'mmrazor.models.architectures.dynamic_ops.bricks.dynamic_norm.DynamicBatchNorm2d',
            ],            
            skipped_methods=[
                'mmcls.models.heads.ClsHead._get_loss',
                'mmcls.models.heads.ClsHead._get_predictions',
                'projects.face_attribute.models.heads.multi_task_head.MultiTaskHeadv2._get_loss',
                'projects.face_attribute.models.heads.multi_task_head.MultiTaskHeadv2._get_predictions',
                'projects.face_attribute.models.heads.age_regression_head.AgeRegressionHeadv2._get_loss',
                'projects.face_attribute.models.heads.age_regression_head.AgeRegressionHeadv2._get_predictions',
            ])))

model = dict(
    type='mmrazor.QNAS',
    architecture=qmodel,
    use_spos=False,
    mutator=dict(type='mmrazor.NasMutator')
)

model_wrapper_cfg = dict(
    type='mmrazor.QNASDDP',
    broadcast_buffers=False,
    find_unused_parameters=True)

optim_wrapper = dict(optimizer=dict(lr=0.0008, momentum=0.9, type='SGD', weight_decay=5e-05))
# param_scheduler = [dict(type='CosineAnnealingLR', eta_min=1e-5, by_epoch=True)]
#param_scheduler = dict(by_epoch=True, gamma=0.98, step_size=1, type='StepLR')
randomness = dict(deterministic=False, seed=None)

dataset_type = 'MultiTaskDataset'
# train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=1)
# learning policy
max_epochs = 50
warm_epochs = 1
param_scheduler = [
    # warm up learning rate scheduler
    dict(
        type='LinearLR',
        start_factor=0.025,
        by_epoch=True,
        begin=0,
        # about 2500 iterations for ImageNet-1k
        end=warm_epochs,
        # update by iter
        convert_to_iter_based=True),
    # main learning rate scheduler
    dict(
        type='CosineAnnealingLR',
        T_max=max_epochs-warm_epochs,
        by_epoch=True,
        begin=warm_epochs,
        end=max_epochs,
        # eta_min=1e-5,
    ),
]
train_cfg = dict(
    type='mmrazor.QNASEpochBasedLoop',
    max_epochs=max_epochs,
    val_interval=1,
    qat_begin=1,
    calibrate_steps=16384,
    freeze_bn_begin=-1)
# train_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(scale=112, type='Resize'),
#     dict(direction='horizontal', prob=0.5, type='RandomFlip'),
#     dict(type='RandomApply', transforms=[dict(type='RandomAffine', degrees=0, scale=(0.8, 1), translate=(0.2, 0.2))], prob=0.7),
#     dict(type='RandomGrayscale', prob=0.5, keep_channels=True),
#     dict(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5, type='ColorJitter'),
#     dict(type='RandomApply', transforms=[
#             dict(type='RandomChoice', transforms=[
#                     dict(type='GaussianBlur', kernel_size=9),
#                     dict(type='GaussianBlur', kernel_size=7),
#                     dict(type='GaussianBlur', kernel_size=5),
#                     dict(type='GaussianBlur', kernel_size=3)])], prob=0.7),
#     dict(erase_prob=0.4, type='RandomErasing'),
#     dict(type='PackMultiTaskInputs', meta_keys=('sample_idx','img_path','ori_shape','img_shape','scale_factor','flip','flip_direction',)),
# ]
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
        #ann_file='/mnt/ssd/jpyang-data/face_attributes/LFWA+/lfwa_train.json',
        #data_root='/mnt/ssd/jpyang-data/face_attributes/LFWA+/train/',
        #ann_file='/mnt/ssd/jpyang-data/face_attributes/appa_set/appa_train.json',
        #data_root='/mnt/ssd/jpyang-data/face_attributes/appa_set/train/',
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

# val_cfg = dict()
val_cfg = dict(
    type='mmrazor.QNASValLoop', calibrate_sample_num=16384, quant_bits=[4, 8],
    estimator_cfg=dict(type='mmrazor.ResourceEstimator', input_shape=(1, 3, 112, 112)))
    # estimator_cfg=dict(
    #     type='mmrazor.HERONResourceEstimator',
    #     input_shape=(1, 3, 112, 112),
    #     heronmodel_cfg=dict(
    #         type='mmrazor.HERONModelWrapperv2',
    #         is_quantized=True,
    #         work_dir='work_dirs/nasmq_mobilefacenet_supernet_scale1.0_emd512_faceattribute_new_v01',
    #         mnn_quant_json='projects/face_attribute/mmrazor/heron_files/config_qat.json',
    #         # Uncomment and adjust `num_infer` for QoR
    #         num_infer=1000,
    #         infer_metric=None,
    #         # Use netron to checkout outputs_mapping.
    #         # exp10: 
    #         outputs_mapping = {})))
val_dataloader = dict(
    batch_size=64,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        type='MultiTaskDataset',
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
                # dict(type='ConfusionMatrix')
            ]),
        )

test_cfg = dict()
test_dataloader = val_dataloader
test_evaluator = val_evaluator

default_hooks = dict(
    checkpoint=dict(interval=1, type='CheckpointHook'),
    logger=dict(interval=100, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    sync=dict(type='SyncBuffersHook'))
