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

_base_ = [
    '../../face_attribute/configs/search_space/spos_supernet_cspdarknet_attr_v02.py'
]

custom_imports = dict(
    imports=[
        'projects.face_attribute.mmrazor.commons.heron_estimator',
        'projects.face_attribute.mmrazor.commons.subnet_export_val_loop',
        'projects.face-recognition.models.algorithms.spos_partialfc',
        'projects.face-recognition.models.losses.margin_loss',
        'projects.face-recognition.models.heads.partialfc_head',
        'projects.face_attribute.models.backbones.searchable_cspdarknet',
        'projects.face-recognition.datasets.mx_face_dataset',
        'projects.face-recognition.evaluation.match_rank',
        'projects.face-recognition.engine.optimizers.optimizer_constructor',
        'projects.face_attribute.mmrazor.models.architectures.ops.csplayer_darknet_series',
        'projects.face_attribute.mmrazor.models.architectures.ops.csplayer_mobiledets',
        'projects.face_attribute.mmrazor.models.architectures.ops.csplayer_mobilenet',
    ],
    allow_failed_imports=False)




# model settings
architecture = dict(
    _scope_='mmcls',
    type='ImageClassifier',   
    backbone=_base_.nas_backbone,
    head=dict(
        type='mmcls.PartialFCHead',
        embedding_size=512,
        num_classes=2059906,
        sample_rate=0.2,
        fp16=False,
        loss=dict(
            type='mmcls.CombinedMarginLoss',
            s=64,
            m1=1.0,
            m2=0.0,
            m3=0.4,
            interclass_filtering_threshold=0.0),
    ),
)

# model = dict(
#     type='mmrazor.SPOS',
#     architecture=architecture,
#     mutator=dict(type='mmrazor.NasMutator')
# )

init_cfg=None

model = dict(
    type='mmrazor.SPOSPartialFC',
    architecture=architecture,
    mutator=dict(type='mmrazor.NasMutator'))

# model_wrapper_cfg = dict(
#     type='mmrazor.SPOSPartialFCDDP',
#     exclude_module='architecture.head',
#     broadcast_buffers=False,
#     find_unused_parameters=True)


data_preprocessor=dict(
        type='mmcls.ClsDataPreprocessor',
        mean=[127.5, 127.5, 127.5],
        std=[127.5, 127.5, 127.5],
        # convert image from BGR to RGB
        to_rgb=True,
    )

# dataset settings
dataset_type = 'mmcls.MXFaceDataset'
train_pipeline = [
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackClsInputs'),
]
train_dataloader = dict(
    batch_size=256,
    num_workers=3,
    drop_last=True,
    pin_memory=True,
    dataset=dict(
        type=dataset_type,
        data_root='/faceid-data/datasets/cv_train/face/recognition/webface260m/',
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
)

mdataset_type = 'mmcls.MatchFaceDataset'
sample_ratio = 1.0
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='PackClsInputs',
        meta_keys=('sample_idx_identical_mapping', 'dataset_name')),
]
val_dataloader = dict(
    batch_size=128,
    num_workers=1,
    dataset=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type=mdataset_type,
                dataset_name='120P',
                sample_ratio=sample_ratio,
                data_root='/mnt/data/OV_test/face_recognition/120P',
                key_file='120p.key',
                data_prefix=dict(img_path='norm_facex'),
                pipeline=val_pipeline),
            dict(
                type=mdataset_type,
                dataset_name='baby_500p',
                sample_ratio=sample_ratio,
                data_root=
                '/mnt/data/OV_test/face_recognition/baby_500p',
                key_file='baby_500p.key',
                data_prefix=dict(img_path='norm_face'),
                pipeline=val_pipeline),
            dict(
                type=mdataset_type,
                dataset_name='glint1k',
                sample_ratio=sample_ratio,
                data_root=
                '/mnt/data/OV_test/face_recognition/glint1k',
                key_file='glint1k_val.key',
                data_prefix=dict(img_path='images'),
                pipeline=val_pipeline),
            dict(
                type=mdataset_type,
                dataset_name='mask_369p',
                sample_ratio=sample_ratio,
                data_root=
                '/mnt/data/OV_test/face_recognition/mask_369p',
                key_file='mask_369p.key',
                data_prefix=dict(img_path='norm_face'),
                pipeline=val_pipeline),
            dict(
                type=mdataset_type,
                dataset_name='menjin_20p',
                sample_ratio=sample_ratio,
                data_root=
                '/mnt/data/OV_test/face_recognition/menjin_20p',
                key_file='menjin_20p.key',
                data_prefix=dict(img_path='norm_face'),
                pipeline=val_pipeline),
            dict(
                type=mdataset_type,
                dataset_name='xm14',
                sample_ratio=sample_ratio,
                data_root='/mnt/data/OV_test/face_recognition/xm14',
                key_file='xm14.key',
                data_prefix=dict(img_path='norm_112'),
                pipeline=val_pipeline),
        ]),
    sampler=dict(type='DefaultSampler', shuffle=False),
)

val_evaluator = dict(type='mmcls.Rank1')

# If you want standard test, please manually configure the test dataset
test_pipeline = [
    dict(type='LoadImageFromFile'),
    # Since `data_preprocessor` will not be composed into onnx model when using `tensor` mode for foward,
    # We have to move the corresonding transforms to here.
    dict(type='Normalize', mean=127.5, std=127.5),
    dict(
        type='PackClsInputs',
        meta_keys=('sample_idx_identical_mapping', 'dataset_name')),
]


test_dataloader = val_dataloader
test_evaluator = val_evaluator

# optimizer
# optim_wrapper = {
#     'constructor':'mmcls.FaceSeparateOptimWrapperConstructor',
#     'architecture.backbone':
#     dict(
#         # type='AmpOptimWrapper',
#         # loss_scale=dict(growth_interval=100),
#         optimizer=dict(type='SGD', lr=0.2, momentum=0.9, weight_decay=1e-4),
#         clip_grad=dict(type='norm', max_norm=5)),
#     'architecture.head':
#     dict(
#         # type='AmpOptimWrapper',
#         # loss_scale=dict(growth_interval=100),
#         optimizer=dict(type='SGD', lr=0.2, momentum=0.9, weight_decay=1e-4), )
# }

# learning policy
param_scheduler = [
    # warm up learning rate scheduler
    dict(
        type='LinearLR',
        start_factor=0.0005,
        by_epoch=True,
        begin=0,
        end=2,
        # update by iter
        convert_to_iter_based=True,
    ),
    # main learning rate scheduler
    dict(
        type='PolyLR',
        power=2.0,
        by_epoch=True,
        begin=2,
        end=10,
        # update by iter
        convert_to_iter_based=True,
    )
]

# train, val, test setting
# Note that: Use LoopX is a little faster than EpochBasedTrainLoop
train_cfg = dict(by_epoch=True, max_epochs=10, val_interval=1)

test_cfg = dict()

auto_scale_lr = dict(base_batch_size=256)

# _base_.default_hooks.logger.interval = 10

val_cfg = dict()

default_hooks = dict(
    checkpoint=dict(interval=1, type='CheckpointHook'),
    logger=dict(interval=100, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    sync=dict(type='SyncBuffersHook'))