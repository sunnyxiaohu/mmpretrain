_base_ = [
    './mobilefacenet_scale1.0_emd512_faceattribute_new_v01.py'
]

float_checkpoint = None  # '/faceid-data/datasets/cv_train/face/attribute/pretrain_models/mbface_10.pt'

_base_.custom_imports.imports += [
    'projects.face_attribute.mmrazor.superacme_quantizer',
    'projects.face_attribute.mmrazor.mm_architecture',
    'projects.face_attribute.mmrazor.heron_estimator',
    'projects.face_attribute.datasets.transforms.processing',
]

global_qconfig = dict(
    w_observer=dict(type='mmrazor.LSQPerChannelObserver'),
    a_observer=dict(type='mmrazor.LSQObserver'),
    w_fake_quant=dict(type='mmrazor.LearnableFakeQuantize'),
    a_fake_quant=dict(type='mmrazor.LearnableFakeQuantize'),
    w_qscheme=dict(
        qdtype='qint8', bit=8, is_symmetry=True, is_symmetric_range=False),
    a_qscheme=dict(qdtype='qint8', bit=8, is_symmetry=False, zero_point_trainable=True),
)

model = dict(
    _delete_=True,
    # _scope_='mmrazor',
    type='mmrazor.MMArchitectureQuantv2',
    data_preprocessor=_base_.data_preprocessor,
    architecture=_base_.model,
    float_checkpoint=float_checkpoint,
    input_shapes=(1, 3, 112, 112),
    quantizer=dict(
        type='mmrazor.SuperAcmeQuantizerv2',
        global_qconfig=global_qconfig,
        quant_bits_skipped_module_names=[
            # 'backbone.conv1.conv',
            'head.task_heads.age.layers.2.fc',
            'head.task_heads.face_expression.layers.1.fc',
        ],
        tracer=dict(
            type='mmrazor.CustomTracer',
            skipped_methods=[
                'mmcls.models.heads.ClsHead._get_loss',
                'mmcls.models.heads.ClsHead._get_predictions',
                'projects.face_attribute.models.heads.multi_task_head.MultiTaskHeadv2._get_loss',
                'projects.face_attribute.models.heads.multi_task_head.MultiTaskHeadv2._get_predictions',
                'projects.face_attribute.models.heads.age_regression_head.AgeRegressionHead._get_loss',
                'projects.face_attribute.models.heads.age_regression_head.AgeRegressionHead._get_predictions',
            ])))

#optim_wrapper = dict(
#    optimizer=dict(type='SGD', lr=0.0001, momentum=0.9, weight_decay=0.0001))

# learning policy
param_scheduler = dict(
    _delete_=True,
    type='CosineAnnealingLR',
    T_max=50,
    by_epoch=True,
    begin=0,
    end=50)

model_wrapper_cfg = dict(
    type='mmrazor.MMArchitectureQuantDDPv2',
    broadcast_buffers=False,
    find_unused_parameters=True)

# train, val, test setting
train_cfg = dict(
    _delete_=True,
    type='mmrazor.LSQEpochBasedLoop',
    max_epochs=50,
    val_interval=1,
    freeze_bn_begin=1)
val_cfg = dict(_delete_=True, type='mmrazor.QATValLoop')

# Make sure the buffer such as min_val/max_val in saved checkpoint is the same
# among different rank.
default_hooks = dict(sync=dict(type='SyncBuffersHook'))

test_cfg = dict(
    type='mmrazor.SubnetExportValLoop',
    evaluate_fixed_subnet=True,
    calibrate_sample_num=0,
    estimator_cfg=dict(
        type='mmrazor.HERONResourceEstimator',
        heronmodel_cfg=dict(
            type='mmrazor.HERONModelWrapperv2',
            is_quantized=True,
            work_dir='work_dirs/lsq_superacme_mobilefacenet_faceattribute_v01',
            mnn_quant_json='projects/face_attribute/mmrazor/heron_files/config_qat.json',
            # Uncomment and adjust `num_infer` for QoR
            num_infer=100,
            infer_metric=_base_.test_evaluator,
            # Use netron to checkout outputs_mapping.
            outputs_mapping = {
                '~fc_11~Gemm_output_0': 'smile',
                '~fc_2~Gemm_output_0': 'age',
                '~fc_4~Gemm_output_0': 'eyesopen',
                '~fc_5~Gemm_output_0': 'gender',
                '~fc_7~Gemm_output_0': 'glass',
                '~fc_9~Gemm_output_0': 'mask',
            }
        )))
