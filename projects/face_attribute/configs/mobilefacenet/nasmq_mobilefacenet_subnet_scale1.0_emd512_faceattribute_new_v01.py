_base_ = ['./nasmq_mobilefacenet_supernet_scale1.0_emd512_faceattribute_new_v01.py']

init_cfg = dict(
    type='Pretrained',
    checkpoint='/home/wangshiguang/NAS-MQBench/mmclassification_superacme/work_dirs/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/subnet_20231129_0151.pth',
)

qmodel = dict(
    _scope_='mmrazor',
    type='sub_model',
    cfg=_base_.architecture,
    # NOTE: You can replace the yaml with the mutable_cfg searched by yourself
    fix_subnet='/home/wangshiguang/NAS-MQBench/mmclassification_superacme/work_dirs/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/best_fix_subnet.yaml',
    init_cfg=None
)
global_qconfig = dict(
    w_observer=dict(type='mmrazor.LSQPerChannelObserver'),
    a_observer=dict(type='mmrazor.LSQObserver'),
    w_fake_quant=dict(type='mmrazor.LearnableFakeQuantize'),
    a_fake_quant=dict(type='mmrazor.LearnableFakeQuantize'),
    w_qscheme=dict(
        qdtype='qint8', bit=4, is_symmetry=True, is_symmetric_range=False),
    a_qscheme=dict(qdtype='qint8', bit=8, is_symmetry=False, zero_point_trainable=True),
)

model = dict(
    _delete_=True,
    # _scope_='mmrazor',
    type='mmrazor.MMArchitectureQuantv2',
    data_preprocessor=_base_.data_preprocessor,
    architecture=qmodel,
    float_checkpoint=None,
    input_shapes=(1, 3, 112, 112),
    quantizer=dict(
        type='mmrazor.SuperAcmeQuantizerv2',
        global_qconfig=global_qconfig,
        quant_bits_skipped_module_names=[
            # 'backbone.conv1.conv',
            'head.task_heads.age.layers.2.fc',
        ],
        tracer=dict(
            type='mmrazor.CustomTracer',
            skipped_methods=[
                'mmcls.models.heads.ClsHead._get_loss',
                'mmcls.models.heads.ClsHead._get_predictions',
                'projects.face_attribute.models.heads.multi_task_head.MultiTaskHeadv2._get_loss',
                'projects.face_attribute.models.heads.multi_task_head.MultiTaskHeadv2._get_predictions',
                'projects.face_attribute.models.heads.age_regression_head.AgeRegressionHeadv2._get_loss',
                'projects.face_attribute.models.heads.age_regression_head.AgeRegressionHeadv2._get_predictions',
            ])))

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.00001, momentum=0.9, weight_decay=0.0001))

# learning policy
max_epochs = 25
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
        end=max_epochs
    ),
]

model_wrapper_cfg = dict(
    type='mmrazor.MMArchitectureQuantDDPv2',
    broadcast_buffers=False,
    find_unused_parameters=True)

# train, val, test setting
train_cfg = dict(
    _delete_=True,
    type='mmrazor.LSQEpochBasedLoop',
    max_epochs=max_epochs,
    val_interval=1,
    calibrate_steps=0,
    freeze_bn_begin=1)
val_cfg = dict(_delete_=True, type='mmrazor.QATValLoop')

#find_unused_parameters = True


# Uncomment for deployment test.
test_cfg = dict(
    type='mmrazor.SubnetExportValLoop',
    evaluate_fixed_subnet=True,
    calibrate_sample_num=0,
    estimator_cfg=dict(
        type='mmrazor.HERONResourceEstimator',
        heronmodel_cfg=dict(
            type='mmrazor.HERONModelWrapperv2',
            is_quantized=True,
            work_dir='work_dirs/nasmq_mobilefacenet_subnet_scale1.0_emd512_faceattribute_new_v01',
            mnn_quant_json='projects/face_attribute/mmrazor/heron_files/config_qat.json',
            # Uncomment and adjust `num_infer` for QoR
            num_infer=None,
            infer_metric=_base_.test_evaluator,
            # Use netron to checkout outputs_mapping.
            outputs_mapping = {
                '~fc_2~Gemm_output_0': 'age',
                '~fc_4~Gemm_output_0': 'eyesopen',
                '~fc_7~Gemm_output_0': 'glass',
                '~fc_9~Gemm_output_0': 'mask',
                '~fc_11~Gemm_output_0': 'smile',
                '~fc_5~Gemm_output_0': 'gender',
                '~fc_13~Gemm_output_0': 'face_expression',
            }
        )))
