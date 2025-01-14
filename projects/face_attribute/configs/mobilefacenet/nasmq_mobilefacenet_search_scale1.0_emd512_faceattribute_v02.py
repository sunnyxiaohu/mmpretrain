_base_ = [
    './nasmq_mobilefacenet_supernet_scale1.0_emd512_faceattribute_v02.py'
]

train_cfg = dict(
    _delete_=True,
    type='mmrazor.QNASEvolutionSearchLoop',
    dataloader=_base_.val_dataloader,
    evaluator=_base_.val_evaluator,
    max_epochs=5,
    num_candidates=16,
    num_mutation=8,
    num_crossover=8,
    calibrate_dataloader=_base_.train_dataloader,
    calibrate_sample_num=8192,
    # constraints_range=dict(ddr_io=2.0, sdata=1.8, fps=(2050,6000)), For A8A8
    constraints_range=dict(ddr_io=1.0, sdata=0.8, fps=(2800,6000)),  # For W4A8
    estimator_cfg=dict(
        type='mmrazor.HERONResourceEstimator',
        input_shape=(1, 3, 112, 112),
        heronmodel_cfg=dict(
            type='mmrazor.HERONModelWrapperv2',
            is_quantized=True,
            work_dir='work_dirs/nasmq_mobilefacenet_search_scale1.0_emd512_faceattribute_v02',
            mnn_quant_json='projects/face_attribute/mmrazor/heron_files/config_qat.json',
            # Uncomment and adjust `num_infer` for QoR
            num_infer=1000,
            infer_metric=None,
            # Use netron to checkout outputs_mapping.
            # exp10: 
            outputs_mapping = {
                '193': 'smile',
                '180': 'age',
                '183': 'eyesopen',
                '184': 'gender',
                '187': 'glass',
                '190': 'mask',
            })),
    score_key='age_metric/ca5')

val_cfg = dict(_delete_=True)
# _base_.model.architecture.quantizer.nested_quant_bits_in_layer = True
