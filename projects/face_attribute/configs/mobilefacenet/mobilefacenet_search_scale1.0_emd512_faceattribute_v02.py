_base_ = ['./mobilefacenet_supernet_scale1.0_emd512_faceattribute_v02.py']

_base_.custom_imports.imports += [
        'projects.face_attribute.mmrazor.engine.runner.face_evolution_search_loop',
        'projects.face_attribute.mmrazor.heron_estimator'
]

# For speed accelerate
# _base_.val_dataloader.batch_size=256
# _base_.val_dataloader.num_workers=4
# _base_.val_dataloader.pin_memory=True
train_cfg = dict(
    _delete_=True,
    type='mmrazor.FaceEvolutionSearchLoop',
    dataloader=_base_.val_dataloader,
    evaluator=_base_.val_evaluator,
    max_epochs=20,
    num_candidates=32,
    top_k=10,
    num_mutation=16,
    num_crossover=16,
    mutate_prob=0.1,
    calibrate_dataloader=_base_.train_dataloader,
    calibrate_sample_num=10,
    estimator_cfg=dict(
        type='mmrazor.HERONResourceEstimator',
        heronmodel_cfg=dict(
            is_quantized=False,
            work_dir='work_dirs/mobilefacenet_search_scale1.0_emd512_faceattribute_v02',
            mnn_quant_json='projects/face_attribute/mmrazor/commons/heron_files/face_config_ptq.json',            
        )),
    #constraints_range=dict(ddr_io=2.0, params=2, latency=0.0005),
    constraints_range=dict(ddr_io=2.0, params=2.0, fps=(2400,6000)),
    #score_indicator=f'rank1/avg_{_base_.sample_ratio}',
    score_key='rank1/avg')


# _base_.model.architecture.input_resizer_cfg=None
#_base_.model.architecture.backbone.fp16=False
# _base_.model_wrapper_cfg.exclude_module=None

