_base_ = [
    './nas_mobilefacenet_supernet_scale1.0_emd512_faceattribute_new_v01.py'
]

train_cfg = dict(
    _delete_=True,
    type='mmrazor.EvolutionSearchLoop',
    dataloader=_base_.val_dataloader,
    evaluator=_base_.val_evaluator,
    calibrate_dataloader=_base_.val_dataloader,
    max_epochs=20,
    num_candidates=50,
    top_k=10,
    num_mutation=25,
    num_crossover=25,
    mutate_prob=0.1,
    calibrate_sample_num=32768, #32768
    constraints_range=dict(params=(0., 0.3)),  #params~(0.119, 1.59), flops~(68.633, 288.7)
    estimator_cfg=dict(
        type='mmrazor.ResourceEstimator',
        input_shape=(1, 3, 112, 112)),    
    # score_key='accuracy/top1')
    # score_key='smile_accuracy/top1')
    score_key='age_metric/ca3')


