_base_ = ['./mobilefacenet_supernet_scale1.0_emd512_faceattribute_v02.py']



model = dict(
    _scope_='mmrazor',
    type='sub_model',
    cfg=_base_.architecture,
    # NOTE: You can replace the yaml with the mutable_cfg searched by yourself
    fix_subnet='/home/chenzhixuan/project/mmclassification_superacme/work_dirs/mobilefacenet_search_scale1.0_emd512_faceattribute_v02/best_fix_subnet.yaml',
    init_cfg=None)
    # init_cfg = dict(
    #     type='Pretrained',
    #     checkpoint='/home/chenzhixuan/project/mmclassification_superacme/work_dirs/mobilefacenet_subnet_scale1.0_emd512_faceid_v01/epoch_10_processed_1029.pth',
    # )
# )

#find_unused_parameters = True


# test_cfg = dict(
#     type='mmrazor.SubnetExportValLoop',
#     evaluate_fixed_subnet=True,
#     calibrate_sample_num=0,
#     estimator_cfg=dict(
#         type='mmrazor.HERONResourceEstimator',
#         heronmodel_cfg=dict(
#             type='mmrazor.HERONModelWrapperv2',
#             is_quantized=False,
#             work_dir='work_dirs/mobilefacenet_subnet_scale1.0_emd512_faceattribute_v01',
#             mnn_quant_json='projects/face_attribute/mmrazor/heron_files/config_ptq.json',
#             # Uncomment and adjust `num_infer` for QoR
#             num_infer=1000,
#             infer_metric=test_evaluator,
#             # Use netron to checkout outputs_mapping.
#             outputs_mapping = {
#                 '492': 'smile',
#                 '479': 'age',
#                 '482': 'eyesopen',
#                 '483': 'gender',
#                 '486': 'glass',
#                 '489': 'mask',
#             }
#         )))

