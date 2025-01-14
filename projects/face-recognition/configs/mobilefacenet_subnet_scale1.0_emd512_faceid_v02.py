_base_ = ['./mobilefacenet_supernet_scale1.0_emd512_faceid_v02.py']

model = dict(
    _scope_='mmrazor',
    type='sub_model',
    cfg=_base_.architecture,
    # NOTE: You can replace the yaml with the mutable_cfg searched by yourself
    fix_subnet='/home/chenzhixuan/project/mmclassification_superacme/work_dirs/mobilefacenet_search_scale1.0_emd512_faceattribute_v02/best_fix_subnet.yaml',
    init_cfg=None)
        
model_wrapper_cfg = dict(
    type='mmrazor.SPOSPartialFCDDP_Subnet',
    exclude_module='head',
    broadcast_buffers=False,
    find_unused_parameters=True)

find_unused_parameters = False

# default_hooks = dict(
#     checkpoint=dict(
#         type='CheckpointHook',
#         interval=1))


optim_wrapper = {
    'constructor': 'mmrazor.SeparateOptimWrapperConstructor',
    'backbone': dict(
        optimizer=dict(type='SGD', lr=0.2, momentum=0.9, weight_decay=1e-4),
        clip_grad=dict(type='norm', max_norm=5)),
    'head': dict(
        optimizer=dict(type='SGD', lr=0.2, momentum=0.9, weight_decay=1e-4),
    )}
