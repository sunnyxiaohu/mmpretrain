_base_ = ['./nas_mobilefacenet_supernet_scale1.0_emd512_faceattribute_new_v01.py']

# init_cfg = dict(
#     type='Pretrained',
#     checkpoint='/home/wangshiguang/NAS-MQBench/mmclassification_superacme/work_dirs/nas_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/subnet_20231129_0151.pth',
# )

model = dict(
    _delete_=True,
    _scope_='mmrazor',
    type='sub_model',
    cfg=_base_.architecture,
    # NOTE: You can replace the yaml with the mutable_cfg searched by yourself
    fix_subnet='/home/wangshiguang/NAS-MQBench/mmclassification_superacme/work_dirs/nas_mobilefacenet_search_scale1.0_emd512_faceattribute_v01/best_fix_subnet.yaml',
    init_cfg=None
)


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
val_cfg = dict(_delete_=True)

#find_unused_parameters = True


#  For finetuning
source_dataset = dict(
    type=_base_.dataset_type,
    ann_file='/mnt/ssd/face_attributes/train_new.json',
    # ann_file='/alg-secure-data/wangshiguang/smile_det/train_new_smile.json',
    data_root='/mnt/ssd/face_attributes/',
    pipeline=_base_.train_pipeline,
)

domain_dataset0 = dict(
    type=_base_.dataset_type,
    ann_file='/alg-secure-data/wangshiguang/smile_det/baby_face/train_new.json',
    data_root='/alg-secure-data/wangshiguang/smile_det/baby_face/images/',
    pipeline=_base_.train_pipeline,
)
train_dataloader = dict(
    batch_size=64,
    num_workers=8,
    dataset=dict(
        _delete_=True,
        type='ConcatDataset', datasets=[source_dataset, domain_dataset0],
    ),
    sampler=dict(shuffle=True, type='CrossDomainDefaultSampler'),
    batch_sampler=dict(type='CrossMultiDomainBatchSampler', batch_size=[63, 1], add_domain_num=1, drop_last=True)
)
# val_dataloader = dict(
#     dataset=dict(
#         ann_file='/alg-secure-data/wangshiguang/smile_det/baby_face/valid_new.json',
#         data_root='/alg-secure-data/wangshiguang/smile_det/baby_face/images/',
#     )
# )
# test_dataloader = val_dataloader

# command
# train: bash tools/dist_train.sh projects/face_attribute/configs/mobilefacenet/nas_mobilefacenet_subnet_scale1.0_emd512_faceattribute_new_v01.py 8 --cfg-options load_from=work_dirs/nas_mobilefacenet_search_scale1.0_emd512_faceattribute_new_v01/subnet_params_0.299M/subnet_20241212_0218.pth model.fix_subnet=work_dirs/nas_mobilefacenet_search_scale1.0_emd512_faceattribute_new_v01/subnet_params_0.299M/best_fix_subnet.yaml
# test: bash tools/dist_test.sh projects/face_attribute/configs/mobilefacenet/nas_mobilefacenet_subnet_scale1.0_emd512_faceattribute_new_v01.py work_dirs/nas_mobilefacenet_search_scale1.0_emd512_faceattribute_new_v01/subnet_params_0.299M/subnet_20241211_1226.pth 8 --cfg-options model.fix_subnet=work_dirs/nas_mobilefacenet_search_scale1.0_emd512_faceattribute_new_v01/subnet_params_0.299M/best_fix_subnet.yaml