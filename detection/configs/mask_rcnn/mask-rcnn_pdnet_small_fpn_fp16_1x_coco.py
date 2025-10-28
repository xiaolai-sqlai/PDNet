_base_ = [
    '../_base_/models/mask-rcnn_pdnet_fpn.py',
    '../_base_/datasets/coco_instance.py',
    '../_base_/schedules/schedule_1x.py', 
    '../_base_/default_runtime.py'
]

model = dict(
    backbone=dict(
        type='PDNet',
        dims=[128,256,512,1024],
        layers=[4,7,21,4],
        mlp_ratio=1.5,
        act_type="gelu",
        drop_path_rate=0.30,
        out_indices=(0, 1, 2, 3),
        pretrained=None,
        init_cfg=dict(type='Pretrained', checkpoint="/data/laishenqi/TIP_PDNet/checkpoint_small_6.5G.pth"),
    ),
    neck=dict(
        in_channels=[128,256,512,1024],
        norm_cfg=dict(type='SyncBN', requires_grad=True),
    ),
)

train_dataloader = dict(batch_size=4, num_workers=4)

# optimizer
optim_wrapper = dict(_delete_=True, type='AmpOptimWrapper', optimizer=dict(type='AdamW', lr=0.0003, betas=(0.9, 0.999), weight_decay=0.05), clip_grad=None)
