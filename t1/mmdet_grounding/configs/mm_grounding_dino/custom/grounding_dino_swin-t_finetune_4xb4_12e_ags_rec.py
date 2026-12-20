_base_ = '../grounding_dino_swin-t_pretrain_obj365.py'

import os

# The converted ODVG jsonl is expected under:
#   data/odvg/annotations/*.jsonl
# and image paths in the jsonl remain like:
#   cropandweed/images/xxx.png
# so they resolve directly to:
#   data/odvg/cropandweed/images/xxx.png
data_root = os.environ.get('AGROVG_ODVG_ROOT', 'data/odvg')
pretrained_checkpoint = os.environ.get(
    'GROUNDING_DINO_PRETRAIN',
    'weights/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth')

# Referring-expression benchmark usually keeps a modest top-k list at test
# time and uses val for checkpoint selection, test for the final report.
model = dict(test_cfg=dict(max_per_img=30))

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomChoiceResize',
        scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                (736, 1333), (768, 1333), (800, 1333)],
        keep_ratio=True),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(
        type='RandomSamplingNegPos',
        tokenizer_name=_base_.lang_model_name,
        num_sample_negative=85,
        max_tokens=256),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                #    'tokens_positive', 'dataset_mode'))
                   'tokens_positive', 'dataset_mode', 'query_id',
                   'sample_id', 'image_id'))
]

test_pipeline = [
    dict(
        type='LoadImageFromFile', backend_args=None,
        imdecode_backend='pillow'),
    dict(
        type='FixScaleResize',
        scale=(800, 1333),
        keep_ratio=True,
        backend='pillow'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='LoadTextAnnotations'),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive', 'dataset_mode'))
]

train_dataloader = dict(
    _delete_=True,
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='ODVGDataset',
        data_root=data_root,
        ann_file='annotations/train_vg.jsonl',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=1),
        return_classes=True,
        pipeline=train_pipeline))

val_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='ODVGDataset',
        data_root=data_root,
        ann_file='annotations/val_vg.jsonl',
        data_prefix=dict(img=''),
        test_mode=True,
        return_classes=True,
        pipeline=test_pipeline))

test_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='ODVGDataset',
        data_root=data_root,
        ann_file='annotations/test_vg.jsonl',
        data_prefix=dict(img=''),
        test_mode=True,
        return_classes=True,
        pipeline=test_pipeline))

val_evaluator = dict(
    _delete_=True, type='ODVGRefExpMetric', iou_thrs=0.5, topk=(1, 5, 10))
test_evaluator = dict(
    _delete_=True, type='ODVGRefExpMetric', iou_thrs=0.5, topk=(1, 5, 10))

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.0),
        }))

max_epochs = 12
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0, end=1000),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[9, 11],
        gamma=0.1)
]

train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)

default_hooks = dict(
    checkpoint=dict(interval=1, max_keep_ckpts=3, save_best='auto'),
    logger=dict(type='LoggerHook', interval=500),
    visualization=dict(type='GroundingVisualizationHook'))

# Official pretrained checkpoint:
# https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth
load_from = pretrained_checkpoint

auto_scale_lr = dict(base_batch_size=16)
