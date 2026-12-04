# A2_classbalanced.py
_base_ = ['./A1_vanilla_copypaste.py']

train_dataloader = dict(
    dataset=dict(
        dataset=dict(
            _delete_=True,
            type='ClassBalancedDataset',
            oversample_thr=0.1,
            dataset=dict(
                type='CocoDataset',
                metainfo=dict(classes=('crack', 'defective_curb',
                                       'spalling', 'weed')),
                data_root='data/sidewalk_concrete/',
                ann_file='annotations/instances_train.json',
                data_prefix=dict(img='train/'),
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
                pipeline={{_base_.load_pipeline}},
                backend_args=None))))