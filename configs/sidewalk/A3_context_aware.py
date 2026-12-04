# A3_context_aware.py
_base_ = ['./A2_classbalanced.py']

class_weights = [0.71, 1.24, 1.11, 0.94]

train_dataloader = dict(
    dataset=dict(
        pipeline=[
            dict(type='ContextAwareCopyPaste',
                 max_num_pasted=50,
                 class_weights=class_weights,
                 feather_ksize=9, feather_sigma=3.0),
            dict(type='PackDetInputs'),
        ]))