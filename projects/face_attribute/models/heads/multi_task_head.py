# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from mmengine.model import BaseModule, ModuleDict, ModuleList
from mmcv.cnn import build_activation_layer, build_norm_layer

from mmcls.registry import MODELS
from mmcls.structures import MultiTaskDataSample
from mmcls.models.heads import ClsHead, StackedLinearClsHead
from mmcls.models.heads.base_head import BaseHead
from mmrazor.models import DynamicLinear, OneShotMutableChannel

torch.fx.wrap('len')
torch.fx.wrap('prepare_inputs_func')

def prepare_inputs_func(inputs, data_samples, task_name):
    mask = torch.empty(len(data_samples), dtype=torch.bool)
    task_data_samples = []
    for i, data_sample in enumerate(data_samples):
        assert isinstance(data_sample, MultiTaskDataSample)
        sample_mask = task_name in data_sample
        mask[i] = sample_mask
        if sample_mask:
            task_data_samples.append(data_sample.get(task_name))

    # Mask the inputs of the task
    def mask_inputs(inputs, mask):
        if isinstance(inputs, Sequence):
            return type(inputs)(
                [mask_inputs(input, mask) for input in inputs])
        elif isinstance(inputs, torch.Tensor):
            return inputs[mask]

    masked_inputs = mask_inputs(inputs, mask)
    return masked_inputs, task_data_samples, mask

def loss_convertor(loss_func, task_name):

    def wrapped(inputs, data_samples, **kwargs):
        masked_inputs, task_data_samples, mask = prepare_inputs_func(inputs, data_samples, task_name)
        # (shiguang): move these code to `_get_loss` since they are untraceable.
        # if len(task_data_samples) == 0:
        #     #return {'loss': torch.tensor(0.), 'mask_size': torch.tensor(0.)}
        #     # (yangjunpei): This makes it possible to perform loss.backward when a
        #     # task does not have gt_labels within a batch
        #     loss = (inputs[0] * 0).sum()
        #     return {'loss': loss, 'mask_size': torch.tensor(0.)}
        loss_output = loss_func(masked_inputs, task_data_samples, **kwargs)
        # loss_output['mask_size'] = mask.sum().to(torch.float)
        return loss_output, mask

    return wrapped


@MODELS.register_module()
class MultiTaskHeadv2(BaseHead):
    """Multi task head.

    Args:
        task_heads (dict): Sub heads to use, the key will be use to rename the
            loss components.
        common_cfg (dict): The common settings for all heads. Defaults to an
            empty dict.
        init_cfg (dict, optional): The extra initialization settings.
            Defaults to None.
    """

    def __init__(self, task_heads, init_cfg=None, **kwargs):
        super(MultiTaskHeadv2, self).__init__(init_cfg=init_cfg)

        assert isinstance(task_heads, dict), 'The `task_heads` argument' \
            "should be a dict, which's keys are task names and values are" \
            'configs of head for the task.'

        self.task_heads = ModuleDict()

        for task_name, sub_head in task_heads.items():
            if not isinstance(sub_head, nn.Module):
                sub_head = MODELS.build(sub_head, default_args=kwargs)
            sub_head.loss = loss_convertor(sub_head.loss, task_name)
            self.task_heads[task_name] = sub_head

    def connect_with_backbone(self,
                              backbone_output_mutable: 'BaseMutable') -> None:
        """Connect dynamic backbone."""
        for task_name, sub_head in self.task_heads.items():
            if hasattr(sub_head, 'connect_with_backbone'):
                sub_head.connect_with_backbone(backbone_output_mutable)

    def forward(self, feats):
        """The forward process."""
        return {
            task_name: head(feats)
            for task_name, head in self.task_heads.items()
        }

    def loss(self, feats: Tuple[torch.Tensor],
             data_samples: List[MultiTaskDataSample], **kwargs) -> dict:
        """Calculate losses from the classification score.

        Args:
            feats (tuple[Tensor]): The features extracted from the backbone.
            data_samples (List[MultiTaskDataSample]): The annotation data of
                every samples.
            **kwargs: Other keyword arguments to forward the loss module.

        Returns:
            dict[str, Tensor]: a dictionary of loss components, each task loss
                key will be prefixed by the task_name like "task1_loss"
        """
        losses_dict = dict()
        for task_name, head in self.task_heads.items():
            head_loss, mask = head.loss(feats, data_samples, **kwargs)
            losses_dict[task_name] = (head_loss, mask)

        # (shiguang): split loss into two parts by following the criterion that
        # whether they can be traced by `torch.fx`.
        return self._get_loss(losses_dict)

    def _get_loss(self, loss_dict):
        """Unpack data samples and compute loss."""
        losses = dict()
        for task_name, (head_loss, mask) in loss_dict.items():
            for k, v in head_loss.items():
                losses[f'{task_name}_{k}'] = v
            losses[f'{task_name}_mask_size'] = mask.sum().to(torch.float)                
        return losses

    def predict(
        self,
        feats: Tuple[torch.Tensor],
        data_samples: List[MultiTaskDataSample] = None
    ) -> List[MultiTaskDataSample]:
        """Inference without augmentation.

        Args:
            feats (tuple[Tensor]): The features extracted from the backbone.
            data_samples (List[MultiTaskDataSample], optional): The annotation
                data of every samples. If not None, set ``pred_label`` of
                the input data samples. Defaults to None.

        Returns:
            List[MultiTaskDataSample]: A list of data samples which contains
            the predicted results.
        """
        predictions_dict = dict()

        for task_name, head in self.task_heads.items():
            task_samples = head.predict(feats)
            batch_size = len(task_samples)
            predictions_dict[task_name] = task_samples
        # (shiguang): split predict into two parts by following the criterion that
        # whether they can be traced by `torch.fx`.

        return self._get_predictions(predictions_dict, data_samples)

    def _get_predictions(self, predictions_dict, data_samples):
        """Post-process the output of head."""
        if data_samples is None:
            data_samples = [MultiTaskDataSample() for _ in range(batch_size)]

        for task_name, task_samples in predictions_dict.items():
            for data_sample, task_sample in zip(data_samples, task_samples):
                task_sample.set_field(
                    task_name in data_sample.tasks,
                    'eval_mask',
                    field_type='metainfo')

                if task_name in data_sample.tasks:
                    data_sample.get(task_name).update(task_sample)
                else:
                    data_sample.set_field(task_sample, task_name)

        return data_samples


def parse_values(candidate_lists: List):
    """Parse a list with format `(min_range, max_range, step)`.

    NOTE: this method is required when customizing search space in configs.
    """

    def _range_to_list(input_range: List) -> List:
        # assert len(input_range) == 3, (
        #     'The format should be `(min_range, max_range, step)` with dim=3, '
        #     f'but got dim={len(input_range)}.')
        if input_range[-1] == 'categorical':
            return list(input_range[:-1])
        start, end, step = input_range
        return list(np.arange(start, end, step))

    return [_range_to_list(i) for i in candidate_lists]


class LinearBlockv2(BaseModule):
    """Linear block for StackedLinearClsHead."""

    def __init__(self,
                 in_channels,
                 out_channels,
                 dropout_rate=0.,
                 norm_cfg=None,
                 act_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.fc = DynamicLinear(in_channels, out_channels)

        self.norm = None
        self.act = None
        self.dropout = None

        if norm_cfg is not None:
            self.norm = build_norm_layer(norm_cfg, out_channels)[1]
        if act_cfg is not None:
            self.act = build_activation_layer(act_cfg)
        if dropout_rate > 0:
            self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        """The forward process."""
        x = self.fc(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x


@MODELS.register_module()
class StackedLinearClsHeadv2(ClsHead):
    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 mid_channels: Sequence[int],
                 dropout_rate: float = 0.,
                 norm_cfg: Optional[Dict] = None,
                 act_cfg: Optional[Dict] = dict(type='ReLU'),
                 search_space = None,
                 **kwargs):
        super(StackedLinearClsHeadv2, self).__init__(**kwargs)
        self.search_space = parse_values(search_space)
        mid_channels = [max(sp) for sp in self.search_space]
        self.num_classes = num_classes
        self.in_channels = in_channels
        if self.num_classes <= 0:
            raise ValueError(
                f'num_classes={num_classes} must be a positive integer')

        assert isinstance(mid_channels, Sequence), \
            f'`mid_channels` of StackedLinearClsHead should be a sequence, ' \
            f'instead of {type(mid_channels)}'
        self.mid_channels = mid_channels

        self.dropout_rate = dropout_rate
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        self._init_layers()
        self.register_mutables()

    def connect_with_backbone(self,
                              backbone_output_mutable: 'BaseMutable') -> None:
        """Connect dynamic backbone."""

        self.layers[0].fc.register_mutable_attr('in_channels', backbone_output_mutable)

    def register_mutables(self):
        in_channel_mutable = self.in_channels
        for idx, hidden_channels in enumerate(self.search_space):
            hidden_mutable = OneShotMutableChannel(
                alias=f'task_heads.{type(self.loss).__name__}.layers.{idx}',
                num_channels=max(hidden_channels),
                candidate_choices=hidden_channels)
            if idx > 0:
                self.layers[idx].fc.register_mutable_attr('in_channels', in_channel_mutable)
            self.layers[idx].fc.register_mutable_attr('out_channels', hidden_mutable)
            if self.layers[idx].norm is not None:
                self.layers[idx].norm.register_mutable_attr('num_features', hidden_mutable)
            in_channel_mutable = hidden_mutable
        self.layers[-1].fc.register_mutable_attr('in_channels', in_channel_mutable)        

    def _init_layers(self):
        """"Init layers."""
        self.layers = ModuleList()
        in_channels = self.in_channels
        for hidden_channels in self.mid_channels:
            self.layers.append(
                LinearBlockv2(
                    in_channels,
                    hidden_channels,
                    dropout_rate=self.dropout_rate,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
            in_channels = hidden_channels

        self.layers.append(
            LinearBlockv2(
                self.mid_channels[-1],
                self.num_classes,
                dropout_rate=0.,
                norm_cfg=None,
                act_cfg=None))

    def pre_logits(self, feats: Tuple[torch.Tensor]) -> torch.Tensor:
        """The process before the final classification head.

        The input ``feats`` is a tuple of tensor, and each tensor is the
        feature of a backbone stage.
        """
        x = feats[-1]
        for layer in self.layers[:-1]:
            x = layer(x)
        return x

    @property
    def fc(self):
        """Full connected layer."""
        return self.layers[-1]

    def forward(self, feats: Tuple[torch.Tensor]) -> torch.Tensor:
        """The forward process."""
        pre_logits = self.pre_logits(feats)
        # The final classification head.
        cls_score = self.fc(pre_logits)
        return cls_score


@MODELS.register_module()
class LinearClsHeadv2(ClsHead):
    """Linear classifier head.

    Args:
        num_classes (int): Number of categories excluding the background
            category.
        in_channels (int): Number of channels in the input feature map.
        loss (dict): Config of classification loss. Defaults to
            ``dict(type='CrossEntropyLoss', loss_weight=1.0)``.
        topk (int | Tuple[int]): Top-k accuracy. Defaults to ``(1, )``.
        cal_acc (bool): Whether to calculate accuracy during training.
            If you use batch augmentations like Mixup and CutMix during
            training, it is pointless to calculate accuracy.
            Defaults to False.
        init_cfg (dict, optional): the config to control the initialization.
            Defaults to ``dict(type='Normal', layer='Linear', std=0.01)``.
    """

    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 init_cfg: Optional[dict] = dict(
                     type='Normal', layer='Linear', std=0.01),
                 **kwargs):
        super(LinearClsHeadv2, self).__init__(init_cfg=init_cfg, **kwargs)

        self.in_channels = in_channels
        self.num_classes = num_classes

        if self.num_classes <= 0:
            raise ValueError(
                f'num_classes={num_classes} must be a positive integer')

        self.fc = DynamicLinear(self.in_channels, self.num_classes)

    def connect_with_backbone(self,
                              backbone_output_mutable: 'BaseMutable') -> None:
        """Connect dynamic backbone."""

        self.fc.register_mutable_attr('in_channels', backbone_output_mutable)

    def pre_logits(self, feats: Tuple[torch.Tensor]) -> torch.Tensor:
        """The process before the final classification head.

        The input ``feats`` is a tuple of tensor, and each tensor is the
        feature of a backbone stage. In ``LinearClsHead``, we just obtain the
        feature of the last stage.
        """
        # The LinearClsHead doesn't have other module, just return after
        # unpacking.
        return feats[-1]

    def forward(self, feats: Tuple[torch.Tensor]) -> torch.Tensor:
        """The forward process."""
        pre_logits = self.pre_logits(feats)
        # The final classification head.
        cls_score = self.fc(pre_logits)
        return cls_score
