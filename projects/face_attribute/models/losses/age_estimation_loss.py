# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn

from mmcls.models.losses.utils import weight_reduce_loss
from mmcls.registry import MODELS


def l1_loss(pred, target, weight=None, reduction='mean', avg_factor=None):
    """
    L1 loss.
    Args:
        pred (torch.Tensor): The prediction.
        target (torch.Tensor): The learning target of the prediction.
    Returns:
        torch.Tensor: Calculated loss
    """
    if target.numel() == 0:
        return pred.sum() * 0

    assert pred.size() == target.size()
    loss = torch.abs(pred - target)
    if weight is not None:
        weight = weight.float()
    loss = weight_reduce_loss(
        loss, weight=weight, reduction=reduction, avg_factor=avg_factor)
    return loss

@MODELS.register_module()
class AgeDexLoss(nn.Module):
    """Focal loss.

    Args:
        begin (float): dexloss min.
            Defaults to 0.
        end (float): dexloss max.
            Defaults to 101.
        reduction (str): The method used to reduce the loss into
            a scalar. Options are "none" and "mean". Defaults to 'mean'.
        loss_weight (float): Weight of loss. Defaults to 1.0.
    """

    def __init__(self,
                 begin=0,
                 end=101,
                 reduction='mean',
                 loss_weight=1.0):

        super(AgeDexLoss, self).__init__()
        self.begin = begin
        self.end = end
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None):
        r"""Sigmoid focal loss.

        Args:
            pred (torch.Tensor): The prediction with shape (N, \*).
            target (torch.Tensor): The ground truth label of the prediction
                with shape (N, \*), N or (N,1).
            weight (torch.Tensor, optional): Sample-wise loss weight with shape
                (N, \*). Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): The method used to reduce the
                loss into a scalar. Options are "none", "mean" and "sum".
                Defaults to None.

        Returns:
            torch.Tensor: Loss.
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (reduction_override if reduction_override else self.reduction)
        
        pred = torch.softmax(pred, dim=1)
        batch = pred.size()[0]
        
        label_value = torch.arange(self.begin, self.end, dtype=torch.float32, requires_grad=False)
        label_value = label_value.repeat(batch, 1).cuda()

        mul_value = torch.mul(pred, label_value)
        pred_sum = torch.sum(mul_value, 1)

        loss_cls = self.loss_weight * l1_loss(
            pred_sum,
            target,
            weight,
            reduction=reduction,
            avg_factor=avg_factor)
        return loss_cls
