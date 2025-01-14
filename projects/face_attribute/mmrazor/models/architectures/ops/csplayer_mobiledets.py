# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from mmcls.models.utils import SELayer
from mmcv.cnn import ConvModule
from mmcv.cnn.bricks import DropPath
from mmrazor.models.architectures.ops.base import BaseOP
from typing import Dict
from mmengine.model import BaseModule
from mmrazor.registry import MODELS

class FusedIBNBlock(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 expand_ratio,
                 se_cfg=None,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 drop_path_rate=0.,
                 with_cp=False,
                 #cancel_skip_idx=False,
                 **kwargs):

        super(FusedIBNBlock, self).__init__(**kwargs)
        self.in_channels=in_channels
        self.out_channels=out_channels
        self.stride=1
        self.with_res_shortcut = (
            self.stride == 1 and self.in_channels == self.out_channels)
        # if cancel_skip_idx:
        #     self.with_res_shortcut=False
        assert self.stride in [1, 2]
        self.kernel_size = kernel_size
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.with_cp = with_cp
        self.drop_path = DropPath(
            drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        self.with_se = se_cfg is not None
        self.mid_channels = self.in_channels * expand_ratio
        self.with_expand_conv = (self.mid_channels != self.in_channels)

        if self.with_se:
            assert isinstance(se_cfg, dict)

        #if self.with_expand_conv:
        self.expand_conv = ConvModule(
            in_channels=self.in_channels,
            out_channels=self.mid_channels,
            kernel_size=kernel_size,
            stride=self.stride,
            padding=kernel_size//2,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        if self.with_se:
            self.se = SELayer(self.mid_channels, **se_cfg)
        self.linear_conv = ConvModule(
            in_channels=self.mid_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=None)

    def forward(self, x):
        """Forward function.

        Args:
            x (torch.Tensor): The input tensor.
        Returns:
            torch.Tensor: The output tensor.
        """

        def _inner_forward(x):
            out = x

            #if self.with_expand_conv:
            out = self.expand_conv(out)

            if self.with_se:
                out = self.se(out)

            out = self.linear_conv(out)

            if self.with_res_shortcut:
                return x + self.drop_path(out)
            else:
                return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        return out


class TuckerBlock(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 compress_ratio,
                 expand_ratio,
                 se_cfg=None,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 drop_path_rate=0.,
                 with_cp=False,
                 #cancel_skip_idx=False,
                 **kwargs):

        super(TuckerBlock, self).__init__(**kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride=1
        self.with_res_shortcut = (
            self.stride == 1 and self.in_channels == self.out_channels)
        # if cancel_skip_idx:
        #     self.with_res_shortcut=False
        assert self.stride in [1, 2]
        self.kernel_size = kernel_size
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.with_cp = with_cp
        self.drop_path = DropPath(
            drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        self.with_se = se_cfg is not None
        self.mid_prev_channels = int(self.in_channels*compress_ratio)
        self.mid_latter_channels = int(self.out_channels * expand_ratio)
        #self.with_expand_conv = (self.mid_channels != self.in_channels)

        if self.with_se:
            assert isinstance(se_cfg, dict)

        #if self.with_expand_conv:
        self.compress_conv = ConvModule(
            in_channels=self.in_channels,
            out_channels=self.mid_prev_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        self.expand_conv = ConvModule(
            in_channels=self.mid_prev_channels,
            out_channels=self.mid_latter_channels,
            kernel_size=kernel_size,
            stride=self.stride,
            padding=kernel_size // 2,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        if self.with_se:
            self.se = SELayer(self.mid_channels, **se_cfg)
        self.linear_conv = ConvModule(
            in_channels=self.mid_latter_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=None)

    def forward(self, x):
        """Forward function.

        Args:
            x (torch.Tensor): The input tensor.
        Returns:
            torch.Tensor: The output tensor.
        """

        def _inner_forward(x):
            out = x

            #if self.with_expand_conv:
            out = self.compress_conv(out)

            out = self.expand_conv(out)

            if self.with_se:
                out = self.se(out)

            out = self.linear_conv(out)

            if self.with_res_shortcut:
                return x + self.drop_path(out)
            else:
                return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        return out
    
@MODELS.register_module()
class Tucker_CSPLayer(BaseOP):
    
    def __init__(self,
                 compress_ratio=0.5,
                 expand_ratio=0.5,
                 use_depthwise=False,
                 num_blocks=1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='ReLU'),
                 init_cfg=None,
                 **kwargs):
        super(Tucker_CSPLayer, self).__init__(**kwargs)
        self.blocks = nn.Sequential(*[
            TuckerBlock(
                self.in_channels,
                self.out_channels,
                3,
                compress_ratio,
                expand_ratio,
                se_cfg=None,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                drop_path_rate=0,
                with_cp=False) for _ in range(num_blocks)
        ])

    def forward(self, x):
        x_main = self.blocks(x)
        return x_main

        
@MODELS.register_module()
class FusedIBN_CSPLayer(BaseOP):
    
    def __init__(self,
                 expand_ratio=0.5,
                 num_blocks=1,
                 use_depthwise=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='ReLU'),
                 init_cfg=None,
                 **kwargs):
        super(FusedIBN_CSPLayer, self).__init__(**kwargs)
        self.blocks = nn.Sequential(*[
            FusedIBNBlock(
                self.in_channels,
                self.out_channels,
                3,
                expand_ratio,
                se_cfg=None,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                with_cp=False) for _ in range(num_blocks)
        ])

    def forward(self, x):
        x_main = self.blocks(x)
        return x_main
