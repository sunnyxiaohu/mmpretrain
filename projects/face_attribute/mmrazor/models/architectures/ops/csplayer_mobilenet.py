# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from mmcls.models.utils import SELayer
from mmcv.cnn import ConvModule
from mmrazor.models.architectures.ops.base import BaseOP
from typing import Dict
from mmrazor.registry import MODELS
from mmengine.model import BaseModule

class MBBlock_Custom(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size: int,
                 expand_ratio: float,
                 stride: int = 1,
                 se_cfg: Dict = None,
                 conv_cfg: Dict = dict(type='Conv2d'),
                 norm_cfg: Dict = dict(type='BN'),
                 act_cfg: Dict = dict(type='ReLU'),
                 with_cp: bool = False,
                 **kwargs):
        super(MBBlock_Custom, self).__init__(**kwargs)
        # super().__init__(**kwargs)
        self.in_channels=in_channels
        self.out_channels=out_channels
        self.stride=stride
        self.with_res_shortcut = (
            self.stride == 1 and self.in_channels == self.out_channels
        )
        assert self.stride in [1, 2]
        self.kernel_size = kernel_size
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.with_cp = with_cp
        self.with_se = se_cfg is not None
        self.mid_channels = int(self.in_channels * expand_ratio)
        self.with_expand_conv = (self.mid_channels != self.in_channels)

        if self.with_se:
            assert isinstance(se_cfg, dict)

        if self.with_expand_conv:
            self.expand_conv = ConvModule(
                in_channels=self.in_channels,
                out_channels=self.mid_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg)
        self.depthwise_conv = ConvModule(
            in_channels=self.mid_channels,
            out_channels=self.mid_channels,
            kernel_size=kernel_size,
            stride=self.stride,
            padding=kernel_size // 2,
            groups=self.mid_channels,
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
            if self.with_expand_conv:
                out = self.expand_conv(out)
            out = self.depthwise_conv(out)
            if self.with_se:
                out = self.se(out)

            out = self.linear_conv(out)
            if self.with_res_shortcut:
                return x + out
                
            else:
                return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)
        return out

@MODELS.register_module()
class MBBlock_CSPLayer(BaseOP):    
    def __init__(self,
                 expand_ratio=3,
                 use_depthwise=False,
                 num_blocks=1,
                 stride = [2,1,1,1,1,1,1],
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='ReLU'),
                 init_cfg=None,
                 **kwargs):
        super(MBBlock_CSPLayer, self).__init__(**kwargs)
        # self.blocks = nn.Sequential(*[
        #     MBBlock_Custom(
        #         self.in_channels,
        #         self.out_channels,
        #         3,
        #         expand_ratio,
        #         stride = stride[i],
        #         se_cfg=None,
        #         conv_cfg=conv_cfg,
        #         norm_cfg=norm_cfg,
        #         act_cfg=act_cfg,
        #         with_cp=False,
        #         ) for i in range(num_blocks)
        # ])
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            blocks = MBBlock_Custom(
                self.in_channels,
                self.out_channels,
                3,
                expand_ratio,
                stride = stride[i],
                se_cfg=None,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                with_cp=False,
                )
            self.blocks.append(nn.Sequential(blocks))
            self.in_channels = self.out_channels
            
        
        
    def forward(self, x):
        for i in range(len(self.blocks)):
            x = self.blocks[i](x)
        return x
