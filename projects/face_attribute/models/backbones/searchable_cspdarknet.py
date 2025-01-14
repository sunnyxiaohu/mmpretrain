# Copyright (c) OpenMMLab. All rights reserved.
import copy
import torch
from typing import Dict, List, Optional, Sequence, Tuple, Union
from mmcv.cnn import ConvModule,DepthwiseSeparableConvModule
from mmengine.model import BaseModule
from mmengine.model import Sequential
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn import Linear, Conv2d, BatchNorm1d, BatchNorm2d,AdaptiveAvgPool2d
import torch.nn as nn
from mmrazor.registry import MODELS
import math
try:
    from mmcls.models.backbones.base_backbone import BaseBackbone
    from mmcls.models.utils import make_divisible
except ImportError:
    from mmrazor.utils import get_placeholder
    BaseBackbone = get_placeholder('mmcls')
    make_divisible = get_placeholder('mmcls')

class Flatten(BaseModule):
    def forward(self, x):
        # return x.view(x.size(0), -1)
        return torch.flatten(x, 1, -1)

class PoolBlock(BaseModule):
    def __init__(self, in_c, out_c, kernel=(1, 1), stride=(1, 1)):
        super(PoolBlock, self).__init__()
        self.layers = nn.Sequential(
            AdaptiveAvgPool2d((1,1)),
            BatchNorm2d(num_features=out_c)
        )

    def forward(self, x):
        return self.layers(x)


class GDC(BaseModule):
    def __init__(self, embedding_size):
        super(GDC, self).__init__()
        self.layers = nn.Sequential(
            PoolBlock(512, 512, kernel=(3, 3), stride=(1, 1)),
            Flatten(),
            Linear(512, embedding_size, bias=True),
            BatchNorm1d(embedding_size))

    def forward(self, x):
        return self.layers(x)

class FocusUseCov_cx(nn.Module):
    """Focus width and height information into channel space."""

    def __init__(self, 
                 in_channels, 
                 out_channels, 
                 kernel_size=1, 
                 stride=1, 
                 middle_channel=8,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish')):
        super().__init__()
        # middle channel is set for hardware,default is 12
        self.conv_focus = ConvModule(in_channels, middle_channel, 3, 2, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.conv = ConvModule(middle_channel, out_channels, kernel_size, stride, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        
    def forward(self, x):
        x = self.conv_focus(x)
        return self.conv(x)

class SPPBottleneck(BaseModule):
    """Spatial pyramid pooling layer used in YOLOv3-SPP.

    Args:
        in_channels (int): The input channels of this Module.
        out_channels (int): The output channels of this Module.
        kernel_sizes (tuple[int]): Sequential of kernel sizes of pooling
            layers. Default: (5, 9, 13).
        conv_cfg (dict): Config dict for convolution layer. Default: None,
            which means using conv2d.
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='BN').
        act_cfg (dict): Config dict for activation layer.
            Default: dict(type='Swish').
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_sizes=(5, 9, 13),
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish'),
                 init_cfg=None):
        super().__init__(init_cfg)
        mid_channels = in_channels // 2
        self.conv1 = ConvModule(
            in_channels,
            mid_channels,
            1,
            stride=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        self.poolings = nn.ModuleList([
            nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2)
            for ks in kernel_sizes
        ])
        conv2_channels = mid_channels * (len(kernel_sizes) + 1)
        self.conv2 = ConvModule(
            conv2_channels,
            out_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.cat([x] + [pooling(x) for pooling in self.poolings], dim=1)
        x = self.conv2(x)
        return x

class SPPCONVBottleneck(BaseModule):
    """Spatial pyramid pooling layer used in YOLOv3-SPP.

    Args:
        in_channels (int): The input channels of this Module.
        out_channels (int): The output channels of this Module.
        kernel_sizes (tuple[int]): Sequential of kernel sizes of pooling
            layers. Default: (5, 9, 13).
        conv_cfg (dict): Config dict for convolution layer. Default: None,
            which means using conv2d.
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='BN').
        act_cfg (dict): Config dict for activation layer.
            Default: dict(type='Swish').
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_sizes=(5, 9, 13),
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish'),
                 init_cfg=None):
        super().__init__(init_cfg)
        mid_channels = in_channels // 2
        self.conv1 = ConvModule(
            in_channels,
            mid_channels,
            1,
            stride=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        
        self.poolings = nn.ModuleList([
            ConvModule(
            mid_channels,
            mid_channels,
            3,
            stride=1,
            padding=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
            for ks in range(len(kernel_sizes))
        ])

        conv2_channels = mid_channels * (len(kernel_sizes) + 1)
        self.conv2 = ConvModule(
            conv2_channels,
            out_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.cat([x] + [pooling(x) for pooling in self.poolings], dim=1)
        x = self.conv2(x)
        return x


@MODELS.register_module()
class Searchable_CSPDarknet(BaseBackbone):

    def __init__(self,
                 arch_setting=None,
                 focusconv_use='normal',
                 deepen_factor=1.0,
                 widen_factor=1.0,
                 out_indices=(4,),
                 frozen_stages=-1,
                 use_depthwise=False,
                 arch_ovewrite=None,
                 spp_kernal_sizes=(5, 9, 13),
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish'),
                 norm_eval=False,
                 init_cfg=dict(
                     type='Kaiming',
                     layer='Conv2d',
                     a=math.sqrt(5),
                     distribution='uniform',
                     mode='fan_in',
                     nonlinearity='leaky_relu')):
        super().__init__(init_cfg)
         
        if frozen_stages not in range(-1, len(arch_setting) + 1):
            raise ValueError('frozen_stages must be in range(-1, '
                             'len(arch_setting) + 1). But received '
                             f'{frozen_stages}')

        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.use_depthwise = use_depthwise
        self.norm_eval = norm_eval
        
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule

        if focusconv_use=='calibration_c8':
            middle_channel=8
        elif focusconv_use=='calibration_c16':
            middle_channel=16
        elif focusconv_use=='calibration_c32':
            middle_channel=32
        else:
            middle_channel=12   
        arch_setting = arch_setting[0]
        self.stem = FocusUseCov_cx(
            3,
            int(arch_setting[0][0] * widen_factor),
            kernel_size=3,
            middle_channel=middle_channel,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

        self.layers = ['stem']
        # for face add gdc
        self.features = GDC(int(arch_setting[-1][1]*widen_factor))
        
        for i, (in_channels, out_channels, num_blocks, add_identity,
                use_spp,mutable_cfg) in enumerate(arch_setting):
            in_channels = int(in_channels * widen_factor)
            out_channels = int(out_channels * widen_factor)
            num_blocks = max(round(num_blocks * deepen_factor), 1)
            stage = []
            if i == 0 or i == 1:
                conv_layer = conv(
                    in_channels,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg)
                stage.append(conv_layer)
                in_channels = out_channels
            if use_spp:
                spp = SPPCONVBottleneck(
                    out_channels,
                    out_channels,
                    kernel_sizes=spp_kernal_sizes,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg)
                stage.append(spp)
            mutable_cfg.update(
                module_kwargs=dict(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    use_depthwise=use_depthwise,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg
                    ))
            stage.append(MODELS.build(mutable_cfg))
            self.add_module(f'stage{i + 1}', nn.Sequential(*stage))
            self.layers.append(f'stage{i + 1}')

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            for i in range(self.frozen_stages + 1):
                m = getattr(self, self.layers[i])
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def train(self, mode=True):
        super(Searchable_CSPDarknet, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()

    def forward(self, x):
        outs = []
        for i, layer_name in enumerate(self.layers):
            layer = getattr(self, layer_name)
            x = layer(x)
            # print ('shape check')
            # print (x.shape)
            if i in self.out_indices:
                #outs.append(x)
                outs.append(self.features(x))
        #print ('backbone output shape: ',outs[0].shape)
        return tuple(outs)

