# Copyright (c) OpenMMLab. All rights reserved.
import copy
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from mmengine.config import Config
from mmengine.model import MMDistributedDataParallel
from mmengine.runner import load_checkpoint
from mmengine.structures import BaseDataElement
from torch import nn

from mmrazor.models import MMArchitectureQuant, MMArchitectureQuantDDP
from mmrazor.registry import MODEL_WRAPPERS, MODELS
from mmrazor.structures.quantization import QConfigHandler

try:
    from torch.ao.quantization import (FakeQuantizeBase, MinMaxObserver,
                                       PerChannelMinMaxObserver,
                                       disable_observer)
except ImportError:
    from mmrazor.utils import get_placeholder

    FakeQuantizeBase = get_placeholder('torch>=1.13')
    MinMaxObserver = get_placeholder('torch>=1.13')
    PerChannelMinMaxObserver = get_placeholder('torch>=1.13')
    disable_observer = get_placeholder('torch>=1.13')

LossResults = Dict[str, torch.Tensor]
TensorResults = Union[Tuple[torch.Tensor], torch.Tensor]
PredictResults = List[BaseDataElement]
ForwardResults = Union[LossResults, TensorResults, PredictResults]


@MODELS.register_module()
class MMArchitectureQuantv2(MMArchitectureQuant):
    """General quantization for OpenMMLab's models. """

    def sync_qparams(self, src_mode: str):
        """Sync all quantize parameters in different `forward_modes`. We could
        have more than one forward mode to generate graphs, each mode will
        generate one graph. But in training, only one graph will be update, so
        we need to sync qparams in the other graphs.

        Args:
            src_mode (str): The modes of forward method.

        Note:
            `traverse()` method recursively traverses all modules to sync
                quantized graph generated from different `forward_modes`.
                This is because We have different mode ('tensor', 'predict',
                'loss') in OpenMMLab architecture which have different graph
                in some subtle ways, so we need to sync them here.
        """
        # Note: change here where necessary.
        # modes_mapping_list = [
        #     # age
        #     {'loss': 'activation_post_process_65', 'predict': 'activation_post_process_64', 'tensor': 'activation_post_process_64'},
        #     {'loss': 'activation_post_process_66', 'predict': 'activation_post_process_65', 'tensor': 'activation_post_process_65'},
        #     {'loss': 'activation_post_process_67', 'predict': 'activation_post_process_66', 'tensor': 'activation_post_process_66'},
        #     # eyesopen
        #     {'loss': 'activation_post_process_69', 'predict': 'activation_post_process_67', 'tensor': 'activation_post_process_67'},
        #     {'loss': 'activation_post_process_70', 'predict': 'activation_post_process_68', 'tensor': 'activation_post_process_68'},
        #     # gender
        #     {'loss': 'activation_post_process_72', 'predict': 'activation_post_process_69', 'tensor': 'activation_post_process_69'},
        #     # glass
        #     {'loss': 'activation_post_process_74', 'predict': 'activation_post_process_70', 'tensor': 'activation_post_process_70'},
        #     {'loss': 'activation_post_process_75', 'predict': 'activation_post_process_71', 'tensor': 'activation_post_process_71'},
        #     # mask
        #     {'loss': 'activation_post_process_77', 'predict': 'activation_post_process_72', 'tensor': 'activation_post_process_72'},
        #     {'loss': 'activation_post_process_78', 'predict': 'activation_post_process_73', 'tensor': 'activation_post_process_73'},
        #     # smile
        #     {'loss': 'activation_post_process_80', 'predict': 'activation_post_process_74', 'tensor': 'activation_post_process_74'},
        #     {'loss': 'activation_post_process_81', 'predict': 'activation_post_process_75', 'tensor': 'activation_post_process_75'},
        # ]
        # import pdb; pdb.set_trace()
        def traverse(module, prefix, nodes_mapping):
            for name, child in module._modules.items():
                if module is None:
                    continue
                child_name = f'{prefix}{name}'
                child_name = nodes_mapping.get(child_name, child_name)
                if isinstance(child, FakeQuantizeBase):
                    for name, param in child.named_parameters():
                        param_name = f'{child_name}.{name}'
                        src_param = src_state_dict[param_name]
                        if src_param.shape == param.shape:
                            param.data.copy_(src_param)
                        else:
                            requirs_grad = param.requires_grad
                            param.requires_grad = False
                            param.resize_(src_param.shape)
                            param.requires_grad = requirs_grad
                            param.data.copy_(src_param)
                    for name, buffer in child.named_buffers():
                        buffer_name = f'{child_name}.{name}'
                        src_buffer = src_state_dict[buffer_name]
                        if src_buffer.shape == buffer.shape:
                            buffer.data.copy_(src_buffer)
                        else:
                            buffer.resize_(src_buffer.shape)
                            buffer.data.copy_(src_buffer)
                else:
                    traverse(child, f'{child_name}.', nodes_mapping)

        def get_nodes_mapping(mode, src_mode, modes_mapping_list):
            nodes_mapping = {}
            for node in modes_mapping_list:
                nodes_mapping[node[mode]] = node[src_mode]
            return nodes_mapping

        def init_nodes_mapping():
            modes_mapping = {}
            for mode in self.forward_modes:
                keys = dict(self.qmodels[mode].named_modules(remove_duplicate=False)).keys()
                keys = list(filter(lambda x: x.startswith('activation_post_process_'), keys))
                keys = list(filter(lambda x: len(x.split('.')) == 1, keys))
                modes_mapping[mode] = keys
            modes_mapping_list = []
            ref_mode = self.forward_modes[0]
            for idx in range(len(modes_mapping[ref_mode])):
                mapping = {}
                for mode in self.forward_modes:
                    mapping[mode] = modes_mapping[mode][idx]
                    if idx == 0:
                        assert len(modes_mapping[ref_mode]) == len(modes_mapping[mode]), 'Mismatch nodes list.'
                modes_mapping_list.append(mapping)
            return modes_mapping_list

        modes_mapping_list = init_nodes_mapping()
        src_state_dict = self.qmodels[src_mode].state_dict()
        for mode in self.forward_modes:
            if mode == src_mode:
                continue
            nodes_mapping = get_nodes_mapping(mode, src_mode, modes_mapping_list)
            traverse(self.qmodels[mode], '', nodes_mapping)


@MODEL_WRAPPERS.register_module()
class MMArchitectureQuantDDPv2(MMArchitectureQuantDDP):
    pass
