# Copyright (c) OpenMMLab. All rights reserved.
import copy
from typing import Any, Optional, Tuple, Union

import torch
from mmengine.utils import import_modules_from_strings

try:
    from torch.ao.quantization import (disable_observer, enable_fake_quant,
                                       enable_observer)
    from torch.ao.quantization.fake_quantize import FakeQuantizeBase
    from torch.ao.quantization.fx import prepare
    from torch.ao.quantization.fx.graph_module import ObservedGraphModule
    from torch.ao.quantization.qconfig_mapping import (
        _FIXED_QPARAMS_OP_TO_OBSERVER, FixedQParamsFakeQuantize, QConfig,
        QConfigMapping, default_weight_fake_quant)
    from torch.ao.quantization.quantize_fx import _fuse_fx
    from torch.fx.graph_module import GraphModule
    from torch.nn.intrinsic.qat import modules as qat_fused_modules
    from torch.nn.qat import modules as qat_modules
    from torch.onnx import register_custom_op_symbolic
except ImportError:
    from mmrazor.utils import get_package_placeholder, get_placeholder
    FakeQuantizeBase = get_placeholder('torch>=1.13')
    GraphModule = get_placeholder('torch>=1.13')
    ObservedGraphModule = get_placeholder('torch>=1.13')
    enable_fake_quant = get_placeholder('torch>=1.13')
    disable_observer = get_placeholder('torch>=1.13')
    enable_observer = get_placeholder('torch>=1.13')
    prepare = get_placeholder('torch>=1.13')
    QConfigMapping = get_placeholder('torch>=1.13')
    _fuse_fx = get_placeholder('torch>=1.13')
    qat_fused_modules = get_package_placeholder('torch>=1.13')
    qat_modules = get_package_placeholder('torch>=1.13')
    _FIXED_QPARAMS_OP_TO_OBSERVER = get_package_placeholder('torch>=1.13')
    FixedQParamsFakeQuantize = get_package_placeholder('torch>=1.13')
    QConfig = get_package_placeholder('torch>=1.13')
    default_weight_fake_quant = get_package_placeholder('torch>=1.13')

from mmrazor import digit_version
from mmrazor.models.architectures.dynamic_ops import DynamicSequential
from mmrazor.models.task_modules.tracer import build_graphmodule
from mmrazor.models.task_modules.tracer.fx.graph_utils import (_get_attrs,
    modify_fakequant_bits, register_mutables_for_dynamic_fakequant)

from mmrazor.registry import MODELS
from mmrazor.models.quantizers import SuperAcmeQuantizer
from mmrazor.models.quantizers.superacme_quantizer import del_fakequant_after_placeholder

custom_imports = 'projects.face_attribute.models.heads.multi_task_head'
multi_task_head = import_modules_from_strings(custom_imports)

@MODELS.register_module()
class SuperAcmeQuantizerv2(SuperAcmeQuantizer):
    """Quantizer for quantizing and deploying to Openvino backend.

    Each backend has its own features, for reducing the gap of quantized
    performance between before and after deployment as possible, we should
    match the backend's features in quantization.

    Openvino's some important features about quantization is as follows:
    * support_w_mode = ('per_tensor', 'per_channel')
    * support_a_mode = ('per_tensor')
    * weight range should be symmetric, such as int 8 is [-127, 127] rather
    than [-128, 127]
    """

    def prepare(self, model, concrete_args=None):
        """prepare graph to ObservedGraphModule.

        Returns:
            ObservedGraphModule: GraphModules after fuse and observer.

        Notes:
            'graph_module' after '_fuse_fx()' function will fuse conv, BN, ReLU
            into modules in SUPPORT_QAT_MODULES.
            'graph_module' after 'prepare()' function will become observed.

        Notes:
            Keep `is_qat` is True is because in Pytorch when `is_qat` is false,
            the `_fuse_fx()` function only fuse module into `nn.Squential`.
            In mmrazor, we aim to add more ptq algorithm into our pipeline such
            as Adaround, these kind of ptq method have some additional
            fake_quant  operations that we need it to be fused into our
            `SUPPORT_QAT_MODULES` type, which is a tricky way to deal with it.
        """
        # get all the dynamic seq scopes.
        scope_node_mapping = {}
        for name, module in model.named_modules():
            if isinstance(module, DynamicSequential) and 'depth' in module.mutable_attrs:
                idx_nodes = {idx+1: [] for idx in range(module.pure_module_nums)}
                scope_node_mapping[(name, module.mutable_depth)] = idx_nodes

        self.swap_ff_with_fxff(model)
        traced_graph = self.tracer.trace(model, concrete_args=concrete_args)
        graph_module = build_graphmodule(model, traced_graph)

        # set the training modes of all modules to True to `_fuse_fx` correctly
        # todo: check freezebn
        self.sync_module_training_mode(graph_module, mode=True)

        graph_module = _fuse_fx(
            graph_module=graph_module,
            is_qat=True,
            backend_config=self.backend_config)
        prepared = prepare(
            model=graph_module,
            qconfig_mapping=self.qconfig_mapping,
            is_qat=True,
            node_name_to_scope=self.tracer.node_name_to_scope,
            example_inputs=self.example_inputs,
            backend_config=self.backend_config)
        prepared = self.del_redundant_fakequant(prepared)

        prepared = del_fakequant_after_placeholder(prepared)

        match_patterns = (multi_task_head.prepare_inputs_func,)
        module_patterns = ('head.task_heads.age.layers.0.fc', 'head.task_heads.eyesopen.layers.0.fc',
            'head.task_heads.gender.fc', 'head.task_heads.glass.layers.0.fc',
            'head.task_heads.mask.layers.0.fc', 'head.task_heads.smile.layers.0.fc',
            'head.task_heads.face_expression.layers.0.fc')
        prepared = del_fakequant_before_module_by_target(
            prepared, module_patterns, match_patterns)
   
        prepared = modify_fakequant_bits(
            prepared, tuple(self.quant_bits_skipped_module_names), w_bit=self.default_skipped_bit,
            a_bit=self.default_skipped_bit, inplace=True)

        if self.w_bits or self.a_bits:
            prepared = register_mutables_for_dynamic_fakequant(
                prepared, tuple(self.quant_bits_skipped_module_names), w_bits=self.w_bits, a_bits=self.a_bits,
                default_skipped_bit=self.default_skipped_bit, w_skip=self.w_skip, a_skip=self.a_skip,
                inplace=True, nested_quant_bits_in_layer=self.nested_quant_bits_in_layer)
        # import pdb; pdb.set_trace()
        # prepared = wrap_depth_scope(
        #     prepared, scope_node_mapping, self.tracer.node_name_to_scope, True)
        return prepared


def del_fakequant_before_module_by_target(prepared_model,
                                          module_patterns: Tuple,
                                          match_patterns = None,
                                          inplace: bool = True):
    """Delete useless fakequant before modules whose type are in
    `module_patterns`.

    Args:
        prepared_model (GraphModule): Prepared standalone module.
        target_patterns (tuple): Fakequants before modules whose type is in
            `module_patterns` will be deleted.
        inplace (bool): Can optionally do the operation in-place.
            Defaults to True.

    Returns:
        GraphModule: Prepared standalone module after deletion.
    """
    if not inplace:
        prepared_model = copy.deepcopy(prepared_model)
    new_graph = copy.deepcopy(prepared_model.graph)
    # check if graph contains 
    matched = False
    for node in new_graph.nodes:
        if match_patterns is None or node.target in match_patterns:
            matched = True
            break
    if not matched:
        return prepared_model

    for node in new_graph.nodes:
        if node.op == 'call_module' and node.target in module_patterns:
            to_erase = node.args[0]
            if not (to_erase.op == 'call_module' and isinstance(
                    _get_attrs(prepared_model, to_erase.target),
                    FakeQuantizeBase)):
                continue
            to_erase.replace_all_uses_with(to_erase.args[0])
            new_graph.erase_node(to_erase)
            delattr(prepared_model, to_erase.target)

    new_graph.lint()
    prepared_model.graph = new_graph
    return prepared_model
