from typing import Dict, List, Optional, Union
import os

import torch
import torch.nn as nn
from torch.nn.parallel.distributed import DistributedDataParallel
from mmengine.device import get_device
from mmengine.dist import get_rank
from mmengine.optim import OptimWrapper
from mmengine.model import MMDistributedDataParallel

from mmrazor.models import SPOS
from mmrazor.registry import MODEL_WRAPPERS, MODELS
import copy

@MODELS.register_module()
class SPOSPartialFC(SPOS):
    """Implementation of `SPOS <https://arxiv.org/abs/1904.00420>`_"""

    def train_step(self, data: List[dict],
                   optim_wrapper: OptimWrapper) -> Dict[str, torch.Tensor]:
        with optim_wrapper['architecture.backbone'].optim_context(self):
            data = self.data_preprocessor(data, True)
            feats = self.architecture.extract_feat(data['inputs'])
            # losses = self._run_forward(data, mode='loss')  # type: ignore
        with optim_wrapper['architecture.head'].optim_context(self):
            losses = self.architecture.head.loss(feats, data['data_samples'])
            optimizer_cfg = losses.pop('optimizer')
            # message_hub = MessageHub.get_current_instance()
            # cur_iter = message_hub.get_info('iter')
            # # TODO(shiguang): More common realize.
            # if cur_iter == 0:
            #     assert len(optim_wrapper.param_groups[-1]['params'][-1]) == 0
            optim_wrapper['architecture.head'].optimizer.state.pop(optim_wrapper['architecture.head'].param_groups[-1]['params'][-1], None)
            optim_wrapper['architecture.head'].param_groups[-1]['params'][-1] = optimizer_cfg['params']
            optim_wrapper['architecture.head'].optimizer.state[optimizer_cfg['params']] = optimizer_cfg['state']

        parsed_losses, log_vars = self.parse_losses(losses)  # type: ignore
        parsed_losses = optim_wrapper['architecture.head'].scale_loss(parsed_losses)
        optim_wrapper['architecture.head'].backward(parsed_losses)
        optim_wrapper['architecture.head'].step()
        optim_wrapper['architecture.backbone'].step()
        optim_wrapper['architecture.head'].zero_grad()
        optim_wrapper['architecture.backbone'].zero_grad()

        return log_vars

    def init_weights(self):
        if (isinstance(self.init_cfg, dict)
                and self.init_cfg['type'] == 'Pretrained'):
            self.init_cfg['checkpoint'] += f'_gpu{get_rank()}'
        return super().init_weights()


@MODEL_WRAPPERS.register_module()
class SPOSPartialFCDDP(DistributedDataParallel):

    def __init__(self,
                 module: nn.Module,
                 exclude_module: str,
                 broadcast_buffers: bool = False,
                 find_unused_parameters: bool = False,
                 **kwargs) -> None:
        super(DistributedDataParallel, self).__init__()
        self.module = module
        device = get_device()
        # Wrap the submodule excluded `exclude_module` with parameters of `self.module` to
        # `MMDistributedDataParallel`

        def _wrap_model(module, exclude_module):
            assert exclude_module.split('.')[0] in module._modules, f'{exclude_module} have to be a submodule of module.'
            for name, sub_module in module._modules.items():
                # recursive to math to the corresponding level.
                if exclude_module.startswith(name) and len(exclude_module.split('.')) > 1:
                    exclude_module = '.'.join(exclude_module.split('.')[1:])
                    sub_module = _wrap_model(sub_module, exclude_module)
                elif name == exclude_module:
                    sub_module = sub_module.to(device)
                # module without parameters.
                elif next(sub_module.parameters(), None) is None:
                    sub_module = sub_module.to(device)
                elif all(not p.requires_grad for p in sub_module.parameters()):
                    sub_module = sub_module.to(device)
                else:
                    sub_module = MMDistributedDataParallel(
                        module=sub_module.to(device),
                        broadcast_buffers=broadcast_buffers,
                        find_unused_parameters=find_unused_parameters,
                        **kwargs)
                module._modules[name] = sub_module
            return module

        _wrap_model(module, exclude_module)

    def train_step(self, data: List[dict],
                   optim_wrapper: OptimWrapper) -> Dict[str, torch.Tensor]:

        # supernet training, random choose a single path
        self.module.mutator.set_choices(self.module.mutator.sample_choices())

        with optim_wrapper['architecture.backbone'].optim_context(self):
            data = self.module.data_preprocessor(data, True)
            feats = self.module.architecture.extract_feat(data['inputs'])
            # losses = self.module._run_forward(data, mode='loss')  # type: ignore
        with optim_wrapper['architecture.head'].optim_context(self):
            losses = self.module.architecture.head.loss(feats, data['data_samples'])
            optimizer_cfg = losses.pop('optimizer')
            # message_hub = MessageHub.get_current_instance()
            # cur_iter = message_hub.get_info('iter')
            # # TODO(shiguang): More common realize.
            # if cur_iter == 0:
            #     assert len(optim_wrapper.param_groups[-1]['params'][-1]) == 0
            optim_wrapper['architecture.head'].optimizer.state.pop(optim_wrapper['architecture.head'].param_groups[-1]['params'][-1], None)
            optim_wrapper['architecture.head'].param_groups[-1]['params'][-1] = optimizer_cfg['params']
            optim_wrapper['architecture.head'].optimizer.state[optimizer_cfg['params']] = optimizer_cfg['state']

        parsed_losses, log_vars = self.module.parse_losses(losses)  # type: ignore
        parsed_losses = optim_wrapper['architecture.head'].scale_loss(parsed_losses)
        optim_wrapper['architecture.head'].backward(parsed_losses)
        optim_wrapper['architecture.head'].step()
        optim_wrapper['architecture.backbone'].step()
        optim_wrapper['architecture.head'].zero_grad()
        optim_wrapper['architecture.backbone'].zero_grad()

        return log_vars


    def train(self, mode: bool = True) -> 'SPOSPartialFCDDP':
        """Sets the module in training mode. """
        self.training = mode
        self.module.train(mode)
        return self

    def val_step(self, data: Union[dict, tuple, list]) -> list:
        """Gets the prediction of module during validation process.

        Args:
            data (dict or tuple or list): Data sampled from dataset.

        Returns:
            list: The predictions of given data.
        """
        return self.module.val_step(data)

    def test_step(self, data: Union[dict, tuple, list]) -> list:
        """Gets the predictions of module during testing process.

        Args:
            data (dict or tuple or list): Data sampled from dataset.

        Returns:
            list: The predictions of given data.
        """
        return self.module.test_step(data)


@MODEL_WRAPPERS.register_module()
class SPOSPartialFCDDP_PADA(DistributedDataParallel):

    def __init__(self,
                 module: nn.Module,
                 exclude_module: str,
                 broadcast_buffers: bool = False,
                 find_unused_parameters: bool = False,
                 search_stages: int = 4,
                 update_sum: int = 100000,
                 update_freq: int = 5000,
                 **kwargs) -> None:
        super(DistributedDataParallel, self).__init__()
        self.module = module
        device = get_device()
        # Wrap the submodule excluded `exclude_module` with parameters of `self.module` to
        # `MMDistributedDataParallel`

        def _wrap_model(module, exclude_module):
            assert exclude_module.split('.')[0] in module._modules, f'{exclude_module} have to be a submodule of module.'
            for name, sub_module in module._modules.items():
                # recursive to math to the corresponding level.
                if exclude_module.startswith(name) and len(exclude_module.split('.')) > 1:
                    exclude_module = '.'.join(exclude_module.split('.')[1:])
                    sub_module = _wrap_model(sub_module, exclude_module)
                elif name == exclude_module:
                    sub_module = sub_module.to(device)
                # module without parameters.
                elif next(sub_module.parameters(), None) is None:
                    sub_module = sub_module.to(device)
                elif all(not p.requires_grad for p in sub_module.parameters()):
                    sub_module = sub_module.to(device)
                else:
                    sub_module = MMDistributedDataParallel(
                        module=sub_module.to(device),
                        broadcast_buffers=broadcast_buffers,
                        find_unused_parameters=find_unused_parameters,
                        **kwargs)
                module._modules[name] = sub_module
            return module

        _wrap_model(module, exclude_module)
        
        self.grad_dict = dict()
        for i in range(search_stages):
            stage_name = 'stage'+str(i+1)
            self.grad_dict[stage_name] = dict()            
            if hasattr(self.module.architecture.backbone.module,stage_name):
                stage = getattr(self.module.architecture.backbone.module,stage_name)
                if hasattr(stage[0],'choices'):
                    choices = getattr(stage[0],'choices')
                else: 
                    choices = getattr(stage[1],'choices')
            init_prob = float(1/len(choices))
            for j in range(len(choices)):
                # temp_dict=dict()
                # temp_dict[choices[j]] = init_prob
                self.grad_dict[stage_name][choices[j]]= init_prob
        self.grad_ori = copy.deepcopy(self.grad_dict)
        self.update_grad = copy.deepcopy(self.grad_dict)
        self.update_sum = update_sum
        self.update_cur = 0
        self.update_freq = update_freq
        # self.train_data_grad_norm = []
        # self.train_sample_indices = []

    def sample_prob_with_grads_norm(self):
        path_tau = float(self.update_cur / self.update_sum)
        for stage in self.grad_dict:
            prob_sum = 0
            for name in self.grad_dict[stage]: 
                prob_sum = prob_sum+self.grad_dict[stage][name]
            for name in self.grad_dict[stage]: 
                self.grad_dict[stage][name] = self.grad_dict[stage][name]/prob_sum * path_tau + (1-path_tau) * self.grad_ori[stage][name]
            

    def train_step(self, data: List[dict],
                   optim_wrapper: OptimWrapper) -> Dict[str, torch.Tensor]:
        
        self.update_cur = self.update_cur+1
        if (self.update_cur % self.update_freq  == 0) and (self.update_cur < self.update_sum):
            self.sample_prob_with_grads_norm()
            self.update_grad = copy.deepcopy(self.grad_dict)
        
        self.module.mutator.set_choices(self.module.mutator.sample_choices(self.update_grad))
        
        with optim_wrapper['architecture.backbone'].optim_context(self):
            data = self.module.data_preprocessor(data, True)
            feats = self.module.architecture.extract_feat(data['inputs'])
        # data sample prob
        # with torch.no_grad():
        #     data_probs = F.softmax(feats[0], dim=1)
        #     target = torch.cat([i.gt_label.label for i in data['data_samples']])
        #     one_hot_targets = F.one_hot(target,num_classes=512)
        #     data_grad_norm = (torch.norm(data_probs - one_hot_targets, dim=-1).detach().cpu().numpy())
        # self.train_data_grad_norm.extend(data_grad_norm)
        # self.train_sample_indices.extend(i.sample_idx for i in data['data_samples'])
        
        with optim_wrapper['architecture.head'].optim_context(self):
            losses = self.module.architecture.head.loss(feats, data['data_samples'])
            optimizer_cfg = losses.pop('optimizer')
            optim_wrapper['architecture.head'].optimizer.state.pop(optim_wrapper['architecture.head'].param_groups[-1]['params'][-1], None)
            optim_wrapper['architecture.head'].param_groups[-1]['params'][-1] = optimizer_cfg['params']
            optim_wrapper['architecture.head'].optimizer.state[optimizer_cfg['params']] = optimizer_cfg['state']

        parsed_losses, log_vars = self.module.parse_losses(losses)  # type: ignore
        parsed_losses = optim_wrapper['architecture.head'].scale_loss(parsed_losses)
        optim_wrapper['architecture.head'].backward(parsed_losses)
        optim_wrapper['architecture.head'].step()
        optim_wrapper['architecture.backbone'].step()
        
        # data sample prob process, to do: messagehub 
        # if (self.update_cur % self.update_freq  == 0) and (self.update_cur < self.update_sum):
        #     data_sample_grad_norm = np.zeros(self.update_freq)
        #     for _idx, _grad_norm in zip(self.train_sample_indices, self.train_data_grad_norm):
        #         if data_sample_grad_norm[_idx] != 0:
        #             data_sample_grad_norm[_idx] = np.mean([data_sample_grad_norm[_idx], _grad_norm])
        #         else:
        #             data_sample_grad_norm[_idx] = _grad_norm
        #     sum_grad_norm = np.sum(data_sample_grad_norm)
        #     cur_prob = data_sample_grad_norm / sum_grad_norm
        #     new_prob = cur_prob #* args.tau
        #     self.train_data_grad_norm.clear()
        #     self.train_sample_indices.clear()
        # path sample prob process
        grad_subnet = dict()
        # extract prob dict
        for stage_key in self.grad_dict:
            grad_subnet[stage_key] = {'name':[],'values':[]}
        for name, params in self.module.architecture.backbone.module.named_parameters():
            for stage_key in self.grad_dict:
                if (stage_key in name )and ('_candidates' in name):
                    #print (name)
                    grad_subnet[stage_key]['values'].append(params.norm().item())
                    grad_subnet[stage_key]['name'].append(name.split('_candidates.')[1].split('.')[0])
                    #print (params.grad)
        # process prob dict and update self.grad_dict
        processed_grad = dict()
        for subnet_stage_key in grad_subnet:
            names = grad_subnet[subnet_stage_key]['name']
            values = grad_subnet[subnet_stage_key]['values']
            processed_grad[subnet_stage_key]=dict()
            for idx,name in enumerate(names):
                if name in processed_grad[subnet_stage_key]:
                    processed_grad[subnet_stage_key][name].append(values[idx])
                else:
                    processed_grad[subnet_stage_key][name] = []
                    processed_grad[subnet_stage_key][name].append(values[idx])
            for name in processed_grad[subnet_stage_key]:
                self.grad_dict[subnet_stage_key][name] = sum(processed_grad[subnet_stage_key][name])/len(processed_grad[subnet_stage_key][name])
                    
        optim_wrapper['architecture.head'].zero_grad()
        optim_wrapper['architecture.backbone'].zero_grad()

        return log_vars

    def train(self, mode: bool = True) -> 'SPOSPartialFCDDP':
        """Sets the module in training mode. """
        self.training = mode
        self.module.train(mode)
        return self

    def val_step(self, data: Union[dict, tuple, list]) -> list:
        """Gets the prediction of module during validation process.

        Args:
            data (dict or tuple or list): Data sampled from dataset.

        Returns:
            list: The predictions of given data.
        """
        return self.module.val_step(data)

    def test_step(self, data: Union[dict, tuple, list]) -> list:
        """Gets the predictions of module during testing process.

        Args:
            data (dict or tuple or list): Data sampled from dataset.

        Returns:
            list: The predictions of given data.
        """
        return self.module.test_step(data)


@MODEL_WRAPPERS.register_module()
class SPOSPartialFCDDP_Subnet(DistributedDataParallel):

    def __init__(self,
                 module: nn.Module,
                 exclude_module: str,
                 broadcast_buffers: bool = False,
                 find_unused_parameters: bool = False,
                 **kwargs) -> None:
        super(DistributedDataParallel, self).__init__()
        self.module = module
        device = get_device()
        # Wrap the submodule excluded `exclude_module` with parameters of `self.module` to
        # `MMDistributedDataParallel`

        def _wrap_model(module, exclude_module):
            assert exclude_module.split('.')[0] in module._modules, f'{exclude_module} have to be a submodule of module.'
            for name, sub_module in module._modules.items():
                # recursive to math to the corresponding level.
                if exclude_module.startswith(name) and len(exclude_module.split('.')) > 1:
                    exclude_module = '.'.join(exclude_module.split('.')[1:])
                    sub_module = _wrap_model(sub_module, exclude_module)
                elif name == exclude_module:
                    sub_module = sub_module.to(device)
                # module without parameters.
                elif next(sub_module.parameters(), None) is None:
                    sub_module = sub_module.to(device)
                elif all(not p.requires_grad for p in sub_module.parameters()):
                    sub_module = sub_module.to(device)
                else:
                    sub_module = MMDistributedDataParallel(
                        module=sub_module.to(device),
                        broadcast_buffers=broadcast_buffers,
                        find_unused_parameters=find_unused_parameters,
                        **kwargs)
                module._modules[name] = sub_module
            return module

        _wrap_model(module, exclude_module)

    def train_step(self, data: List[dict],
                   optim_wrapper: OptimWrapper) -> Dict[str, torch.Tensor]:

        with optim_wrapper['backbone'].optim_context(self):
            data = self.module.data_preprocessor(data, True)
            feats = self.module.extract_feat(data['inputs'])
            # losses = self.module._run_forward(data, mode='loss')  # type: ignore
        with optim_wrapper['head'].optim_context(self):
            losses = self.module.head.loss(feats, data['data_samples'])
            optimizer_cfg = losses.pop('optimizer')
            # message_hub = MessageHub.get_current_instance()
            # cur_iter = message_hub.get_info('iter')
            # # TODO(shiguang): More common realize.
            # if cur_iter == 0:
            #     assert len(optim_wrapper.param_groups[-1]['params'][-1]) == 0
            optim_wrapper['head'].optimizer.state.pop(optim_wrapper['head'].param_groups[-1]['params'][-1], None)
            optim_wrapper['head'].param_groups[-1]['params'][-1] = optimizer_cfg['params']
            optim_wrapper['head'].optimizer.state[optimizer_cfg['params']] = optimizer_cfg['state']

        parsed_losses, log_vars = self.module.parse_losses(losses)  # type: ignore
        parsed_losses = optim_wrapper['head'].scale_loss(parsed_losses)
        optim_wrapper['head'].backward(parsed_losses)
        optim_wrapper['head'].step()
        optim_wrapper['backbone'].step()
        optim_wrapper['head'].zero_grad()
        optim_wrapper['backbone'].zero_grad()

        return log_vars


    def train(self, mode: bool = True) -> 'SPOSPartialFCDDP_Subnet':
        """Sets the module in training mode. """
        self.training = mode
        self.module.train(mode)
        return self

    def val_step(self, data: Union[dict, tuple, list]) -> list:
        """Gets the prediction of module during validation process.

        Args:
            data (dict or tuple or list): Data sampled from dataset.

        Returns:
            list: The predictions of given data.
        """
        return self.module.val_step(data)

    def test_step(self, data: Union[dict, tuple, list]) -> list:
        """Gets the predictions of module during testing process.

        Args:
            data (dict or tuple or list): Data sampled from dataset.

        Returns:
            list: The predictions of given data.
        """
        return self.module.test_step(data)
