from typing import Dict, List, Optional, Union
import os

import torch
import torch.nn as nn
from torch.nn.parallel.distributed import DistributedDataParallel

from mmengine.model import BaseModel
from mmengine.device import get_device
from mmengine.dist import get_rank
from mmengine.optim import OptimWrapper
from mmengine.model import MMDistributedDataParallel

from mmrazor.models import SPOS
from mmrazor.registry import MODEL_WRAPPERS, MODELS
from mmrazor.models.mutators import NasMutator
import numpy as np

import copy

VALID_MUTATOR_TYPE = Union[NasMutator, Dict]

@MODELS.register_module()
class SPOSPADA(SPOS):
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


def prob_sample(mutables, prob):
    choices = mutables[0].choices
    #print (mutables[0].alias)
    prob_selected = prob[mutables[0].alias]
    prob_list = list(prob_selected.values())
    return np.random.choice(choices, 1 ,p=prob_list)[0]


@MODEL_WRAPPERS.register_module()
class SPOSPADA_DDP(DistributedDataParallel):
    """Implementation of `SPOS <https://arxiv.org/abs/1904.00420>`_"""

    def __init__(self,
                 module: nn.Module,
                 broadcast_buffers: bool = False,
                 find_unused_parameters: bool = False,
                 search_stages: int = 4,
                 update_sum: int = 100000,
                 update_freq: int = 5000,
                 **kwargs
                )-> None:

        super(DistributedDataParallel, self).__init__()
        self.module = module
        #device = get_device()
        # pa/da
        #print (self.module.architecture.backbone)
        self.grad_dict = dict()
        #stage_names = ['first_stage','second_stage','third_stage','last_stage']
        for i in range(search_stages):
            stage_name = 'stage'+str(i+1)
            self.grad_dict[stage_name] = dict()            
            if hasattr(self.module.architecture.backbone,stage_name):
                stage = getattr(self.module.architecture.backbone,stage_name)
                if hasattr(stage[0],'choices'):
                    choices = getattr(stage[0],'choices')
                else: 
                    choices = getattr(stage[1],'choices')
            init_prob = float(1/len(choices))
            for j in range(len(choices)):
                self.grad_dict[stage_name][choices[j]]= init_prob
        self.grad_ori = copy.deepcopy(self.grad_dict)
        self.update_grad = copy.deepcopy(self.grad_dict)
        self.update_sum = update_sum
        self.update_cur = 0
        self.update_freq = update_freq
        # print ('init grad dict:')
        # print (self.grad_dict)


    def sample_prob_with_grads_norm(self):
        path_tau = float(self.update_cur / self.update_sum)
        for stage in self.grad_dict:
            prob_sum = 0
            for name in self.grad_dict[stage]: 
                prob_sum = prob_sum+self.grad_dict[stage][name]
            for name in self.grad_dict[stage]: 
                self.grad_dict[stage][name] = self.grad_dict[stage][name]/prob_sum * path_tau + (1-path_tau) * self.grad_ori[stage][name]
        # do grad_dict check to avoid nan 
        # print ('sample prob with grads norm')
        # print(self.grad_dict)    
    
    def train_step(self, data: List[dict],
                   optim_wrapper: OptimWrapper) -> Dict[str, torch.Tensor]:
        
        self.update_cur = self.update_cur+1
        if (self.update_cur % self.update_freq  == 0) and (self.update_cur < self.update_sum):
            self.sample_prob_with_grads_norm()
            self.update_grad = copy.deepcopy(self.grad_dict)
            print ('update prob')
            print (self.update_grad)
        
        #self.module.mutator.set_choices(self.module.mutator.sample_choices(self.update_grad))
        self.module.mutator.set_choices(self.module.mutator.sample_choices(kind=prob_sample, prob=self.update_grad))
        
        # data sample prob
        # with torch.no_grad():
        #     data_probs = F.softmax(feats[0], dim=1)
        #     target = torch.cat([i.gt_label.label for i in data['data_samples']])
        #     one_hot_targets = F.one_hot(target,num_classes=512)
        #     data_grad_norm = (torch.norm(data_probs - one_hot_targets, dim=-1).detach().cpu().numpy())
        # self.train_data_grad_norm.extend(data_grad_norm)
        # self.train_sample_indices.extend(i.sample_idx for i in data['data_samples'])
        #print (optim_wrapper)
        # with optim_wrapper['architecture.backbone'].optim_context(self):
        #     data = self.module.data_preprocessor(data, True)
        #     feats = self.module.architecture.extract_feat(data['inputs'])

        data = self.module.data_preprocessor(data, True)
        feats = self.module.architecture.extract_feat(data['inputs'])
        losses = self.module.architecture.head.loss(feats, data['data_samples'])
        parsed_losses, log_vars = self.module.parse_losses(losses)  # type: ignore
        optim_wrapper.backward(parsed_losses)
        optim_wrapper.step()
        optim_wrapper.zero_grad()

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
        for name, params in self.module.architecture.backbone.named_parameters():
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

        return log_vars

    def train(self, mode: bool = True) -> 'SPOSPADA_DDP':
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



