# Copyright (c) OpenMMLab. All rights reserved.
import os
import copy
import os.path as osp
import sys
import zlib
from typing import Dict, Optional, Tuple, Union

import numpy as np
import MNN
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.logging import MMLogger
from torch.utils.data import DataLoader

from mmrazor.models import HERONModelWrapper
from mmrazor.registry import METRICS, TASK_UTILS

logger = MMLogger.get_current_instance()


@TASK_UTILS.register_module()
class HERONModelWrapperv2(HERONModelWrapper):
    """HERON Wrapper class.
    """

    def _process_outputs(self, outputs, data_samples):
        # # Note that here different tasks may need different post-process.
        # # Check and modify from its corresponding Head._get_predictions.
        from mmcls.structures import MultiTaskDataSample, ClsDataSample
        for k, v in outputs.items():
            v_np = v.getNumpyData()
            output_data = MNN.Tensor(v_np.shape, MNN.Halide_Type_Float,
                v_np.astype(np.float32), MNN.Tensor_DimensionType_Caffe)
            v.copyToHostTensor(output_data)
            task_sample = ClsDataSample()
            cls_score = torch.from_numpy(copy.deepcopy(output_data.getNumpyData()))
            scores = F.softmax(cls_score, dim=1)
            labels = scores.argmax(dim=1, keepdim=True).detach()
            task_sample.set_pred_score(scores.squeeze()).set_pred_label(labels.squeeze())
            task_name = self.outputs_mapping[k]

            task_sample.set_field(
                task_name in data_samples[0].tasks,
                'eval_mask',
                field_type='metainfo')
            if task_name in data_samples[0].tasks:
                data_samples[0].get(task_name).update(task_sample)
            else:
                data_samples[0].set_field(task_sample, task_name)
    
