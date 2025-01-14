# Copyright (c) OpenMMLab. All rights reserved.
import math

import numpy as np
import torch
from typing import Iterator, Optional, Sized
from mmengine.dataset import ConcatDataset, DefaultSampler
from mmengine.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module()
class CrossDomainDefaultSampler(DefaultSampler):

    def __init__(self,
                 dataset: Sized,
                 *args,
                 **kwargs):

        assert isinstance(dataset, ConcatDataset)
        self.full_dataset = dataset
        super().__init__(dataset.datasets[0], *args, **kwargs)
