# Copyright (c) OpenMMLab. All rights reserved.
import itertools
from typing import Iterator, List, Optional, Sized, Union

import numpy as np
import torch
from mmengine.dataset import BaseDataset
from mmengine.dist import get_dist_info, sync_random_seed
from torch.utils.data import Sampler

from mmcls.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module()
class CrossDomainBatchSampler(Sampler):
    """A sampler wrapper for grouping images with similar aspect ratio (< 1 or.

    >= 1) into a same batch.

    Args:
        sampler (Sampler): Base sampler.
        batch_size (int): Size of mini-batch.
        drop_last (bool): If ``True``, the sampler will drop the last batch if
            its size would be less than ``batch_size``.
    """

    def __init__(self,
                 sampler: Sampler,
                 batch_size: Union[int, list],
                 drop_last: bool = False,
                 shuffle: bool = True,
                 seed: Optional[int] = None) -> None:
        if not isinstance(sampler, Sampler):
            raise TypeError('sampler should be an instance of ``Sampler``, '
                            f'but got {sampler}')
        if not isinstance(batch_size, (int,list)):
            raise ValueError('batch_size should be a positive integer value or value list, '
                             f'but got batch_size={batch_size}')
        if isinstance(batch_size,int):
            if batch_size<=0:
                raise ValueError('batch_size should be a positive integer value, '
                             f'but got batch_size={batch_size}')
        self.sampler = sampler
        self.dataset = sampler.full_dataset
        if isinstance(batch_size,list):
            self.batch_size = batch_size[0]
            self.target_batch = batch_size[1]
        else:
            self.batch_size = batch_size 
            self.target_batch = 0
        self.target_indices=self._indices_of_rank(len(self.dataset.dataset.datasets[1]))
        self.target_offset = len(self.dataset.dataset.datasets[0])
        
        self.drop_last = drop_last
        rank, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size
        self.seed = sync_random_seed() if seed is None else seed
        self.shuffle = shuffle

    def __iter__(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                targetbatch = []
                if self.target_batch>0:
                    for target_idx in self.target_indices:
                        targetbatch.append(target_idx+self.target_offset)
                        if len(targetbatch) >= self.target_batch:
                            break
                    batch.extend(targetbatch)
                yield batch
                batch = []
                targetbatch = []
        if len(batch) > 0 and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        else:
            return (len(self.sampler) + self.batch_size - 1) // self.batch_size
        
        
    def _infinite_indices(self, sample_size: int) -> Iterator[int]:
        """Infinitely yield a sequence of indices."""
        g = torch.Generator()
        g.manual_seed(self.seed)
        while True:
            if self.shuffle:
                yield from torch.randperm(sample_size, generator=g).tolist()
            else:
                yield from torch.arange(sample_size).tolist()

    def _indices_of_rank(self, sample_size: int) -> Iterator[int]:
        """Slice the infinite indices by rank."""
        yield from itertools.islice(
            self._infinite_indices(sample_size), self.rank, None,
            self.world_size)


@DATA_SAMPLERS.register_module()
class CrossMultiDomainBatchSampler(CrossDomainBatchSampler):
    """A sampler wrapper for grouping images with similar aspect ratio (< 1 or.

    >= 1) into a same batch.

    Args:
        sampler (Sampler): Base sampler.
        batch_size (int): Size of mini-batch.
        drop_last (bool): If ``True``, the sampler will drop the last batch if
            its size would be less than ``batch_size``.
    """

    def __init__(self,
                 sampler: Sampler,
                 batch_size: Union[int, list],
                 add_domain_num=1,
                 drop_last: bool = False,
                 shuffle: bool = True,
                 seed: Optional[int] = None) -> None:
        if not isinstance(sampler, Sampler):
            raise TypeError('sampler should be an instance of ``Sampler``, '
                            f'but got {sampler}')
        if not isinstance(batch_size, (int,list)):
            raise ValueError('batch_size should be a positive integer value or value list, '
                             f'but got batch_size={batch_size}')
        if isinstance(batch_size,int):
            if batch_size<=0:
                raise ValueError('batch_size should be a positive integer value, '
                             f'but got batch_size={batch_size}')
        self.sampler = sampler

        self.dataset = sampler.full_dataset
        self.domain_batch = []        
        if isinstance(batch_size,list):
            self.batch_size = batch_size[0]
            for onedomainbatch in batch_size[1:]:
                self.domain_batch.append(onedomainbatch)
        else:
            self.batch_size = batch_size

        self.add_domain_num = add_domain_num
        self.domain_indices = []
        self.domain_offset = []
        last_domain_offset = 0
        for i in range(self.add_domain_num):
            onedomain_indices = self._indices_of_rank(len(self.dataset.datasets[i+1]))
            self.domain_indices.append(onedomain_indices)
            thisdomain_offset = len(self.dataset.datasets[i])+last_domain_offset
            self.domain_offset.append(thisdomain_offset)
            last_domain_offset = thisdomain_offset

        self.drop_last = drop_last
        rank, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size
        self.seed = sync_random_seed() if seed is None else seed
        self.shuffle = shuffle

    def __iter__(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                for d_idx in range(self.add_domain_num):
                    onedomain_batch = []
                    thisdomain_batchsize = self.domain_batch[d_idx]
                    thisdomain_indices = self.domain_indices[d_idx]
                    thisdomain_offset = self.domain_offset[d_idx]
                    if thisdomain_batchsize > 0:
                        for domain_idx in thisdomain_indices:
                            onedomain_batch.append(domain_idx+thisdomain_offset)
                            if len(onedomain_batch) >= thisdomain_batchsize:
                                break                            
                    batch.extend(onedomain_batch)
                yield batch
                batch = []
        if len(batch) > 0 and not self.drop_last:
            yield batch
