# Copyright (c) OpenMMLab. All rights reserved.
import inspect
import math
import numbers
from numbers import Number
from PIL import Image
from typing import Dict, List, Optional, Sequence, Tuple, Union

import mmcv
import mmengine
import numpy as np
from mmcv.transforms import BaseTransform
from mmcv.transforms.utils import cache_randomness

from mmcls.registry import TRANSFORMS
from torchvision.transforms import RandomAffine as _RandomAffine
from torchvision.transforms import GaussianBlur as _GaussianBlur

try:
    import albumentations
except ImportError:
    albumentations = None


@TRANSFORMS.register_module()
class RandomAffine(BaseTransform):
    """Random affine transformation of the image keeping center invariant.
    If the image is torch Tensor, it is expected
    to have [..., H, W] shape, where ... means an arbitrary number of leading dimensions.

        Note: we just proxy `RandomAffine` from torchvision.
    """

    def __init__(self,
                 *args, **kwarg):
        self.proxy = _RandomAffine(*args, **kwarg)

    def transform(self, results: dict) -> dict:
        img = results['img'] # np.array, BGR by default
        img = img[:, :, ::-1] # np.array, RGB
        img = Image.fromarray(img) # PIL, RGB
        img = self.proxy(img)
        img = np.array(img)[:, :, ::-1] # convert back.
        results['img'] = img
        results['img_shape'] = img.shape

        return results

    def __repr__(self):
        """Print the basic information of the transform.

        Returns:
            str: Formatted string.
        """
        return self.proxy.__repr__


@TRANSFORMS.register_module()
class GaussianBlur(BaseTransform):
    """Blurs image with randomly chosen Gaussian blur.
    If the image is torch Tensor, it is expected
    to have [..., C, H, W] shape, where ... means an arbitrary number of leading dimensions.

        Note: we just proxy `GaussianBlur` from torchvision.
    """

    def __init__(self,
                 *args, **kwarg):
        self.proxy = _GaussianBlur(*args, **kwarg)

    def transform(self, results: dict) -> dict:
        img = results['img'] # np.array, BGR by default
        img = img[:, :, ::-1] # np.array, RGB
        img = Image.fromarray(img) # PIL, RGB
        img = self.proxy(img)
        img = np.array(img)[:, :, ::-1] # convert back.
        results['img'] = img
        results['img_shape'] = img.shape

        return results

    def __repr__(self):
        """Print the basic information of the transform.

        Returns:
            str: Formatted string.
        """
        return self.proxy.__repr__
