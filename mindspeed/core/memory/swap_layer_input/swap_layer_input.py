# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from functools import wraps

import torch

from mindspeed.core.memory.swap_layer_input.swap_layer_input_manager import SwapLayerInputManager
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import LayerGraph


def swap_layer_input_init_wrapper(fn):
    """Wrap ``TransformerLayer.__init__`` to attach the layer-input swap manager.

    MTP layers are excluded because they are not part of the decoder-layer swap chain.
    """

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        result = fn(self, *args, **kwargs)
        # Megatron 0.18 exposes the MTP marker as ``is_mtp_layer``. Keep the
        # MindSpeed-LLM alias for compatibility, but do not register MTP layers
        # in the decoder-layer swap chain.
        is_mtp_layer = getattr(self, 'is_mtp_layer', getattr(self, 'is_mtp', False))
        if not hasattr(self, 'swap_manager') and not is_mtp_layer:
            self.swap_manager = SwapLayerInputManager(custom_check_fn=lambda x: getattr(x, 'swap_this_tensor', False))

        return result

    return wrapper


def swap_layer_input_forward_wrapper(fn):
    """Wrap ``TransformerLayer.forward`` to swap the layer input and register the backward hook."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, 'swap_manager'):
            return fn(self, *args, **kwargs)

        hidden_states = None
        if 'hidden_states' in kwargs:
            hidden_states = kwargs['hidden_states']
        elif len(args) > 0 and isinstance(args[0], torch.Tensor):
            hidden_states = args[0]
        if hidden_states is None:
            raise ValueError('swap-layer-input requires hidden_states as a tensor argument.')
        hidden_states.swap_this_tensor = True

        if not torch.is_grad_enabled():
            self.swap_manager.swap_out_tensors([hidden_states])
            self.swap_manager.forward_hook()
        result = fn(self, *args, **kwargs)
        # The last layer has no local swap entry but its hook still launches
        # the previous layer's prefetch. Empty local queues are handled by the
        # manager so ordinary grad-enabled forwards remain safe.
        if result[0].requires_grad:
            result[0].register_hook(self.swap_manager.backward_hook)
        return result

    return wrapper


def swap_layer_input_fboverlap_forward_wrapper(fn):
    """Wrap FB-overlap forward functions to swap layer input when the layer is checkpointed."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, 'swap_manager'):
            return fn(self, *args, **kwargs)

        hidden_states = None
        if 'hidden_states' in kwargs:
            hidden_states = kwargs['hidden_states']
        elif len(args) > 0 and isinstance(args[0], torch.Tensor):
            hidden_states = args[0]

        if kwargs.get('checkpoint', False):
            if hidden_states is None:
                raise ValueError('swap-layer-input requires hidden_states as a tensor argument.')
            hidden_states.swap_this_tensor = True
            self.swap_manager.swap_out_tensors([hidden_states])
            result = fn(self, *args, **kwargs)
            self.swap_manager.wait_swap_out()
        else:
            result = fn(self, *args, **kwargs)

        return result

    return wrapper


def swap_layer_input_fboverlap_1f1b_wrapper(fn):
    """Wrap FB-overlap 1F1B forward functions to swap the current layer input and prefetch the
    backward layer's previous input, waiting for both before and after the layer runs.
    """

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, 'swap_manager'):
            return fn(self, *args, **kwargs)

        hidden_states = None
        if 'hidden_states' in kwargs:
            hidden_states = kwargs['hidden_states']
        elif len(args) > 0 and isinstance(args[0], torch.Tensor):
            hidden_states = args[0]

        backward_layer = None
        if 'bwd_layer_graph' in kwargs:
            backward_layer = kwargs['bwd_layer_graph'].layer
        elif len(args) > 3 and isinstance(args[3], LayerGraph):
            backward_layer = args[3].layer

        if hidden_states is None:
            raise ValueError('swap-layer-input requires hidden_states as a tensor argument.')
        if backward_layer is None or not hasattr(backward_layer, 'swap_manager'):
            raise ValueError('swap-layer-input requires a backward layer graph with a swap manager.')

        hidden_states.swap_this_tensor = True

        self.swap_manager.swap_out_tensors([hidden_states])
        backward_layer.swap_manager.swap_in_prev_layer()
        backward_layer.swap_manager.wait_swap_in()

        result = fn(self, *args, **kwargs)

        self.swap_manager.wait_swap_out()

        return result

    return wrapper


def swap_layer_input_fboverlap_backward_wrapper(fn):
    """Wrap FB-overlap transformer layer backward to prefetch and wait for the layer input swap-in."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        self = args[1].layer
        if not hasattr(self, 'swap_manager'):
            return fn(*args, **kwargs)

        self.swap_manager.swap_in_prev_layer()
        self.swap_manager.wait_swap_in()
        result = fn(*args, **kwargs)
        return result

    return wrapper
