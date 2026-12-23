# Copyright 2025 Huawei Technologies Co., Ltd.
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

import queue

import torch
import torch_npu

from megatron.core.parallel_state import get_tensor_model_parallel_group, get_tensor_model_parallel_world_size
from mindspeed.args_utils import get_full_args as get_args


def gather(input_slice, stream):
    world_size = get_tensor_model_parallel_world_size()
    dim_size = list(input_slice.size())
    dim_size[0] = dim_size[0] * world_size

    all_gather_buffer = torch.empty(
        dim_size, dtype=input_slice.dtype, device=torch.cuda.current_device(), requires_grad=False
    )
    handle = None
    forward_event = torch.npu.Event()
    forward_event.record()
    with torch.no_grad():
        with torch_npu.npu.stream(stream):
            stream.wait_event(forward_event)
            handle = torch.distributed._all_gather_base(
                all_gather_buffer, input_slice, group=get_tensor_model_parallel_group(), async_op=True
            )

    # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
    # gather is scheduled before the input gradient computation
    return all_gather_buffer, handle


class WeightGradStore:
    cache = []
    te_expert_cache = []
    te_linear_cache = []
    weight_grad_queue = queue.Queue()
    store_grad_cache = []
    grad_store = []
    gather_stream = None
    is_decoupleBlock = False

    @classmethod
    def put(cls, total_input, grad_output, weight, sequence_parallel, in_row=False):
        cls.cache.append((total_input, grad_output, weight, sequence_parallel, in_row))

    @classmethod
    def put_te_expert(cls, experts, permuted_input, grad_output):
        """Queue dW and the graph-owned operands for this particular microbatch."""
        if not cls.is_decoupleBlock:
            raise RuntimeError('TE expert wgrad must be queued while FB-overlap decoupling is active.')
        if not hasattr(experts, 'backward_dw'):
            raise TypeError(f'TE FB-overlap experts must provide backward_dw(), got {type(experts)!r}.')
        # Capture tensors now: the same expert module may have several pending
        # microbatches when the schedule flushes and later consumes this queue.
        # Keep references, not copies: level0 restores the original FC1 input
        # storage before dW. A module attribute would overwrite older batches.
        cls.te_expert_cache.append((experts, permuted_input, grad_output))

    @classmethod
    def flush_chunk_grad(cls):
        cls.weight_grad_queue.put((cls.cache, cls.te_expert_cache, cls.te_linear_cache))
        cls.cache = []
        cls.te_expert_cache = []
        cls.te_linear_cache = []

    @classmethod
    def put_te_linear(cls, store):
        """Queue one actual attention wgrad, in autograd execution order."""
        if not cls.is_decoupleBlock:
            raise RuntimeError('TE attention wgrad must be queued inside FB decoupling.')
        cls.te_linear_cache.append(store)

    @classmethod
    def start_decouple(cls):
        cls.is_decoupleBlock = True

    @classmethod
    def end_decouple(cls):
        cls.is_decoupleBlock = False

    @classmethod
    def overlap_all_gather(cls):
        # used for grad_output all gather in RowParallel and input all gather in ColumnParallel.
        if len(cls.cache) > 0:
            [input_, grad_output_slice, weight, sequence_parallel, in_row] = cls.cache.pop(0)
            if not sequence_parallel:
                return (input_, grad_output_slice, weight, sequence_parallel, in_row), None
            if not in_row:
                total_input, handle = gather(input_, cls.gather_stream)
                grad_output = grad_output_slice
            else:
                grad_output, handle = gather(grad_output_slice, cls.gather_stream)
                total_input = input_
            return [total_input, grad_output, weight, sequence_parallel, in_row], handle
        else:
            raise Exception("All Gather empty queue.")  # pylint: disable=broad-exception-raised

    @classmethod
    def overlap_matmul(cls, grad_store_cache):
        total_input, grad_output, weight, sequence_parallel, in_row = grad_store_cache
        args = get_args()
        if hasattr(weight, 'gmm_weight'):
            ctx, inputs, group_list, group_list_type, weight_shape = total_input
            from mindspeed.core.transformer.moe.grouped_matmul_util import get_gmm_op_cls  # pylint: disable=cyclic-import

            gmm_cls = get_gmm_op_cls()
            if get_args().gemm_gradient_accumulation_fusion and not getattr(weight, 'is_hot_experts', False):
                gmm_cls.gmm_add_impl(inputs, grad_output, group_list, weight, weight_shape)
            else:
                if args.fp8 and args.use_gmm_fp8:
                    grad_weight = (gmm_cls.op_dw(ctx, inputs, grad_output, group_list, group_list_type))[0]
                else:
                    grad_weight = torch_npu.npu_grouped_matmul(
                        [inputs.t()],
                        [grad_output],
                        group_list=group_list,
                        split_item=3,
                        group_type=2,
                        group_list_type=group_list_type,
                    )[0]
                if not getattr(weight, 'is_hot_experts', False):
                    weight.main_grad.data.add_(grad_weight.view(-1, weight.shape[-1]))
            # dW is computed; release the activation/grad storage but keep the
            # tensor objects for any later graph references.
            inputs.untyped_storage().resize_(0)
            grad_output.untyped_storage().resize_(0)
            if getattr(weight, 'is_hot_experts', False):
                # Hot experts expose their local dW on weight.grad instead of
                # accumulating into main_grad, so balanced-MoE can reduce it.
                weight.grad = grad_weight.view(-1, weight.shape[-1])
        else:
            if len(grad_output.shape) > 2:
                grad_output = grad_output.contiguous()
                sb = grad_output.shape[0] * grad_output.shape[1]
                # Convert the tensor shapes to 2D for execution compatibility
                grad_output = grad_output.view(sb, grad_output.shape[2])
                total_input = total_input.view(sb, total_input.shape[2])
            if get_args().gradient_accumulation_fusion:
                import fused_weight_gradient_mlp_cuda

                if weight.main_grad.dtype == torch.float32:
                    fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(total_input, grad_output, weight.main_grad)
                elif weight.main_grad.dtype in (torch.float16, torch.bfloat16):
                    fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(total_input, grad_output, weight.main_grad)
                else:
                    raise RuntimeError("Unsupported gradient type for gradient accumulation fusion")
            else:
                grad_weight = grad_output.t().matmul(total_input)
                weight.main_grad.data.add_(grad_weight)
            total_input.untyped_storage().resize_(0)
            grad_output.untyped_storage().resize_(0)

    @classmethod
    def pop(cls, experts_only=False):
        if not cls.cache and not cls.te_expert_cache and (experts_only or not cls.te_linear_cache):
            return

        if experts_only:
            cache_mm, cache_gmm = [], []
            for cache in cls.cache:
                if hasattr(cache[2], 'gmm_weight'):
                    cache_gmm.append(cache)
                else:
                    cache_mm.append(cache)
            if len(cache_gmm) == 0:
                cls._pop_te_experts()
                return
            cls.cache = cache_gmm

        if len(cls.cache) == 0:
            cls._pop_te_experts()
            if not experts_only:
                cls._pop_te_linears()
            return

        if cls.gather_stream is None:
            cls.gather_stream = torch_npu.npu.Stream(device=torch.npu.current_device())

        (input_, grad_output_slice, weight, sequence_parallel, in_row), handle = cls.overlap_all_gather()
        if not sequence_parallel or get_args().moe_fb_overlap or get_args().schedules_method == "dualpipev":
            grad_output = grad_output_slice
        else:
            grad_output, handle = gather(grad_output_slice, cls.gather_stream)
        cls.store_grad_cache = (input_, grad_output, weight, sequence_parallel, in_row)
        # Software-pipeline the all-gathers: start the next gather before the
        # current dW GEMM and only wait for its handle when it becomes current.
        while len(cls.cache) > 0:
            if handle is not None:
                handle.wait()
            next_grad_cache, handle = cls.overlap_all_gather()
            cls.overlap_matmul(cls.store_grad_cache)
            cls.store_grad_cache = next_grad_cache
        if handle is not None:
            handle.wait()
        cls.overlap_matmul(cls.store_grad_cache)

        if experts_only:
            cls.cache = cache_mm

        cls.store_grad_cache = None
        cls._pop_te_experts()
        if not experts_only:
            cls._pop_te_linears()

    @classmethod
    def _pop_te_linears(cls):
        """Run after P2P launch, never at the earlier experts-only boundary."""
        while cls.te_linear_cache:
            cls.te_linear_cache.pop(0).backward_dw()

    @classmethod
    def _pop_te_experts(cls):
        """Execute TE delayed wgrad in the same FIFO order as expert graph backward."""
        # Match each TE task with its own graph aliases so cleanup cannot
        # release operands belonging to another pending microbatch.
        while cls.te_expert_cache:
            experts, permuted_input, grad_output = cls.te_expert_cache.pop(0)
            experts.backward_dw(permuted_input=permuted_input, grad_output=grad_output)

    @classmethod
    def pop_single(cls):
        if cls.weight_grad_queue.empty():
            return

        cache_list, te_expert_cache, te_linear_cache = cls.weight_grad_queue.get()
        assert len(cls.cache) == 0
        assert len(cls.te_expert_cache) == 0
        assert len(cls.te_linear_cache) == 0
        cls.cache = cache_list
        cls.te_expert_cache = te_expert_cache
        cls.te_linear_cache = te_linear_cache
        cls.pop()
