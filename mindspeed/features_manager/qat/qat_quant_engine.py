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
import warnings


from mindspeed.features_manager.feature import MindSpeedFeature
from mindspeed.patch_utils import MindSpeedPatchesManager


class QATQuantEngineFeature(MindSpeedFeature):
    """Quantization-aware training (QAT) fake-quantized linear layers.

    Requires optimization_level >= 2. For the w4a16-mxfp4, w8a16-mxfp8 and w4a4-mxfp4 schemes, the
    optimized linear forward/backward patches are installed only when --gradient-accumulation-fusion,
    --async-tensor-model-parallel-allreduce or --sequence-parallel is enabled; otherwise a warning is
    emitted and the default linear is kept. The -moe-only schemes quantize MoE expert GEMMs in the MoE
    layer without patching the dense linear.
    """

    def __init__(self):
        super().__init__('qat-quant-engine', optimization_level=2)

    def register_args(self, parser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--qat-scheme',
            type=str,
            default=None,
            choices=[
                'w4a16-mxfp4',
                'w4a16-mxfp4-moe-only',
                'w8a16-mxfp8',
                'w8a16-mxfp8-moe-only',
                'w4a4-mxfp4',
                'w4a8-moe-only',
            ],
            help='QAT quantization scheme (default: None, QAT disabled). w4a16-mxfp4, w8a16-mxfp8 and '
            'w4a4-mxfp4 patch the optimized linear for dense modules; the -moe-only variants quantize MoE '
            'layers, and w4a8-moe-only is the only scheme that uses --qat-quant-block-size.',
        )
        group.add_argument(
            '--qat-quant-block-size',
            type=int,
            default=None,
            choices=[32, 128],
            help='QAT quantization block size; only effective when --qat-scheme=w4a8-moe-only (default: None)',
        )

    def register_patches(self, patch_manager: MindSpeedPatchesManager, args):
        scheme = getattr(args, 'qat_scheme', None)
        if scheme == "w4a8-moe-only":
            if getattr(args, "gemm_gradient_accumulation_fusion", False):
                warnings.warn("gemm_gradient_accumulation_fusion is forced to False under 'w4a8-moe-only' scheme.")
        if scheme != "w4a8-moe-only":
            if getattr(args, 'qat_quant_block_size', None) is not None:
                warnings.warn(
                    f"--qat-quant-block-size is only effective when --qat-scheme='w4a8-moe-only', "
                    f"but current scheme is '{scheme}'. The parameter will be ignored."
                )
        if scheme in ["w4a16-mxfp4", "w8a16-mxfp8", 'w4a4-mxfp4']:
            use_optimized_linear = (
                getattr(args, "gradient_accumulation_fusion", False)
                or getattr(args, "async_tensor_model_parallel_allreduce", False)
                or getattr(args, "sequence_parallel", False)
            )
            if not use_optimized_linear:
                warnings.warn(
                    f"{scheme} quantization requires at least one of the following optimizations "
                    f"to be enabled to use the optimized linear layer: "
                    f"--gradient-accumulation-fusion, --async-tensor-model-parallel-allreduce, "
                    f"--sequence-parallel. "
                )
            else:
                if scheme == "w4a16-mxfp4":
                    from mindspeed.core.qat.layers import (
                        linear_with_grad_accumulation_and_async_w4a16_forward as forward_func,
                    )
                    from mindspeed.core.qat.layers import (
                        linear_with_grad_accumulation_and_async_w4a16_backward as backward_func,
                    )
                elif scheme == "w8a16-mxfp8":
                    from mindspeed.core.qat.layers import (
                        linear_with_grad_accumulation_and_async_w8a16_forward as forward_func,
                    )
                    from mindspeed.core.qat.layers import (
                        linear_with_grad_accumulation_and_async_w8a16_backward as backward_func,
                    )
                elif scheme == "w4a4-mxfp4":
                    from mindspeed.core.qat.layers import (
                        linear_with_grad_accumulation_and_async_w4a4_forward as forward_func,
                    )
                    from mindspeed.core.qat.layers import (
                        linear_with_grad_accumulation_and_async_w4a4_backward as backward_func,
                    )
                else:
                    return
                patch_manager.register_patch(
                    'megatron.core.tensor_parallel.layers.LinearWithGradAccumulationAndAsyncCommunication.forward',
                    forward_func,
                )
                patch_manager.register_patch(
                    'megatron.core.tensor_parallel.layers.LinearWithGradAccumulationAndAsyncCommunication.backward',
                    backward_func,
                )
