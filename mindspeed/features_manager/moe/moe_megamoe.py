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


import warnings
from argparse import ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature


class MoEMegaMoeFeature(MindSpeedFeature):
    '''
    MoE Layer MegaMoe BF16 fused operator spec.
    bf16_mega_moe(y, w1, w2, buffer) is a trainable fused MoE operator (deep_ep_experimental.megamoe):
    it runs dispatch + GMM1 + SwiGLU + GMM2 + combine and writes y in place; its backward is a
    fused operator-side kernel. EP communication uses SHMEM symmetric memory. Dropless only.
    '''

    def __init__(self):
        super().__init__('moe-megamoe', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--moe-megamoe',
            action='store_true',
            default=False,
            help='[expert] Use the MegaMoe BF16 fused kernel (deep_ep_experimental, fwd+bwd) '
            'for moe layer. dropless only, EP>1, ETP=1 (TP allowed with SP).',
        )
        group.add_argument(
            '--moe-megamoe-gmm1-save',
            choices=['bf16', 'none'],
            default=None,
            help='[expert] What the operator persists for the backward GMM1 input. '
            '"bf16" (default): gate/up are persisted (~500-600 MB device memory per layer). '
            '"none": nothing is persisted, the kernel recomputes gate/up from the dispatch '
            'output in backward (one extra GMM1 on the AIC, no framework work, no '
            'communication).',
        )
        group.add_argument(
            '--moe-megamoe-recompute-dispatch',
            action='store_true',
            default=False,
            help='[expert] Drop the operator-forward dispatch output (packed tokens + '
            'packed topk weights, max_recv*K*2B/layer) and rebuild it in backward by '
            'replaying hidden->permute->EP a2a (framework-side recompute). '
            'Requires the operator package to provide SymmBuffer and bf16_mega_moe.',
        )

    def validate_args(self, args):
        # These two switches are read only inside the megamoe path, so giving one of them
        # alone would do nothing.
        if args.moe_megamoe_recompute_dispatch and not args.moe_megamoe:
            raise AssertionError(
                '`--moe-megamoe-recompute-dispatch` only support with `--moe-megamoe`: the switch '
                'is read only by the megamoe layer and session, so on its own it does nothing.'
            )
        if getattr(args, 'moe_megamoe_gmm1_save', None) is not None and not args.moe_megamoe:
            raise AssertionError(
                '`--moe-megamoe-gmm1-save` only support with `--moe-megamoe`: the switch is read '
                'only when the megamoe session is created, so on its own it does nothing.'
            )
        if not args.moe_megamoe:
            return

        # These features patch the MoE layer as well, and the patch manager refuses two
        # patches of the same function, so one of them would never run.
        for name, reason in (
            ('use_ascend_mc2', 'MC2 patches the MoE layer'),
            ('moe_alltoall_overlap_comm', 'the overlap-comm dispatcher patches the MoE layer'),
            ('moe_allgather_overlap_comm', 'the overlap-comm dispatcher patches the MoE layer'),
            ('moe_tp_extend_ep', 'tp-extend-ep patches the MoE layer'),
            ('moe_alltoall_mc2', 'MC2 patches the MoE layer'),
            ('moe_fb_overlap', 'fb-overlap patches MoELayer.forward'),
        ):
            if getattr(args, name, None):
                raise AssertionError(
                    f'`--moe-megamoe` cannot be combined with `--{name.replace("_", "-")}`: '
                    f'same MoE-layer patch as this feature. {reason}, and two patches of the '
                    f'same function cannot coexist.'
                )

        # These switches are read inside MoELayer.forward or in the expert weights, which this
        # feature replaces: the fused operator owns the dispatch, the experts and the activation,
        # so they are never executed. The run itself is fine, so warn instead of refusing.
        for name, reason in (
            ('moe_grouped_gemm', 'the expert compute is done by the fused operator'),
            ('moe_permutation_async_comm', 'the dispatch is done by the fused operator'),
            (
                'moe_shared_expert_overlap',
                'the shared-expert overlap needs a dispatcher, and the fused operator drives the dispatch itself',
            ),
            ('overlap_dispatch_backward_with_experts_wgrad', 'the expert backward is driven by the fused operator'),
            ('moe_single_grouped_weight', 'the expert weights are read as a plain BF16 gate|up pair'),
            ('moe_single_grouped_bias', 'the expert weights are read as a plain BF16 gate|up pair'),
            ('moe_mlp_glu_interleave_size', 'the expert weights are read as a plain BF16 gate|up pair'),
            ('glu_linear_offset', 'the activation is the fused operator SwiGLU'),
            ('activation_func_clamp_value', 'the activation is the fused operator SwiGLU'),
        ):
            if getattr(args, name, None):
                warnings.warn(
                    f'`--{name.replace("_", "-")}` has no effect with `--moe-megamoe`: {reason}. '
                    f'This run keeps the megamoe path; drop that option from the training script.'
                )
        if getattr(args, 'moe_latent_size', None):
            raise AssertionError(
                '`--moe-megamoe` cannot be combined with `--moe-latent-size`: the latent '
                'projection is not part of the fused-operator path, so the model built here would '
                'not match the configuration.'
            )

        # The delay-wgrad path reads an attribute megatron sets on its own MoE layer.
        if getattr(args, 'delay_wgrad_compute', False):
            raise AssertionError(
                '`--moe-megamoe` cannot be combined with `--delay-wgrad-compute`: incompatible '
                'interface. Its path reads the shared_experts_recompute attribute that megatron '
                'sets on its own MoE layer, and this feature replaces that layer.'
            )
        if args.moe_zero_memory != 'disable':
            raise AssertionError(
                '`--moe-megamoe` cannot be combined with `--moe-zero-memory`: it only '
                'supports `--moe-alltoall-overlap-comm` or `--moe-fb-overlap`, and both of '
                'them patch the MoE layer as well.'
            )

        from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear

        if TEColumnParallelGroupedLinear is None:
            raise AssertionError(
                '`--moe-megamoe` needs megatron\'s TE grouped experts, which require transformer-engine>=1.9.0.'
            )
        # transformer_impl picks the implementation the layers are built from: TE
        # ('transformer_engine'), MCore local ('local') or the inference stack
        # ('inference_optimized'). This feature replaces the MoE layer, so the MoE part of that
        # choice does not matter; the inference stack does, because the whole model is built for
        # inference while this feature is a training path.
        if getattr(args, 'transformer_impl', 'transformer_engine') == 'inference_optimized':
            raise AssertionError(
                '`--moe-megamoe` cannot be combined with `--transformer-impl '
                'inference_optimized`: that implementation builds the model as an inference '
                'stack, while this feature is a training path (the fused operator provides the '
                'backward).'
            )
        if args.moe_token_dispatcher_type != 'alltoall':  # nosec B105
            raise AssertionError(
                '`--moe-megamoe` supports only `--moe-token-dispatcher-type alltoall` (dropless EP): '
                'the fused operator drives the dispatch itself, so another dispatcher would be '
                'bypassed.'
            )
        # The fused operator drives the dispatch over SHMEM; with tensor parallelism it
        # fails on device, so only TP=1 is supported.
        if args.tensor_model_parallel_size > 1:
            raise AssertionError(
                '`--moe-megamoe` only support with `--tensor-model-parallel-size 1`: with '
                'tensor parallelism the fused operator\'s SHMEM dispatch fails on device.'
            )
        if args.expert_tensor_parallel_size != 1:
            raise AssertionError(
                '`--moe-megamoe` only support with ETP=1: it stacks the per-expert weights itself, '
                'so they must not be TP-sharded.'
            )
        if args.moe_expert_capacity_factor is not None:
            raise AssertionError(
                '`--moe-megamoe` supports dropless only: with a capacity factor the dispatcher '
                'would drop tokens the operator never sees.'
            )
        # Selective MoE recompute is applied inside MoELayer.forward, which this feature
        # replaces; whole-layer recompute is applied above the layer and stays effective.
        selective_moe_recompute = 'moe' in (args.recompute_modules or [])
        if args.moe_layer_recompute or (args.recompute_granularity == 'selective' and selective_moe_recompute):
            warnings.warn(
                '`--moe-layer-recompute` / `--recompute-modules moe` have no effect with '
                '`--moe-megamoe`: the selective MoE recompute is applied inside '
                'MoELayer.forward, which this feature replaces. This run keeps the megamoe path; '
                'drop that option from the training script.'
            )
        if args.expert_model_parallel_size == 1:
            # Ours, not the operator's: its SymmBuffer validation only checks that the
            # experts divide EP and that a rank holds at most 32 local experts.
            raise AssertionError(
                '`--moe-megamoe` only support with `--expert-model-parallel-size` > 1: this path '
                'is only validated with EP>1.'
            )
        # The GMM shape envelope is enforced by the operator SymmBuffer validation at buffer
        # creation.

    def register_patches(self, patch_manager, args):
        from mindspeed.core.transformer.moe.moe_feature.adaptor import MindSpeedMegaMoeLayerAdaptor

        if args.moe_megamoe:
            patch_manager.register_patch(
                'megatron.core.transformer.moe.moe_layer.MoELayer', MindSpeedMegaMoeLayerAdaptor
            )
