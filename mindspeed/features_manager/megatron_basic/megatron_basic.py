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

from mindspeed.features_manager.feature import MindSpeedFeature


class MegatronBasicFeature(MindSpeedFeature):
    """Apply baseline MindSpeed compatibility patches to Megatron Core and training.

    Always applied (optimization_level=0). Registers fused RMSNorm/SwiGLU flags and patches
    Megatron config, RNG, norm, optimizer, checkpoint, and argument handling for NPU;
    normalizes VPP size 1 and rejects unsupported deferred embedding wgrad.
    """

    def __init__(self):
        super().__init__('megatron-basic', optimization_level=0)

    def register_args(self, parser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument("--use-fused-rmsnorm", action='store_true', help="use fused RMSNorm kernel")
        group.add_argument("--use-fused-swiglu", action='store_true', help="use fused SwiGLU kernel")

    def validate_args(self, args):
        # Fix VPP when VPP_size=1 from megatron core_r0.14.0 (!3640).
        if (
            getattr(args, 'num_layers_per_virtual_pipeline_stage', None) is not None
            or getattr(args, 'num_virtual_stages_per_pipeline_rank', None) is not None
        ):
            if args.virtual_pipeline_model_parallel_size == 1 and not getattr(args, 'moe_fb_overlap', False):
                args.virtual_pipeline_model_parallel_size = None
                args.overlap_p2p_comm = False

        if (
            getattr(args, 'num_layers_per_virtual_pipeline_stage', None) is not None
            and getattr(args, 'pipeline_model_parallel_size', None) is not None
            and args.num_layers_per_virtual_pipeline_stage * args.pipeline_model_parallel_size == args.num_layers
        ):
            raise ValueError(
                'num_layers_per_virtual_pipeline_stage * pipeline_model_parallel_size == num_layers, '
                'please close --num-layers-per-virtual-pipeline-stage'
            )

        if getattr(args, 'defer_embedding_wgrad_compute', False):
            raise AssertionError(
                '--defer_embedding_wgrad_compute, although exclusive to TE scenarios, is not yet supported.'
            )

    def register_patches(self, patch_manager, args):
        import importlib.util

        only_mcore = importlib.util.find_spec("megatron.training") is None

        self.register_mcore_basic_patches(patch_manager, args)
        if not only_mcore:
            self.register_non_mcore_basic_patches(patch_manager, args)

    def register_mcore_basic_patches(self, pm, args):
        # configuration patches
        from mindspeed.core.megatron_basic.arguments_basic import (
            transformer_config_init_wrapper,
            transformer_config_post_init_wrapper,
            transformer_config_init_subclass,
        )

        pm.register_patch(
            "megatron.core.transformer.transformer_config.TransformerConfig.__init__", transformer_config_init_wrapper
        )
        pm.register_patch(
            "megatron.core.transformer.transformer_config.TransformerConfig.__init_subclass__",
            classmethod(transformer_config_init_subclass),
        )
        pm.register_patch(
            "megatron.core.transformer.transformer_config.TransformerConfig.__post_init__",
            transformer_config_post_init_wrapper,
        )
        pm.register_patch(
            "megatron.core.transformer.transformer_config.MLATransformerConfig.__init__",
            transformer_config_init_wrapper,
        )

        # initialization patches
        from mindspeed.core.megatron_basic.megatron_basic import _set_cuda_rng_state

        pm.register_patch('megatron.core.tensor_parallel.random._set_cuda_rng_state', _set_cuda_rng_state)

        # norm patches
        from mindspeed.core.megatron_basic.megatron_basic import PTNorm

        pm.register_patch('megatron.core.models.gpt.gpt_layer_specs.LNImpl', PTNorm)
        pm.register_patch('megatron.core.transformer.torch_norm.WrappedTorchNorm', PTNorm)
        pm.register_patch('megatron.core.transformer.transformer_block.LayerNormImpl', PTNorm)
        pm.register_patch('megatron.core.extensions.transformer_engine.TENorm', PTNorm)

        # fix duplicate all-gather
        from mindspeed.core.optimizer.fix_duplicate_allgather import start_param_sync
        from mindspeed.core.optimizer.fix_duplicate_allgather import step_with_ready_grads_distrib_opti_wrapper
        from mindspeed.core.optimizer.fix_duplicate_allgather import get_megatron_optimizer_wrapper

        pm.register_patch(
            'megatron.core.distributed.distributed_data_parallel.DistributedDataParallel.start_param_sync',
            start_param_sync,
        )
        pm.register_patch(
            'megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.step_with_ready_grads',
            step_with_ready_grads_distrib_opti_wrapper,
        )
        pm.register_patch('megatron.core.optimizer.get_megatron_optimizer', get_megatron_optimizer_wrapper)

        # Align the distributed optimizer checkpoint lookup with the optimizer's
        # actual shard order on Megatron core 0.12.1.
        from mindspeed.core.optimizer.distrib_optimizer import (
            distributed_optimizer_checkpoint_init_wrapper,
            restore_optimizer_parameter_state_wrapper,
        )

        pm.register_patch(
            'megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.__init__',
            distributed_optimizer_checkpoint_init_wrapper,
        )
        pm.register_patch(
            'megatron.core.optimizer.distrib_optimizer.DistributedOptimizer._set_main_param_and_optimizer_states',
            restore_optimizer_parameter_state_wrapper,
        )

        # Currently, it is not supported to Cast shard fp32 main params to fp8 model params
        from mindspeed.core.fp8_utils import quantize_param_shard

        pm.register_patch('megatron.core.fp8_utils.quantize_param_shard', quantize_param_shard)

        # fix count_zeros in ChainedOptimizer for core_r0.12.1.
        from mindspeed.core.megatron_basic.count_zero_fix import step

        pm.register_patch('megatron.core.optimizer.optimizer.ChainedOptimizer.step', step)

        # avoid async save
        from mindspeed.core.megatron_basic.megatron_basic import preload_tensors

        pm.register_patch(
            'megatron.core.dist_checkpointing.strategies.filesystem_async.FileSystemWriterAsync.preload_tensors',
            preload_tensors,
        )

        # avoid incorrect weight_decay override in resume task
        from mindspeed.core.megatron_basic.megatron_basic import dist_optim_load_state_dict
        from mindspeed.core.optimizer.distrib_optimizer import (
            load_parameter_state as distributed_optimizer_load_parameter_state,
        )
        from mindspeed.core.optimizer.optimizer import load_parameter_state as chained_optimizer_load_parameter_state

        pm.register_patch(
            'megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.load_state_dict', dist_optim_load_state_dict
        )
        pm.register_patch(
            'megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.load_parameter_state',
            distributed_optimizer_load_parameter_state,
        )
        pm.register_patch(
            'megatron.core.optimizer.optimizer.ChainedOptimizer.load_parameter_state',
            chained_optimizer_load_parameter_state,
        )

    def register_non_mcore_basic_patches(self, pm, args):
        # args parser patch
        from mindspeed.core.megatron_basic.arguments_basic import (
            parse_args_wrapper,
            validate_args_wrapper,
            print_args_wrapper,
        )

        pm.register_patch('megatron.training.arguments.parse_args', parse_args_wrapper)
        pm.register_patch('megatron.training.arguments.validate_args', validate_args_wrapper)
        pm.register_patch('megatron.training.arguments._print_args', print_args_wrapper)
        pm.register_patch('megatron.training.yaml_arguments.validate_yaml', validate_args_wrapper)
        pm.register_patch('megatron.training.yaml_arguments._print_args', print_args_wrapper)

        # initialization patches
        from mindspeed.core.megatron_basic.megatron_basic import _compile_dependencies, get_device_wrapper

        pm.register_patch('megatron.training.initialize._compile_dependencies', _compile_dependencies)
        pm.register_patch('megatron.training.dist_signal_handler.get_device', get_device_wrapper)

        from mindspeed.core.megatron_basic.megatron_basic import get_device_arch_version

        pm.register_patch('megatron.training.utils.get_device_arch_version', get_device_arch_version)
