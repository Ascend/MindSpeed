# MindSpeed Project Directory Structure

On the `core_r0.18.0` branch, [megatron_adaptor.py](../../mindspeed/megatron_adaptor.py) applies MindSpeed patches. The [features_manager/](../../mindspeed/features_manager/) package defines when each feature is enabled, and [core/](../../mindspeed/core/) contains parallel training and model optimizations. The tree lists the main directories and files. See the [feature overview](./features/feature_list.md) for usage and requirements.

```plaintext
MindSpeed/
├── README.md                                     # Project overview and installation instructions in Chinese
├── README_en.md                                  # Project overview and installation instructions in English
├── setup.py                                      # Python package build and installation
├── requirements.txt                              # Python dependencies
├── docs/                                         # Documentation and architecture diagrams
│   ├── zh/                                       # Feature guides, operator APIs and user guides in Chinese
│   │   ├── _menu.md                              # Documentation navigation
│   │   ├── features/                             # Parallel training and acceleration feature guides
│   │   ├── ops/                                  # Operator interfaces, constraints and examples
│   │   └── user-guide/                           # Installation, quick start, model migration and performance tuning
│   └── en/                                       # Feature guides, operator APIs and user guides in English
│       ├── _menu.md                              # Documentation navigation
│       ├── features/                             # Parallel training and acceleration feature guides
│       ├── ops/                                  # Operator interfaces, constraints and examples
│       └── user-guide/                           # Installation, quick start, model migration and performance tuning
├── mindspeed/                                    # MindSpeed Core Python package
│   ├── megatron_adaptor.py                       # Entry points for applying and reapplying MindSpeed feature patches
│   ├── args_utils.py                             # Argument accessors imported from MegatronAdaptor
│   ├── arguments.py                              # Megatron command-line argument extensions and validation
│   ├── yaml_arguments.py                         # Wrappers for TransformerConfig construction from YAML and argument printing
│   ├── patch_utils.py                            # Registration, application and removal of MindSpeed patches
│   ├── training.py                               # Pretraining, training steps and EMA updates
│   ├── checkpointing.py                          # Checkpoint saving and loading, including EMA optimizer state
│   ├── deprecate.py                              # Deprecation warnings and errors
│   ├── log_config.py                             # Logging configuration, rank-zero logging and one-time warnings
│   ├── utils.py                                  # Batch partitioning, sequence indices and broadcast helpers
│   ├── auto_settings/                            # Training configuration search using profiles and cost models
│   │   ├── auto_settings.py                      # Coordinates profiling, modeling and configuration search
│   │   ├── search_space.py                       # Search space for candidate configurations
│   │   ├── config/                               # Model, profiling and search configurations
│   │   ├── mindspeed_adaptor/                    # Runners and executors for profiling jobs
│   │   ├── module/                               # Communication, operator and memory cost models and search algorithms
│   │   ├── profile/                              # Profiling entry points and settings
│   │   └── utils/                                # Environment, file, logging and memory utilities
│   ├── core/                                     # Training, parallelism and operator optimization implementations
│   │   ├── context_parallel/                     # Context-parallel batch partitioning, Ulysses and TENPU integration
│   │   ├── data_parallel/                        # Distributed data parallelism and asynchronous log reduction
│   │   ├── datasets/                             # Megatron GPT dataset integration
│   │   ├── dist_checkpointing/                   # Controls integrity checks when saving distributed checkpoints
│   │   ├── distributed/                          # Parameter and gradient buffers and sharded data parallelism
│   │   │   └── custom_fsdp/                      # Megatron FSDP buffers, all-gather stream selection and prefetching
│   │   ├── fp8_checkpoint.py                     # FP8 state capture and restoration during activation recomputation
│   │   ├── fp8_utils.py                          # Builds low-precision contexts from Megatron FP8 and FP4 recipes
│   │   ├── fusions/                              # Fused RoPE, normalization, SwiGLU and MoE permutation
│   │   ├── hccl_buffer/                          # HCCL buffer configuration and adaptive sizing
│   │   ├── megatron_basic/                       # Base patches for Megatron arguments, optimizers and gradient statistics
│   │   ├── memory/                               # Recomputation, parameter reuse, activation compression and swapping
│   │   ├── mindspeed_parallel_group.py           # Parallel communication group management
│   │   ├── models/                               # GPT, LLaVA and shared embedding adaptations
│   │   ├── moe/                                  # MoE token permutation using routing masks
│   │   ├── multi_modal/                          # Communication, process groups and scheduling for multimodal training
│   │   ├── optimizer/                            # Optimizer implementations and their Megatron integration
│   │   │   ├── adamw.py                          # AdamW updates
│   │   │   ├── distrib_optimizer.py              # Megatron distributed optimizer adaptations
│   │   │   ├── fused_ema_adamw/                  # AdamW with fused EMA updates
│   │   │   ├── muon/                             # Muon optimizer implementation
│   │   │   └── virtual_optimizer/                # Virtual optimizer implementation
│   │   ├── parallel_state.py                     # Model-parallel group initialization and HCCL configuration
│   │   ├── performance/                          # Pipeline performance modeling and schedule search
│   │   ├── pipeline_parallel/                    # Pipeline schedules, DualPipeV and point-to-point communication
│   │   ├── qat/                                  # W4A16 and W8A16 fake quantization and quantization-aware training layers
│   │   ├── qos/                                  # AI QoS domain configuration and scheduling integration
│   │   ├── simple_parallel_cfg.py                # Configuration of data, pipeline, tensor, context and expert parallel dimensions
│   │   ├── singleton_meta.py                     # Singleton metaclass used by parallel groups
│   │   ├── ssm/                                  # GatedDeltaNet, causal convolution and chunked gated delta-rule backends
│   │   ├── tensor_parallel/                      # Tensor-parallel layers, vocabulary parallelism and compute/communication overlap
│   │   ├── tensor_parallel_y_union_cp.py         # Communication group combining the tensor-parallel Y dimension with context parallelism
│   │   ├── training.py                           # Wrappers for the training loop, profiling and training logs
│   │   ├── transformer/                          # Attention, MLP, MoE and Transformer-layer implementations
│   │   │   ├── experimental_attention_variant/   # DeepSeek Sparse Attention layer specifications, indexing and fused computation
│   │   │   └── moe/                              # Expert layers, routing and token dispatch
│   │   ├── transformer_engine/                   # Low-precision training integration between Megatron and TransformerEngineNPU
│   │   │   └── step_recovery/                    # Failure detection and step recovery for HiF8 training
│   │   ├── ttp/                                  # TTP failure detection, replicated optimizer state and recovery
│   │   └── weight_grad_store.py                  # Buffers tensors for deferred weight-gradient computation
│   ├── features_manager/                         # Feature registration, arguments and patch selection
│   │   ├── __init__.py                           # Builds the MindSpeed feature list and adds it to the MegatronAdaptor registry
│   │   ├── feature.py                            # Defines MindSpeedFeature on the MegatronAdaptor feature base
│   │   ├── features_manager.py                   # Manages the MindSpeed patch lifecycle using the shared feature registry
│   │   ├── affinity/                             # Predicted-logit optimization for vocabulary-parallel cross entropy
│   │   ├── ai_framework/                         # Framework selection and patch entry points
│   │   ├── auto_settings/                        # Arguments and patches for automatic configuration search
│   │   ├── ckpt_acceleration/                    # Checkpoint acceleration feature definition
│   │   ├── compress/                             # Feature definitions for activation and optimizer compression
│   │   ├── compress_dense/                       # Feature definition for dense MLP compression
│   │   ├── context_parallel/                     # Context-parallel and Ulysses configuration and patches
│   │   ├── custom_fsdp/                          # Megatron FSDP arguments and patch registration
│   │   ├── data_parallel/                        # Feature definition for asynchronous log all-reduce
│   │   ├── disable_gloo_group/                   # Controls Gloo process group creation
│   │   ├── dist_train/                           # Multimodal distributed training configuration
│   │   ├── distributed/                          # Buffer padding, bucket order and sharded data-parallel configuration
│   │   ├── functional/                           # Feature entries for get_batch configuration caching and TFLOPS reporting
│   │   ├── fusions/                              # Feature registration for RoPE, SwiGLU and MoE permutation fusion
│   │   ├── hccl_buffer/                          # Feature entries for HCCL buffer sizes and communication modes
│   │   ├── llava/                                # Patch entry point for LLaVA models
│   │   ├── memory/                               # Feature settings for FP32 parameter reuse, activation swapping and memory management
│   │   ├── moe/                                  # MoE features for expert placement, grouped matrix multiplication and communication overlap
│   │   ├── npu_enhancement/                      # NPU enhancement settings and patches for modules including GatedDeltaNet
│   │   ├── optimizer/                            # Configuration for Muon, fused EMA AdamW, optimizer swapping and virtual optimizers
│   │   ├── pipeline_parallel/                    # Patches for pipeline schedules, P2P communication and no-op layers
│   │   ├── qat/                                  # Quantization-aware training settings and patches
│   │   ├── qos/                                  # AI QoS feature entry point
│   │   ├── recompute/                            # Settings for activation, normalization and per-pipeline-stage recomputation
│   │   ├── tensor_parallel/                      # Feature settings for tensor parallelism and compute/communication fusion
│   │   ├── tokenizer/                            # Feature registration for tokenizer construction
│   │   ├── transformer/                          # Arguments and patches for attention, Transformer layers and DSA
│   │   ├── transformer_engine/                   # Arguments and patches for low-precision training recipes
│   │   └── ttp/                                  # TTP fault recovery arguments and patch registration
│   ├── functional/                               # Training metrics
│   │   └── tflops_calculate/                     # Floating-point operation counts and training-log integration
│   ├── model/                                    # ALiBi masks, no-op Transformer layers and recomputation decisions
│   ├── op_builder/                               # Builders for custom NPU operator extensions
│   │   └── builder.py                            # Base class for compiling and loading extensions
│   ├── ops/                                      # Python operator interfaces, native extensions and Triton kernels for NPUs
│   │   ├── dropout_add_layer_norm.py             # Fused dropout, residual addition and LayerNorm
│   │   ├── dropout_add_rms_norm.py               # Fused dropout, residual addition and RMSNorm
│   │   ├── ffn.py                                # Feed-forward network operator interface
│   │   ├── fusion_attention_v2.py                # Fused attention interface
│   │   ├── gmm.py                                # Grouped matrix multiplication and autograd interface
│   │   ├── gmm_mxfp8.py                          # MXFP8 grouped matrix multiplication
│   │   ├── grouped_matmul.py                     # Grouped matrix multiplication interface
│   │   ├── npu_apply_fused_adamw_v2.py           # Fused AdamW update interface
│   │   ├── npu_bmm_reduce_scatter_all_to_all.py  # Fused batched matrix multiplication, reduce-scatter and all-to-all
│   │   ├── npu_groupmatmul_add.py                # Grouped matrix multiplication with weight-gradient accumulation
│   │   ├── npu_matmul_add.py                     # Matrix multiplication with in-place accumulation
│   │   ├── npu_rotary_position_embedding.py      # Rotary position embedding interface
│   │   ├── npu_ring_attention_update.py          # Block result updates for Ring Attention
│   │   ├── npu_sparse_attn_shared_kv.py          # Sparse attention with shared keys and values
│   │   ├── csrc/                                 # Native sources for CANN and ATB extensions and memory allocators
│   │   └── triton/                               # Triton kernels used by the chunked delta rule and related operations
│   └── tokenizer/                                # Megatron tokenizer integration
│       ├── tokenizer.py                          # Wraps Megatron tokenizer construction
│       └── build_tokenizer/                      # Adapters for constructing Hugging Face tokenizers
├── ci/                                           # Continuous integration test entry points
│   ├── access_control_test.py                    # Test runner for CI gating
│   ├── run_ci_ut.sh                              # Unit test setup and execution
│   └── run_ci_st.sh                              # System test setup and execution
├── docker/                                       # Training image build scripts and usage guides
│   ├── Dockerfile                                # Build definition for the training image
│   ├── build.sh                                  # Image build script
│   ├── OVERVIEW.zh.md                            # Image build and usage guide in Chinese
│   ├── OVERVIEW.md                               # Image build and usage guide in English
│   └── support_tags.md                           # Image tags and corresponding Dockerfiles
├── tests_extend/                                 # Unit and system tests
│   ├── unit_tests/                               # Tests for features, Megatron integration, MindSpeed modules and operators
│   └── system_tests/                             # Model training, parallelism, feature and recovery scenarios
└── tools/                                        # Training data preprocessing tools
    ├── preprocess_data.py                        # Preprocessing command-line entry point
    └── data_handler.py                           # Dataset processing and tokenization
```
