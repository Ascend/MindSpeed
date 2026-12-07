# MindSpeed 项目目录结构

`core_r0.18.0` 分支通过 [megatron_adaptor.py](../../mindspeed/megatron_adaptor.py) 加载 MindSpeed 补丁。[features_manager/](../../mindspeed/features_manager/) 定义何时启用各项特性，[core/](../../mindspeed/core/) 包含并行训练与模型优化的实现。下图列出主要目录和文件，特性的使用条件见[特性总览](./features/feature_list.md)。

```plaintext
MindSpeed/
├── README.md                                     # 中文项目说明与安装入口
├── README_en.md                                  # 英文项目说明与安装入口
├── setup.py                                      # MindSpeed Python 包的构建与安装
├── requirements.txt                              # Python 依赖清单
├── docs/                                         # 中英文文档与架构图
│   ├── zh/                                       # 中文特性说明、算子接口和用户指南
│   │   ├── _menu.md                              # 文档导航目录
│   │   ├── features/                             # 并行训练和加速特性的使用说明
│   │   ├── ops/                                  # 算子接口、约束和示例
│   │   └── user-guide/                           # 安装、快速入门、模型迁移和性能调优
│   └── en/                                       # 英文特性说明、算子接口和用户指南
│       ├── _menu.md                              # 文档导航目录
│       ├── features/                             # 并行训练和加速特性的使用说明
│       ├── ops/                                  # 算子接口、约束和示例
│       └── user-guide/                           # 安装、快速入门、模型迁移和性能调优
├── mindspeed/                                    # MindSpeed Core 的 Python 包
│   ├── megatron_adaptor.py                       # 加载 MindSpeed 特性补丁，提供 patch_features 和 repatch 入口
│   ├── args_utils.py                             # 导出 MegatronAdaptor 的参数读写接口
│   ├── arguments.py                              # 扩展 Megatron 命令行参数及其校验规则
│   ├── yaml_arguments.py                         # 封装 YAML 配置到 TransformerConfig 的转换及参数打印
│   ├── patch_utils.py                            # 注册、应用和移除 MindSpeed 的补丁
│   ├── training.py                               # pretrain、train_step 和 EMA 更新
│   ├── checkpointing.py                          # 保存和加载检查点，处理 EMA 优化器状态
│   ├── deprecate.py                              # 弃用提示及异常处理
│   ├── log_config.py                             # 日志配置、主进程日志及单次告警
│   ├── utils.py                                  # 并行批次切分、序列索引和进程间广播
│   ├── auto_settings/                            # 用性能采样和代价模型搜索训练配置
│   │   ├── auto_settings.py                      # 组织采样、建模和配置搜索
│   │   ├── search_space.py                       # 候选配置的搜索空间
│   │   ├── config/                               # 模型、采样和搜索配置
│   │   ├── mindspeed_adaptor/                    # 启动和执行采样任务
│   │   ├── module/                               # 通信、算子和显存代价模型及搜索算法
│   │   ├── profile/                              # 采样入口与采样参数
│   │   └── utils/                                # 环境、文件、日志和显存工具
│   ├── core/                                     # 训练、并行和算子优化的实现
│   │   ├── context_parallel/                     # 上下文并行的批次切分、Ulysses 实现及 TENPU 适配
│   │   ├── data_parallel/                        # 分布式数据并行与异步日志归约
│   │   ├── datasets/                             # Megatron GPT 数据集适配
│   │   ├── dist_checkpointing/                   # 分布式检查点保存时的校验控制
│   │   ├── distributed/                          # 参数与梯度缓冲区、分片数据并行
│   │   │   └── custom_fsdp/                      # Megatron FSDP 缓冲区、AllGather 流与预取适配
│   │   ├── fp8_checkpoint.py                     # 激活重计算期间 FP8 状态的保存与恢复
│   │   ├── fp8_utils.py                          # 按 Megatron 的 FP8/FP4 配方构建低精度计算上下文
│   │   ├── fusions/                              # RoPE、归一化、SwiGLU 和 MoE 排列的融合实现
│   │   ├── hccl_buffer/                          # HCCL 缓冲区配置和自适应计算
│   │   ├── megatron_basic/                       # Megatron 参数、优化器和梯度统计等基础补丁
│   │   ├── memory/                               # 重计算、参数复用、激活压缩和换出
│   │   ├── mindspeed_parallel_group.py           # 并行通信组的描述与管理
│   │   ├── models/                               # GPT、LLaVA 和共享嵌入层适配
│   │   ├── moe/                                  # 根据路由掩码对 MoE token 进行排列
│   │   ├── multi_modal/                          # 多模态分布式训练的通信、进程组和调度
│   │   ├── optimizer/                            # 优化器实现及其在 Megatron 中的适配
│   │   │   ├── adamw.py                          # AdamW 更新
│   │   │   ├── distrib_optimizer.py              # Megatron 分布式优化器适配
│   │   │   ├── fused_ema_adamw/                  # 融合 EMA 更新的 AdamW
│   │   │   ├── muon/                             # Muon 优化器实现
│   │   │   └── virtual_optimizer/                # 虚拟优化器实现
│   │   ├── parallel_state.py                     # 模型并行组初始化及 HCCL 通信配置
│   │   ├── performance/                          # 流水线性能建模和调度搜索
│   │   ├── pipeline_parallel/                    # 流水线调度、DualPipeV 和点对点通信
│   │   ├── qat/                                  # W4A16、W8A16 伪量化和量化感知训练层
│   │   ├── qos/                                  # AI QoS 域配置与调度适配
│   │   ├── simple_parallel_cfg.py                # 数据、流水线、张量、上下文和专家并行维度配置
│   │   ├── singleton_meta.py                     # 并行组等对象复用的单例元类
│   │   ├── ssm/                                  # GatedDeltaNet、因果卷积和分块门控 Delta Rule 后端
│   │   ├── tensor_parallel/                      # 张量并行层、词表并行及计算通信重叠
│   │   ├── tensor_parallel_y_union_cp.py         # 张量并行 Y 维与上下文并行的联合通信组
│   │   ├── training.py                           # 训练循环、性能采样和训练日志的包装函数
│   │   ├── transformer/                          # 注意力、MLP、MoE 和 Transformer 层实现
│   │   │   ├── experimental_attention_variant/   # DeepSeek Sparse Attention 的层定义、索引与融合计算
│   │   │   └── moe/                              # 专家层、路由和 token 分发
│   │   ├── transformer_engine/                   # Megatron 与 TransformerEngineNPU 的低精度训练适配
│   │   │   └── step_recovery/                    # HiF8 训练步异常检测与恢复
│   │   ├── ttp/                                  # TTP 的故障检测、副本优化器状态和恢复
│   │   └── weight_grad_store.py                  # 缓存延后计算权重梯度所需的张量
│   ├── features_manager/                         # 注册特性、解析参数并按配置选择补丁
│   │   ├── __init__.py                           # 构建 MindSpeed 特性列表并追加到 MegatronAdaptor 的注册表
│   │   ├── feature.py                            # 基于 MegatronAdaptor 特性基类定义 MindSpeedFeature
│   │   ├── features_manager.py                   # 复用共享注册表，管理 MindSpeed 补丁的生命周期
│   │   ├── affinity/                             # 词表并行交叉熵的预测 logits 优化补丁
│   │   ├── ai_framework/                         # 框架选择参数及补丁入口
│   │   ├── auto_settings/                        # 自动配置搜索的参数与补丁
│   │   ├── ckpt_acceleration/                    # 检查点加速的特性定义
│   │   ├── compress/                             # 激活和优化器压缩的特性定义
│   │   ├── compress_dense/                       # MLP 稠密层压缩的特性定义
│   │   ├── context_parallel/                     # 上下文并行和 Ulysses 的配置与补丁
│   │   ├── custom_fsdp/                          # Megatron FSDP 的参数与补丁注册
│   │   ├── data_parallel/                        # 异步日志 AllReduce 的特性定义
│   │   ├── disable_gloo_group/                   # Gloo 进程组创建控制
│   │   ├── dist_train/                           # 多模态分布式训练的特性配置
│   │   ├── distributed/                          # 缓冲区对齐、分桶顺序和分片数据并行配置
│   │   ├── functional/                           # get_batch 配置缓存和 TFLOPS 统计的特性入口
│   │   ├── fusions/                              # RoPE、SwiGLU 和 MoE 排列融合的特性注册
│   │   ├── hccl_buffer/                          # HCCL 缓冲区大小及通信模式的配置入口
│   │   ├── llava/                                # LLaVA 多模态模型的补丁入口
│   │   ├── memory/                               # FP32 参数复用、激活换出与显存管理配置
│   │   ├── moe/                                  # 专家放置、分组矩阵乘和通信重叠等 MoE 特性
│   │   ├── npu_enhancement/                      # NPU 增强参数及 GatedDeltaNet 等模块的补丁
│   │   ├── optimizer/                            # Muon、融合 EMA AdamW、换出和虚拟优化器的配置
│   │   ├── pipeline_parallel/                    # 流水线调度、P2P 通信和空层的补丁
│   │   ├── qat/                                  # 量化感知训练的参数与补丁
│   │   ├── qos/                                  # AI QoS 特性入口
│   │   ├── recompute/                            # 激活函数、归一化及按流水线阶段重计算的配置
│   │   ├── tensor_parallel/                      # 张量并行和计算通信融合的特性配置
│   │   ├── tokenizer/                            # 分词器构建的特性注册
│   │   ├── transformer/                          # 注意力、Transformer 层及 DSA 的参数与补丁
│   │   ├── transformer_engine/                   # 低精度训练配方参数与补丁
│   │   └── ttp/                                  # TTP 故障恢复参数与补丁注册
│   ├── functional/                               # 训练指标相关功能
│   │   └── tflops_calculate/                     # 浮点运算量统计与训练日志适配
│   ├── model/                                    # ALiBi 掩码、空 Transformer 层和重计算判断
│   ├── op_builder/                               # NPU 自定义算子扩展的构建器
│   │   └── builder.py                            # 扩展编译与加载的公共基类
│   ├── ops/                                      # NPU 算子的 Python 接口、原生扩展和 Triton 内核
│   │   ├── dropout_add_layer_norm.py             # Dropout、残差加法和 LayerNorm 融合
│   │   ├── dropout_add_rms_norm.py               # Dropout、残差加法和 RMSNorm 融合
│   │   ├── ffn.py                                # 前馈网络算子接口
│   │   ├── fusion_attention_v2.py                # 融合注意力接口
│   │   ├── gmm.py                                # 分组矩阵乘及自动求导接口
│   │   ├── gmm_mxfp8.py                          # MXFP8 分组矩阵乘
│   │   ├── grouped_matmul.py                     # 分组矩阵乘接口
│   │   ├── npu_apply_fused_adamw_v2.py           # 融合 AdamW 更新接口
│   │   ├── npu_bmm_reduce_scatter_all_to_all.py  # 批量矩阵乘、ReduceScatter 和 AllToAll 融合
│   │   ├── npu_groupmatmul_add.py                # 分组矩阵乘及权重梯度累加
│   │   ├── npu_matmul_add.py                     # 矩阵乘法与原地累加
│   │   ├── npu_rotary_position_embedding.py      # 旋转位置编码接口
│   │   ├── npu_ring_attention_update.py          # Ring Attention 的分块结果更新
│   │   ├── npu_sparse_attn_shared_kv.py          # 共享 KV 的稀疏注意力算子
│   │   ├── csrc/                                 # CANN、ATB 扩展及显存分配器的原生源码
│   │   └── triton/                               # 分块 Delta Rule 等计算使用的 Triton 内核
│   └── tokenizer/                                # Megatron 分词器适配
│       ├── tokenizer.py                          # 包装分词器构建过程
│       └── build_tokenizer/                      # Hugging Face 分词器构建适配
├── ci/                                           # 持续集成测试入口
│   ├── access_control_test.py                    # 运行门禁测试并汇总结果
│   ├── run_ci_ut.sh                              # 单元测试环境准备和执行脚本
│   └── run_ci_st.sh                              # 系统测试环境准备和执行脚本
├── docker/                                       # 训练镜像构建脚本和使用文档
│   ├── Dockerfile                                # 训练镜像的构建定义
│   ├── build.sh                                  # 镜像构建入口
│   ├── OVERVIEW.zh.md                            # 中文镜像构建与使用说明
│   ├── OVERVIEW.md                               # 英文镜像构建与使用说明
│   └── support_tags.md                           # 镜像标签及对应 Dockerfile
├── tests_extend/                                 # 单元测试与系统测试
│   ├── unit_tests/                               # 特性、Megatron 适配、MindSpeed 模块和算子测试
│   └── system_tests/                             # 模型训练、并行策略、特性和恢复场景测试
└── tools/                                        # 训练数据预处理工具
    ├── preprocess_data.py                        # 预处理命令行入口
    └── data_handler.py                           # 数据集处理和分词逻辑
```
