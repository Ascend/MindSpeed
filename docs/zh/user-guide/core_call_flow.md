# MindSpeed Core 核心调用流程

本文以 MindSpeed 的 GPT 预训练为例，介绍 MindSpeed 的核心调用流程及 Feature 管理机制，重点说明特性注册、参数解析与校验、补丁应用以及特性在训练过程中生效的原理。

## 1. 从启动脚本到训练步

训练脚本通过 `torchrun` 为各 rank 启动 Python 进程。在 [`pretrain_gpt.py`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.1/pretrain_gpt.py) 中，按 [README](../../../README.md) 将 `import mindspeed.megatron_adaptor` 放在 `import torch` 之后、导入 Megatron 训练组件之前。适配器在当前进程中安装补丁，后续模型构建和训练仍从 Megatron 的调用入口进入。图中以常规 CLI 预训练为例。

**图 1**  Feature 机制框架图

```mermaid
flowchart TB
    CLI["训练入口 · torchrun / pretrain_gpt.py<br/>import mindspeed.megatron_adaptor"]
    subgraph Core["MindSpeed Core"]
        direction TB
        CATALOG["Feature 实例<br/>并行 DualPipeV · 内存 SwapAttention<br/>通信 Async Log Allreduce · 计算 FusedRoPE"]
        FEATURE["MindSpeedFeaturesManager<br/>清单 · 参数注册与校验 · 两轮补丁调度"]
        PATCH["MindSpeedPatchesManager<br/>按 Python 路径登记并安装 Patch"]
        IMPL["mindspeed.core<br/>调度、通信、优化器和算子实现"]
        CATALOG -->|"装入实例"| FEATURE -->|"分发补丁钩子"| PATCH
    end
    ENGINE["Megatron-LM<br/>参数解析、模型构建及 train_step"]
    RUNTIME["PyTorch / torch_npu · CANN · 昇腾硬件"]

    CLI --> Core
    CLI -.->|"进入训练"| ENGINE
    PATCH -->|"修改模块与类的绑定"| ENGINE
    ENGINE -.->|"运行时调用绑定后的实现"| IMPL
    IMPL -.->|"算子与通信"| RUNTIME

    classDef entry fill:#eef2f6,stroke:#7d92a5,color:#142a40
    classDef ms fill:#b9e4f4,stroke:#4885a1,color:#142a40
    classDef upstream fill:#c6d5fa,stroke:#617daa,color:#142a40
    classDef base fill:#d2f1ea,stroke:#50897f,color:#142a40
    classDef note fill:#fff4d7,stroke:#ad975c,color:#3c331a
    class CLI,RUNTIME entry
    class CATALOG,FEATURE,PATCH,IMPL ms
    class ENGINE upstream
    style Core fill:#f1f5f8,stroke:#99adbf
```

框架图展开了总体架构中 MindSpeed Core 的并行、内存、通信与计算四类能力。实线追踪 Feature 注册和安装补丁的路径，虚线追踪 Megatron 使用这些绑定进行训练的路径。 [MindSpeed 总体架构](../overview.md)

常规启动的两次 `apply_patches()` 都发生在导入阶段。初始化时首次执行校验钩子，正是因为前面已经把参数校验入口替换成包装函数。训练内核也在导入期完成绑定替换，直到训练调用该目标才真正执行替代实现。后续显式调用 `repatch(args)` 时才会按新参数再走两轮补丁流程。[适配器](../../../mindspeed/megatron_adaptor.py) · [Megatron 初始化](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.1/megatron/training/initialize.py) · [Megatron 训练主循环](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.1/megatron/training/training.py)

## 2. Feature 的组成与注册

**图 2**  Feature 类图与补丁归属

```mermaid
classDiagram
    direction TB
    class MindSpeedFeaturesManager {
        +FEATURES_LIST
        +set_features_list(features)
        +register_features_args(parser)
        +apply_features_pre_patches(args)
        +apply_features_patches(args)
        +pre_validate_features_args(args)
        +post_validate_features_args(args)
        +validate_features_args(args)
    }
    class MindSpeedFeature {
        +feature_name
        +optimization_level
        +default_patches
        +is_need_apply(args)
        +register_args(parser)
        +pre_register_patches(pm, args)
        +register_patches(pm, args)
        +pre_validate_args(args)
        +post_validate_args(args)
        +validate_args(args)
    }
    class AsyncLogAllreduceFeature {
        +register_args(parser)
        +register_patches(pm, args)
    }
    class VariableSequenceLengthFeature {
        -_var_seq_lengths
        +register_args(parser)
        +pre_validate_args(args)
        +post_validate_args(args)
        +register_patches(pm, args)
    }
    class MindSpeedPatchesManager {
        +patches_info
        +register_patch(target, new_func)
        +apply_patches()
        +remove_patches()
    }
    class Patch {
        +orig_func
        +patch_func
        +wrappers
        +final_patch_func
        +is_applied
        +apply_patch()
        +remove_patch()
    }
    MindSpeedFeaturesManager "1" o-- "0..*" MindSpeedFeature : FEATURES_LIST
    MindSpeedFeature <|-- AsyncLogAllreduceFeature
    MindSpeedFeature <|-- VariableSequenceLengthFeature
    MindSpeedFeaturesManager ..> MindSpeedPatchesManager : 传入并批量应用
    MindSpeedFeature ..> MindSpeedPatchesManager : 钩子登记补丁
    MindSpeedPatchesManager "1" *-- "0..*" Patch : 路径键 → 记录
    classDef ms fill:#d8f1fa,stroke:#4885a1,color:#142a40
    classDef base fill:#d2f1ea,stroke:#50897f,color:#142a40
    cssClass "MindSpeedFeature,AsyncLogAllreduceFeature,VariableSequenceLengthFeature" ms
    cssClass "MindSpeedFeaturesManager,MindSpeedPatchesManager,Patch" base
```

空心三角表示继承，空心菱形表示管理器维护的 Feature 实例列表，实心菱形表示补丁管理器持有的 Patch 记录。图中两个具体 Feature 分别示范训练步替换和参数校验钩子。

| 组成 | 职责 | 源码入口 |
| --- | --- | --- |
| 特性声明 | 构造时设置 `feature_name`、最低 `optimization_level` 和基础补丁标记，覆写该特性需要的钩子。 | [MindSpeedFeature](../../../mindspeed/features_manager/feature.py) |
| 特性实例及顺序 | `create_features_list()` 调用各个 `add_*_features()`，实例化各领域特性。模块底部的 `set_default_features_list()` 把结果装入 manager。 | [特性清单](../../../mindspeed/features_manager/__init__.py) |
| 生命周期编排 | 按列表顺序分发参数注册、两轮补丁注册和三轮特性校验。 | [MindSpeedFeaturesManager](../../../mindspeed/features_manager/features_manager.py) |
| 补丁执行 | `MindSpeedPatchesManager` 按目标路径维护 `Patch` 记录，统一应用替换或 wrapper。 | [patch_utils.py](../../../mindspeed/patch_utils.py) |
| 功能实现 | 在对应的 `mindspeed/core/` 模块中实现训练逻辑。Feature 挑选目标及触发条件，运行时按 Megatron 的调用签名接收数据。 | [异步日志归约实现](../../../mindspeed/core/data_parallel/async_log_allreduce.py) |

Feature 名称会小写化、去掉首尾空白并把连字符转换为下划线。以 `async-log-allreduce` 为例，CLI `--async-log-allreduce` 设置 `args.async_log_allreduce`，默认 `is_need_apply(args)` 判断该字段的真值及 `feature.optimization_level <= args.optimization_level`。等级 0 使 `default_patches` 为真，默认参加补丁注册。`--optimization-level` 在 `RequirementsBasicFeature` 中注册，合法值为 `0/1/2`，默认为 `2`。有复合场景的特性可覆写 `is_need_apply`，例如 `CkptAccelerationFeature` 即使定义为 0 级也会检查自身开关。[Feature 基类](../../../mindspeed/features_manager/feature.py) · [RequirementsBasicFeature](../../../mindspeed/features_manager/megatron_basic/requirements_basic.py) · [CkptAccelerationFeature](../../../mindspeed/features_manager/ckpt_acceleration/ckpt_acceleration.py)

用于运行的列表是 `MindSpeedFeaturesManager.FEATURES_LIST`。应将新特性实例放进 `create_features_list()` 调用的对应分组。仅在模块里定义类，或只修改同文件中单独声明的 `FEATURES_LIST`，都无法接入这条默认初始化链路。[特性清单](../../../mindspeed/features_manager/__init__.py)

## 3. 导入阶段的 prepatch 与 patch

**图 3**  Feature 初始化与补丁应用流程图

```mermaid
flowchart TD
    ENTRY["导入 mindspeed.megatron_adaptor"]
    LIST["create_features_list()<br/>set_default_features_list() 装入默认列表"]
    ARGS["get_mindspeed_args()<br/>全列表 register_args → parse_known_args → 启动 Namespace"]
    PRE["prepatch 遍历全列表<br/>is_need_apply(args) 为真 → pre_register_patches"]
    APRE["MindSpeedPatchesManager.apply_patches()<br/>统一安装依赖兼容、占位等预补丁"]
    NORMAL["patch 再遍历全列表<br/>is_need_apply(args) 为真 → register_patches"]
    APPLY_NORMAL["MindSpeedPatchesManager.apply_patches()<br/>安装训练参数 wrapper 和特性实现"]
    DONE["导入结束<br/>pretrain → initialize_megatron → 训练参数解析和校验"]

    ENTRY --> LIST -->|"模块末尾调用 patch_features()"| ARGS
    ARGS --> PRE -->|"本轮登记完毕"| APRE --> NORMAL -->|"本轮登记完毕"| APPLY_NORMAL --> DONE
    PRE -.-> RULE["默认使能条件<br/>等级 0，或等级达标且特性字段为真<br/>条件不满足时本轮跳过该实例"]
    NORMAL -.-> RULE

    classDef ms fill:#b9e4f4,stroke:#4885a1,color:#142a40
    classDef upstream fill:#c6d5fa,stroke:#617daa,color:#142a40
    classDef base fill:#d2f1ea,stroke:#50897f,color:#142a40
    classDef cond fill:#fff4d7,stroke:#ad975c,color:#3c331a
    classDef neutral fill:#f1f4f8,stroke:#8b9dae,color:#142a40
    class ENTRY,LIST,ARGS,PRE,APRE,NORMAL,APPLY_NORMAL ms
    class DONE upstream
    class RULE cond
```

管理器先解析启动 Namespace，再分两轮处理全列表。每一轮先完成各 Feature 的注册，然后统一安装本轮登记的补丁。

1. **适配器启动。** 导入过程中先加载并装入默认 Feature 列表。适配器模块末尾调用由 `AutoExecuteFunction` 装饰的 `patch_features()`，`_IS_FEATURES_PATCHED` 保证常规入口在同一进程只进入一次。入口设置日志，获取补丁选择参数，并在补丁前处理 JIT 构建锁目录。[适配器](../../../mindspeed/megatron_adaptor.py) · [AutoExecuteFunction](../../../mindspeed/deprecate.py)
2. **先读启动参数。** `get_mindspeed_args()` 用独立的 `ArgumentParser` 执行所有 Feature 的 `register_args(parser)`，调用 `parse_known_args()`，再从剩余 token 提取字段。此时已注册选项获得声明的类型和默认值，剩余字段可能是布尔值、字符串或字符串列表，例如未注册的数字选项可能仍是字符串。默认调用结果缓存在 `_MINDSPEED_ARGS`。[参数读取](../../../mindspeed/args_utils.py)
3. **prepatch。** `apply_features_pre_patches()` 按列表顺序，对通过 `is_need_apply` 的特性调用 `pre_register_patches(pm, args)`，再统一 `pm.apply_patches()`。例如 `RequirementsBasicFeature` 先注册 `transformer_engine.pytorch.LayerNorm`、Apex 相关接口以及必要的虚拟模块，使常规补丁阶段导入依赖这些符号的 Megatron 模块时能解析目标。[Feature manager](../../../mindspeed/features_manager/features_manager.py) · [依赖适配](../../../mindspeed/features_manager/megatron_basic/requirements_basic.py)
4. **patch。** `apply_features_patches()` 再遍历一次，调用 `register_patches(pm, args)` 并集中 `pm.apply_patches()`。例如 0 级 `MegatronBasicFeature` 注册 `TransformerConfig` 的构造及 `__post_init__` 包装，并在有 `megatron.training` 时注册 `parse_args`、`validate_args`、`validate_yaml` 等包装。算子、通信、优化器和训练步等特性也在这一轮登记各自目标。[MegatronBasicFeature](../../../mindspeed/features_manager/megatron_basic/megatron_basic.py)

每轮的注册函数只登记 Patch，等同轮的 `apply_patches()` 才修改 Python 绑定。prepatch 表示本轮常规补丁前的准备阶段。具体的预补丁也可以解析并导入 Megatron 目标，例如开启 `CkptAccelerationFeature` 时会预先包装 `megatron.core.dist_checkpointing.save`，因此编写 prepatch 时仍需审视目标的传递导入。[Patch 管理](../../../mindspeed/patch_utils.py) · [Checkpoint 预补丁](../../../mindspeed/features_manager/ckpt_acceleration/ckpt_acceleration.py)

## 4. Patch 如何修改调用目标

- **按路径登记。** `register_patch(target, replacement, force_patch=False, create_dummy=False)` 的键是目标全路径。应用时 `Patch.parse_path()` 逐段解析模块，必要时定位类上的方法。首次生效时保存目标持有者和原对象，再把新对象写回该属性。
- **直接替换与包装。** 新实现的 `__name__` 以 `wrapper` 或 `decorator` 结尾时，Patch 将它作为接收旧实现的工厂。假设先注册 `a_wrapper`，再注册 `b_wrapper`，结果是 `b_wrapper(a_wrapper(base))`，调用时从 `b_wrapper` 进入。`base` 采用已登记的直接替换，或首次捕获的原实现。同一目标重复登记直接替换默认报错，`force_patch=True` 允许覆盖直接替换槽，已登记的 wrapper 仍参与组合。
- **已导入引用。** `apply_patch()` 写回目标后会扫描 `sys.modules`，把同名且对象身份等于修改前当前绑定的模块级引用同步替换。例如 `initialize.py` 已经执行 `from megatron.training.arguments import validate_args`，同名引用可随目标更新。换名导入、局部变量、已有闭包和缓存里的引用不在这类匹配范围内。
- **虚拟模块与占位函数。** `create_dummy=True` 允许在缺少模块路径时创建虚拟模块。`new_func=None` 注册一个调用即抛出 `RuntimeError` 的占位函数，常用于只要求依赖可以被导入的兼容路径。目标模块存在但缺少末尾属性时，代码也可能创建该属性。验证移植时应核对目标路径、对象和签名。
- **状态与撤销。** `Patch.is_applied` 跳过已安装且未被重新登记的记录。`remove_patches()` 尝试按最终绑定的对象身份恢复旧对象，并清除替换和 wrapper。注册表和首次捕获记录仍保留，已导入的依赖或构造完成的实例也有各自的生命周期。

[Patch、MindSpeedPatchesManager 实现](../../../mindspeed/patch_utils.py)

## 5. 初始化、两类校验入口与训练生效

**图 4**  训练参数与模型配置的校验时序图

```mermaid
sequenceDiagram
    participant Start as 调用方
    participant Wrap as MindSpeed 校验包装
    participant Fleet as MindSpeed Feature 列表
    participant Native as Megatron 原生逻辑

    rect rgb(235, 247, 252)
    Note over Start,Native: 入口 A · 训练参数 Namespace
    Start->>Wrap: initialize_megatron 调用校验
    Wrap->>Fleet: 遍历 pre_validate_args(args)
    Wrap->>Native: validate_args / validate_yaml
    Native-->>Wrap: 返回校验后的 args
    Wrap->>Fleet: 遍历 post_validate_args(args)
    Wrap->>Fleet: 遍历 Feature.validate_args(args)
    Wrap-->>Start: 打印并返回最终 args
    Start->>Start: set_global_variables(args)
    end
    rect rgb(239, 242, 252)
    Note over Start,Native: 入口 B · TransformerConfig 实例
    Start->>Wrap: 模型构建触发 __post_init__()
    Wrap->>Fleet: 遍历 pre_validate_args(self)
    Wrap->>Native: 原生 TransformerConfig.__post_init__()
    Native-->>Wrap: 原生校验完成
    Wrap->>Fleet: 遍历 post_validate_args(self)
    Wrap->>Fleet: 遍历 Feature.validate_args(self)
    Wrap-->>Start: 配置初始化完成
    end
    Note over Wrap,Fleet: 各阶段分别遍历全部实例<br/>原生校验抛错时终止后续钩子
```

上半部分传入训练参数 Namespace，下半部分传入模型配置实例。两条链路都先执行全列表的前置钩子，再调用原生逻辑，最后执行全列表的后置钩子和最终校验。

### 5.1 训练参数 Namespace

`pretrain()` 调用 `initialize_megatron()`。普通 CLI 路径使用已经包装的 `parse_args()`。Megatron 先注册原生选项，`extra_args_provider_decorator` 先调用用户的 provider，再追加所有 Feature 的参数声明，最后由 Megatron 解析完整参数。使用 checkpoint 参数的路径会先回填参数，再进入 `validate_args` 或 YAML 的 `validate_yaml`。这份 Namespace 的类型、默认值和派生字段来自 Megatron 的训练解析流程。[解析与校验包装](../../../mindspeed/core/megatron_basic/arguments_basic.py) · [Megatron 参数解析](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.1/megatron/training/arguments.py) · [Megatron 初始化](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.1/megatron/training/initialize.py)

| 调用顺序 | 执行方 | 数据与职责 |
| --- | --- | --- |
| 1 | 全部 Feature 的 `pre_validate_args(args)` | 归一化输入，或保存并临时修改交给原生校验的字段。 |
| 2 | Megatron `validate_args(args, defaults)` 或 `validate_yaml` | 根据原生规则检查并推导训练参数。 |
| 3 | 全部 Feature 的 `post_validate_args(args)` | 恢复临时字段，或使用原生校验后的字段做处理。 |
| 4 | 全部 Feature 的 `validate_args(args)` | 在恢复与推导后的值上检查依赖、互斥及支持范围。 |
| 5 | MindSpeed 的校验 wrapper | 打印最终参数并返回。随后 Megatron 设置全局变量，初始化设备、分布式进程组和 RNG。 |

四个校验阶段按全列表分批执行。`is_need_apply` 用于补丁分发，Feature 校验钩子会遍历全列表，需要只在特性启用时检查的规则应由钩子自行判断。原生校验抛错时，后续 `post_validate_args` 与 `validate_args` 不会执行。pre/post 中的临时修改也应考虑原生校验基于临时值推导出的其他字段。[Feature manager](../../../mindspeed/features_manager/features_manager.py) · [校验 wrapper](../../../mindspeed/core/megatron_basic/arguments_basic.py)

例如 `VariableSequenceLengthFeature` 在 `pre_validate_args` 保存 `variable_seq_lengths`，无 MoE 专家时临时置为 `False`，在 `post_validate_args` 恢复。之后所有 Feature 的最终校验看到恢复后的字段。训练所需的 `p2p_communication._communicate` 和 `_communicate_shapes` 替换则已根据启动开关在导入阶段装入，流水线调度执行相应 P2P 调用时生效。[动态序列长度 Feature](../../../mindspeed/features_manager/pipeline_parallel/variable_seq_length.py) · [P2P 实现](../../../mindspeed/core/pipeline_parallel/variable_seq_length/adaptor.py)

### 5.2 模型配置 TransformerConfig

构建 GPT 时，`model_provider()` 从训练 args 构建 `TransformerConfig`（或所选派生配置）。`transformer_config_init_wrapper` 从 `get_full_args()` 取参数，与显式构造关键字合并，按构造签名筛选已知字段并补入额外字段。`get_full_args()` 优先读 Megatron 的全局训练参数，全局参数尚未初始化或训练模块不可导入时回退到启动参数。

`transformer_config_post_init_wrapper` 对配置对象 `self` 依次执行 **Feature pre → 原生 `__post_init__` → Feature post → Feature validate**。因此一次训练可以先检查 Namespace，再在构造配置时检查配置对象。新增钩子要考虑对象字段差异和多次配置构造。[MindSpeed 配置包装](../../../mindspeed/core/megatron_basic/arguments_basic.py) · [Megatron GPT 模型入口](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.1/pretrain_gpt.py)

### 5.3 训练步实例与 Async Log Allreduce

**图 5**  Async Log Allreduce 从开关到训练步的流程图

```mermaid
flowchart TD
    subgraph SETUP["导入时安装"]
        direction TB
        LIST["add_data_parallel_features()<br/>装入 AsyncLogAllreduceFeature"]
        GATE{"--async-log-allreduce 已开启<br/>且 optimization_level ≥ 2？"}
        PATCH["register_patches()<br/>登记 MindSpeed train_step 的直接替换"]
        APPLY["apply_patches()<br/>写回 megatron.training.training.train_step"]
        OFF["跳过此 Feature 的注册<br/>目标沿用其他适配后的绑定"]
        LIST --> GATE
        GATE -->|"是"| PATCH --> APPLY
        GATE -->|"否"| OFF
    end
    subgraph TRAIN["训练时调用"]
        direction TB
        CALL["Megatron train() 调用 train_step"]
        FB["进入 MindSpeed train_step<br/>执行流水线前向及反向调度"]
        HANDLE["前向 loss_func 发起日志 DP 异步 all-reduce<br/>把指标和 Work 交给训练步"]
        OPT["optimizer.step() → 成功时更新学习率"]
        LOG["流水线末级：等待 Work<br/>汇总并返回 loss 日志"]
        CALL --> FB --> HANDLE --> OPT --> LOG
    end
    APPLY --> TRAIN

    classDef ms fill:#b9e4f4,stroke:#4885a1,color:#142a40
    classDef upstream fill:#c6d5fa,stroke:#617daa,color:#142a40
    classDef base fill:#d2f1ea,stroke:#50897f,color:#142a40
    classDef cond fill:#fff4d7,stroke:#ad975c,color:#3c331a
    classDef neutral fill:#f1f4f8,stroke:#8b9dae,color:#142a40
    class LIST,PATCH,APPLY,FB,HANDLE,OPT,LOG ms
    class GATE cond
    class OFF neutral
    class CALL upstream
    style SETUP fill:#f1f7fb,stroke:#95aabd
    style TRAIN fill:#f2f4fa,stroke:#98a9c5
```

训练进入替代的 `train_step` 后，前向的 loss 回调发起异步归约。流水线末级在优化器更新后等待句柄并汇总日志。

1. `add_data_parallel_features()` 装入 `AsyncLogAllreduceFeature()`。启动参数含 `--async-log-allreduce --optimization-level 2` 时，`register_patches()` 延迟导入 MindSpeed 的 `train_step`，登记目标 `megatron.training.training.train_step`。
2. 应用补丁后，Megatron 的 `train()` 调用该目标时进入 MindSpeed 的 `train_step`。它调用流水线前向/反向调度和 `optimizer.step()`，再在流水线末级汇总日志 loss。
3. 启用该特性时，loss 回调需要返回日志字典和异步 `torch.distributed.Work`。`loss_func` 发起 `all_reduce(..., async_op=True)`，MindSpeed 的 `get_async_reduced_loss_value()` 在取日志值时等待句柄完成。应按特性用法核对回调和训练步之间的返回值契约。

[Feature 实例](../../../mindspeed/features_manager/data_parallel/async_log_allreduce.py) · [训练步实现](../../../mindspeed/core/data_parallel/async_log_allreduce.py) · [启动参数和 loss 回调](../features/async-log-allreduce.md)

## 6. 接入新 Feature 与显式 repatch

1. 在 `mindspeed/features_manager/<领域>/` 建立 Feature 类，继承 `MindSpeedFeature`。若用默认使能规则，保证 `feature_name` 归一化后对应 argparse 的 `dest`。新增独立的优化功能应有明确的使能开关和默认值。
2. 实现 `register_args` 并把实例加入 `create_features_list()` 对应的 `add_*_features()`。用 `validate_args` 表达依赖或互斥。需要对接原生校验时，按实际调用顺序设计 `pre_validate_args` 和 `post_validate_args`。
3. 在对应的 `mindspeed/core/` 模块实现功能。按使用时机选择 `pre_register_patches` 或 `register_patches`，在钩子中延迟导入实现并通过传入的 `patch_manager` 登记。核对目标路径、调用签名、返回值及其他 Feature 是否操作同一目标。
4. 验证开启和关闭分支。排查时按“运行列表中有实例 → 启动 Namespace 的字段和等级正确 → 已执行相应注册 → 应用后目标绑定正确 → 实际训练调用命中目标”的顺序检查。若绑定正确但运行结果不同，再核对校验后的配置值、调用侧分支及返回值契约。

`repatch(overrides)` 用于调用方明确要求按一组新值重新安装补丁的场景。它移除当前 MindSpeed 补丁，通过 `get_full_args()` 取得现有 Namespace，将传入字典逐项写入，再按 prepatch、patch 的顺序安装。它直接修改所取到的对象，且不会触发训练参数解析、校验钩子或重建模型、优化器、通信组。若调用方需要这些步骤，必须在其自身初始化流程里按依赖顺序安排。[repatch 实现](../../../mindspeed/megatron_adaptor.py) · [特性开发指南](./feature_development.md) · [API 参考](./API.md)
