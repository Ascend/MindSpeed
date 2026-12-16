# MindSpeed Core 核心调用流程

本文以 MindSpeed 的 GPT 预训练为例，介绍 MindSpeed 和 MegatronAdaptor（MA）的核心调用流程及 Feature 管理机制，重点说明特性注册、参数解析与校验、补丁应用以及特性在训练过程中生效的原理。

## 1. 从启动脚本到训练步

通过 `torchrun` 启动各 rank，在 [`pretrain_gpt.py`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/pretrain_gpt.py) 的 `import torch` 之后、Megatron 组件导入之前加入 `import megatron_adaptor`。[MA](https://gitcode.com/Ascend/MegatronAdaptor/tree/26.2.0_core_r0.18.0) 安装 NPU 基础适配，随后检测并导入 MindSpeed 扩展。TransformerEngineNPU 提供 TE API 的 NPU 后端，例如当 GPT 的层规格选择 TE 时，层内可进入 TENPU 所提供的算子。训练入口及训练循环由 Megatron-LM 驱动。[MindSpeed 安装与训练入口](../../../README.md) · [快速入门](./quickstart.md) · [GPT 层规格选择](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/gpt_builders.py)

**图 1**  Feature 机制框架图

```mermaid
flowchart TB
    CLI["训练入口 · torchrun / pretrain_gpt.py<br/>import megatron_adaptor"]
    subgraph MS["MindSpeed Core"]
        direction LR
        EXT["MindSpeed Feature<br/>并行 · 内存 · 通信 · 计算"]
        MSPM["MindSpeedPatchesManager<br/>独立的 MindSpeed 补丁记录"]
    end
    subgraph MA["MegatronAdaptor"]
        direction LR
        BASE["MA 内置 Feature<br/>设备、依赖和运行时适配"]
        MANAGER["FeaturesManager<br/>统一 Feature 列表及生命周期分发"]
        MAPM["MA PatchesManager<br/>独立的 MA 补丁记录"]
        BASE -->|"先装入基础实例"| MANAGER
        MANAGER -->|"分发 MA 补丁"| MAPM
    end
    ENGINE["Megatron-LM<br/>解析校验、模型构建及 train_step"]
    IMPL["运行时实现<br/>MA 基础实现 / mindspeed.core 加速实现"]
    OPS["TransformerEngineNPU · MindSpeed Ops<br/>按实际算子路径调用"]
    RUNTIME["PyTorch / torch_npu · CANN · 昇腾硬件"]

    CLI -->|"先启动 MA"| MA
    CLI -->|"再加载 MindSpeed"| MS
    EXT -->|"追加增强实例"| MANAGER
    MANAGER -->|"分发 MindSpeed 补丁"| MSPM
    MAPM -->|"先安装基础绑定"| ENGINE
    MSPM -->|"再叠加 MindSpeed 绑定"| ENGINE
    CLI -.->|"进入训练"| ENGINE
    ENGINE -.->|"运行时调用"| IMPL
    IMPL -.->|"按路径调用算子库"| OPS
    OPS --> RUNTIME

    classDef entry fill:#eef2f6,stroke:#7d92a5,color:#142a40
    classDef ms fill:#b9e4f4,stroke:#4885a1,color:#142a40
    classDef upstream fill:#c6d5fa,stroke:#617daa,color:#142a40
    classDef base fill:#d2f1ea,stroke:#50897f,color:#142a40
    classDef note fill:#fff4d7,stroke:#ad975c,color:#3c331a
    class CLI,RUNTIME entry
    class EXT,MSPM,IMPL,OPS ms
    class BASE,MANAGER,MAPM base
    class ENGINE upstream
    style MS fill:#eef8fc,stroke:#86b5c9
    style MA fill:#f0f8f5,stroke:#8aaea4
```

框架图展开了总体架构中的 Megatron 路线。MegatronAdaptor 持有统一 Feature 列表，MA 和 MindSpeed 分别登记、安装各自的补丁。虚线追踪 Megatron 调用当前绑定的运行时路径。 [MindSpeed 总体架构](../overview.md)

上述启动链路中，补丁在导入阶段安装，训练参数校验和训练步随后调用已装好的绑定。GPT 预训练脚本在调用 `pretrain()` 之前完成训练参数解析与校验，然后把 `PretrainConfigContainer` 传入 `pretrain()`。`initialize_megatron()` 此时已能读取全局训练参数。[GPT 主入口](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/pretrain_gpt.py) · [Megatron 初始化](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/megatron/training/initialize.py)

## 2. Feature 的组成与两层补丁归属

**图 2**  Feature 类图与补丁归属

```mermaid
classDiagram
    direction TB
    class FeaturesManager {
        <<MegatronAdaptor>>
        +FEATURES_LIST
        +add_feature(feature)
        +register_features_args(parser)
        +apply_features_pre_patches(args)
        +apply_features_patches(args)
        +pre_validate_features_args(args)
        +post_validate_features_args(args)
        +validate_features_args(args)
    }
    class MindSpeedFeaturesManager {
        +remove_patches()
    }
    class MAFeature["MA · MindSpeedFeature"] {
        +feature_name
        +optimization_level
        +default_patches
        +pre_patches_applied
        +patches_applied
        +patch_manager
        +is_need_apply(args)
        +register_args(parser)
        +pre_register_patches(pm, args)
        +register_patches(pm, args)
        +pre_validate_args(args)
        +post_validate_args(args)
        +validate_args(args)
    }
    class MSFeature["MindSpeed · MindSpeedFeature"] {
        +patch_manager
    }
    class AsyncLogAllreduceFeature {
        +register_args(parser)
        +register_patches(pm, args)
    }
    class PatchesManager {
        <<MegatronAdaptor>>
        +patches_info
        +register_patch(target, new_func)
        +apply_patches()
        +remove_patches()
    }
    class MindSpeedPatchesManager {
        +patches_info
        +register_patch(target, new_func)
        +apply_patches()
        +remove_patches()
    }
    class Patch {
        <<MegatronAdaptor>>
        +orig_func
        +orig_descriptor
        +patch_func
        +wrappers
        +is_applied
        +apply_patch()
        +remove_patch()
    }
    FeaturesManager <|-- MindSpeedFeaturesManager
    FeaturesManager "1" o-- "0..*" MAFeature : 统一实例列表
    MAFeature <|-- MSFeature
    MSFeature <|-- AsyncLogAllreduceFeature
    MAFeature ..> PatchesManager : 默认 patch_manager
    MSFeature ..> MindSpeedPatchesManager : 覆写 patch_manager
    MindSpeedFeaturesManager ..> MindSpeedPatchesManager : 移除 MindSpeed 层
    PatchesManager "1" *-- "0..*" Patch : MA 记录
    MindSpeedPatchesManager "1" *-- "0..*" Patch : MindSpeed 记录
    classDef ms fill:#d8f1fa,stroke:#4885a1,color:#142a40
    classDef base fill:#d2f1ea,stroke:#50897f,color:#142a40
    cssClass "MindSpeedFeaturesManager,MSFeature,AsyncLogAllreduceFeature,MindSpeedPatchesManager" ms
    cssClass "FeaturesManager,MAFeature,PatchesManager,Patch" base
```

空心三角表示继承，空心菱形表示管理器维护的统一 Feature 列表，实心菱形表示管理器持有的 Patch 记录。MA 基类与 MindSpeed 子类在源码中同名。两层补丁各自维护注册表，使用同一个 MA Patch 类型。

| 组成 | 职责 | 源码入口 |
| --- | --- | --- |
| 特性声明 | `MindSpeedFeature` 继承 MA 基类，使用其名称、优化等级、钩子和阶段状态，覆写 `patch_manager` 指向 MindSpeed 自己的管理器。 | [MindSpeed Feature 基类](../../../mindspeed/features_manager/feature.py) |
| 特性实例及顺序 | MA 构造基础 Feature 列表；MindSpeed 的 `create_features_list()` 通过 `add_*_features()` 组织扩展特性，并通过 `FeaturesManager.add_feature(...)` 追加实例。 | [MindSpeed 特性清单](../../../mindspeed/features_manager/__init__.py) |
| 生命周期编排 | MA 的 `FeaturesManager` 持有统一列表，分发参数、校验及补丁钩子。`MindSpeedFeaturesManager` 继承该编排并覆写补丁移除。 | [MindSpeed manager](../../../mindspeed/features_manager/features_manager.py) · [MA manager](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/features_manager/features_manager.py) |
| 补丁执行 | MA 的 `PatchesManager` 和 MindSpeed 的 `MindSpeedPatchesManager` 各持有一个 `patches_info`。二者使用 MA 的 `Patch` 类型。 | [MindSpeed Patch manager](../../../mindspeed/patch_utils.py) · [MA Patch 实现](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/patches/patch_manager.py) |
| 功能实现 | `mindspeed/core/` 承载 MindSpeed 的运行时实现。Feature 定义使能条件和需要介入的模块、类或方法。 | [训练步实现示例](../../../mindspeed/core/data_parallel/async_log_allreduce.py) |

MA 基类会规范化名称，例如 `async-log-allreduce` 对应 `args.async_log_allreduce`。默认 `is_need_apply(args)` 将 `args.optimization_level` 转为整数，缺失时使用 `2`，再检查特性等级及命名字段的真值。等级 0 设置 `default_patches=True`，默认参与补丁阶段。MindSpeed 的 `NpuEnhancementFeature` 正式注册 `--optimization-level` 并限定为 `0/1/2`，默认 `2`。需要复合条件的特性可覆写谓词，例如 `CkptAccelerationFeature` 自行要求开启 `ckpt_acceleration`。[MA Feature 基类](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/features_manager/mindspeed_feature.py) · [NpuEnhancementFeature](../../../mindspeed/features_manager/npu_enhancement/npu_enhancement.py) · [CkptAccelerationFeature](../../../mindspeed/features_manager/ckpt_acceleration/ckpt_acceleration.py)

## 3. 导入阶段的初始化、prepatch 和 patch

**图 3**  Feature 初始化与补丁应用流程图

```mermaid
flowchart TD
    ENTRY["导入 megatron_adaptor"]
    subgraph MA["MA 基础补丁"]
        direction TB
        A["装入 MA 默认清单 → get_mindspeed_args()"]
        B["pre_register_patches → MA apply_patches()"]
        C["register_patches → MA apply_patches()"]
        A --> B --> C
    end
    subgraph MS["MindSpeed 增量补丁"]
        direction TB
        D["set_default_features_list() → FeaturesManager.add_feature(...)<br/>追加实例并清除启动参数缓存"]
        E["MindSpeed patch_features() → get_mindspeed_args()<br/>按新清单重新注册参数、解析 CLI"]
        F["增量 prepatch<br/>检查 pre_patches_applied → 登记 → 按 manager 应用"]
        G["增量 patch<br/>检查 patches_applied → 登记 → 按 manager 应用"]
        D --> E --> F --> G
    end
    RULE["每轮先判断 is_need_apply(args)<br/>条件通过且本轮未处理才调用该 Feature 的钩子"]
    DONE["导入结束<br/>GPT 主入口 → parse_and_validate_args → pretrain"]

    ENTRY --> MA
    MA -->|"导入 MindSpeed"| MS
    RULE -.- F
    RULE -.- G
    G --> DONE

    classDef ms fill:#b9e4f4,stroke:#4885a1,color:#142a40
    classDef upstream fill:#c6d5fa,stroke:#617daa,color:#142a40
    classDef base fill:#d2f1ea,stroke:#50897f,color:#142a40
    classDef cond fill:#fff4d7,stroke:#ad975c,color:#3c331a
    classDef neutral fill:#f1f4f8,stroke:#8b9dae,color:#142a40
    class ENTRY neutral
    class A,B,C base
    class D,E,F,G ms
    class RULE cond
    class DONE upstream
    style MA fill:#f0f8f5,stroke:#8aaea4
    style MS fill:#eff7fb,stroke:#92b5c9
```

按图从上到下读两次启动。MA 先应用基础补丁，MindSpeed 追加实例后按新列表重读参数。两轮都按 Feature 的启用条件与本轮状态选择钩子，随后按补丁归属应用。

1. **MA 入口先启动。** `megatron_adaptor/__init__.py` 调用 MA 的 `patch_features()`，先用已有的 MA Feature 注册参数并解析启动 Namespace，再调用两轮补丁。第一轮对满足条件的 Feature 执行 `pre_register_patches` 并应用，第二轮执行 `register_patches` 并应用。例如 MA 的 `RequirementsBasicFeature` 在预补丁中登记 PyTorch 兼容项及 `fused_weight_gradient_mlp_cuda` 入口，`MegatronBasicFeature` 在常规补丁中接入 `TransformerConfig` 和训练参数包装。[MA 入口](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/__init__.py) · [MA 预补丁示例](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/features_manager/requirements/requirements.py) · [MA 基础 Feature](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/features_manager/megatron/megatron_basic.py)
2. **MindSpeed 导入并追加。** MA 检测到 MindSpeed 后导入 `mindspeed.megatron_adaptor`。导入 Feature 包会执行 `set_default_features_list()`，将 `create_features_list()` 的结果追加到统一列表，`add_feature` 同时使早期参数缓存失效。随后 MindSpeed 的 `patch_features()` 设置日志并取新的启动 Namespace，再处理 JIT 构建锁目录，进入增量补丁阶段。两个适配入口各有 `_IS_FEATURES_PATCHED`，分别约束自身的常规入口。[MindSpeed 适配器](../../../mindspeed/megatron_adaptor.py) · [MindSpeed Feature 入口](../../../mindspeed/features_manager/__init__.py) · [MA 参数读取](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/utils/args_utils.py)
3. **参数重新解析。** `get_mindspeed_args()` 由 MindSpeed 转发到 MA。MA 用当前统一列表重新注册参数并 `parse_known_args()`。未知 token 中合法的长选项可作为布尔值、字符串或列表提取。比如第一轮遇到的 MindSpeed 开关可能只作为未知项提取，第二轮它已进入 parser，能得到声明的类型和默认值。这个启动 Namespace 用于选择补丁，完整训练参数随后由 Megatron 解析。[MindSpeed 参数入口](../../../mindspeed/args_utils.py) · [MA 参数解析实现](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/utils/args_utils.py)
4. **增量应用。** 每轮扫统一列表，检查 `is_need_apply(args)` 及该 Feature 本轮的 `pre_patches_applied` 或 `patches_applied`。通过后把它自己的 `feature.patch_manager` 传给注册钩子，标记该轮已处理，收集合并后的 manager 并分别调用 `apply_patches()`。已应用过的 MA Feature 按阶段跳过，后追加且满足条件的 MindSpeed Feature 继续安装。MindSpeed 的 `NpuEnhancementFeature` 的 prepatch 是空操作，其常规补丁包含 Norm、GDN 和参数打印适配等。`CkptAccelerationFeature` 是一个仍然使用 MindSpeed prepatch 的例子。[MA manager](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/features_manager/features_manager.py) · [NPU 增强补丁](../../../mindspeed/features_manager/npu_enhancement/npu_enhancement.py) · [Checkpoint 预补丁](../../../mindspeed/features_manager/ckpt_acceleration/ckpt_acceleration.py)

prepatch 的“前”指相应适配阶段的常规补丁之前。MA 应用补丁时可能已导入 Megatron 的模块，MindSpeed 的增量 prepatch 因此不能把“Megatron 尚未导入”作为前提。需要影响原生模块首次导入行为的改动，要从 MA 入口实际解析目标的时机倒查。

## 4. Patch 如何安装、叠加与恢复

- **登记与应用。** `register_patch(target, replacement, force_patch=False, create_dummy=False)` 把目标全路径交给该层的注册表。`apply_patches()` 再解析模块或类属性，首次捕获目标持有者、当前对象以及原始方法描述符，并把组合后的对象写回目标。
- **同层组合。** `__name__` 以 `wrapper` 或 `decorator` 结尾的实现按注册顺序包装。先登记 `a_wrapper` 再登记 `b_wrapper`，得到 `b_wrapper(a_wrapper(base))`。`base` 可为该层直接替换或首次捕获对象。同一层内重复直接替换默认报错，`force_patch=True` 只更新该层的直接替换槽。`Patch.is_applied` 跳过未重新登记的已安装记录。
- **跨层组合。** MindSpeed 第一次应用时读到的目标可能已经是 MA 的 wrapper。MindSpeed 的 wrapper 若调用底层对象，调用会继续进入 MA 链，例如 `print_after_validate_wrapper → MA validate_args_wrapper → Megatron 原生校验`。如果 MindSpeed 对同一目标直接替换，运行时会从该替代实现进入，底层 MA wrapper 链不会自动执行。
- **引用同步。** `Patch` 同步更新已加载模块中名称一致、底层对象身份与修改前绑定一致的引用。它会处理 `staticmethod`、`classmethod` 的绑定形态，模块引用扫描读取模块字典并跳过 MA、MindSpeed 和 `torch.classes` 命名空间。局部变量、异名引用、已有闭包和对象缓存不在这类模块属性匹配内。
- **虚拟符号。** `create_dummy=True` 允许创建缺失的模块路径。`new_func=None` 表示以调用即报 `RuntimeError` 的占位函数作为替换。缺少末尾属性时，实际行为还取决于目标是模块还是类。开发时应先核对目标对象的实际路径和签名。
- **移除。** `MindSpeedFeaturesManager.remove_patches()` 只重置属于 `MindSpeedPatchesManager` 的 Feature 阶段状态并移除这一层，恢复时检查目标仍由当前补丁持有。对正常按 MA、MindSpeed 安装顺序叠加的目标，MindSpeed 恢复首次捕获的底层对象，即该处已有的 MA 实现。注册表与已捕获对象仍保留，MA 的阶段状态与补丁记录也继续保留。

[MindSpeed Patch manager](../../../mindspeed/patch_utils.py) · [MindSpeed 移除逻辑](../../../mindspeed/features_manager/features_manager.py) · [MA Patch 实现](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/patches/patch_manager.py)

## 5. 校验与训练生效

**图 4**  训练参数与模型配置的校验时序图

```mermaid
sequenceDiagram
    participant Start as 调用方
    participant Wrap as MA 校验包装
    participant Fleet as 统一 Feature 列表
    participant Native as Megatron 原生逻辑

    rect rgb(235, 247, 252)
    Note over Start,Native: 入口 A · 训练参数 Namespace
    Start->>Wrap: GPT 入口的 parse_and_validate_args
    Wrap->>Fleet: 遍历 pre_validate_args(args)
    Wrap->>Native: validate_args / validate_yaml
    Native-->>Wrap: 返回校验后的 args
    Wrap->>Fleet: 遍历 post_validate_args(args)
    Wrap->>Fleet: 遍历 Feature.validate_args(args)
    Wrap-->>Start: 返回 args · MindSpeed 外层打印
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

### 5.1 从完整训练参数到分布式初始化

GPT 的 `__main__` 调用 Megatron `parse_and_validate_args()`。MA 安装在 `parse_args` 上的 wrapper 通过 `extra_args_provider` 将统一列表接入原生解析。Megatron 首先声明原生参数，provider 再添加用户扩展选项，随后遍历 MA 和 MindSpeed Feature 的 `register_args`，最后由 Megatron 执行训练解析。按场景从 checkpoint 回填后，进入 `validate_args` 或 YAML 的 `validate_yaml`。[Megatron 参数入口](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/megatron/training/arguments.py) · [MA 参数包装](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/patches/megatron/arguments_basic.py)

| 调用顺序 | 执行方 | 数据与职责 |
| --- | --- | --- |
| 1 | MA manager 分发全部 `pre_validate_args(args)` | 在原生校验前做别名归一化，或保存、临时修改字段。 |
| 2 | Megatron `validate_args(args, defaults)` 或 `validate_yaml` | 执行原生规则并推导配置字段。 |
| 3 | MA manager 分发全部 `post_validate_args(args)` | 恢复暂存字段，或使用原生校验后的字段做处理。 |
| 4 | MA manager 分发全部 Feature 的 `validate_args(args)` | 在推导、恢复后的值上检查特性的依赖、互斥及支持范围。 |
| 5 | MindSpeed 外层参数包装及 Megatron | MindSpeed 输出校验后的参数。Megatron 设置全局变量，GPT 入口构建训练配置容器后交给 `pretrain()`。 |

各阶段分别遍历统一列表。Feature 启用条件及阶段标记只控制补丁分发。校验钩子如需仅检查启用场景，应自行判断。原生校验异常会直接向上传播，后续钩子不再运行。MindSpeed 的外层包装函数 `print_after_validate_wrapper` 负责入栈调用及最终打印，整个 Feature 校验链由 MA 的 wrapper 提供且只被分发一次。[MindSpeed 打印包装](../../../mindspeed/core/megatron_basic/arguments_basic.py) · [MA 校验分发](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/patches/megatron/arguments_basic.py)

例如 `ContextParallelFeature.pre_validate_args` 将旧 `--context-parallel-algo` 归一化为 `cp_comm_type`，把映射后的参数交给 Megatron。`VariableSequenceLengthFeature` 先保存 `variable_seq_lengths`，在无 MoE 专家时暂时置为 `False`，再在 `post_validate_args` 恢复。最终 `ContextParallelFeature.validate_args` 在 CP 大于 1 时检查后端能力及 EOD CP 的通信方式要求。[CP Feature](../../../mindspeed/features_manager/context_parallel/context_parallel_feature.py) · [动态序列长度 Feature](../../../mindspeed/features_manager/pipeline_parallel/variable_seq_length.py)

`pretrain()` 中的 `initialize_megatron()` 读取全局参数，按训练场景初始化设备、分布式进程组和 RNG。后续建立模型、优化器、数据迭代器，再进入 `train()`。[Megatron 初始化](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/megatron/training/initialize.py) · [Megatron 训练主循环](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/megatron/training/training.py)

### 5.2 模型配置的初始化和校验

GPT 预训练脚本通过模型 provider 调用 `gpt_builder`。未传入模型配置时，builder 使用现有参数构建 `TransformerConfig` 或选中的派生配置。MA 的构造包装从 `get_full_args()` 获取参数，与显式关键字合并，按构造签名区分已有参数和额外字段。`get_full_args()` 优先读取调用上下文中由 `set_full_args()` 设置的参数，其次读 Megatron 训练全局参数，最后回退到启动 Namespace。[GPT builder](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/gpt_builders.py) · [MA config 包装](https://gitcode.com/Ascend/MegatronAdaptor/blob/26.2.0_core_r0.18.0/megatron_adaptor/patches/megatron/transformer_config.py) · [MindSpeed 参数入口](../../../mindspeed/args_utils.py)

`TransformerConfig.__post_init__` 的 MA 包装也走 **Feature pre → 原生 `__post_init__` → Feature post → Feature validate**，此时传入的是配置对象 `self`。同一个 Feature 钩子可能先处理 Namespace，再处理多次构造的配置对象。例如 CP 兼容别名写入时，Namespace 中的 `cp_comm_type` 使用列表，配置对象中直接写入映射后的字符串。`PretrainConfigContainer` 是 GPT 入口传给 `pretrain()` 的训练配置容器，上述包装的目标则是模型的 `TransformerConfig`。[CP 字段归一化](../../../mindspeed/features_manager/context_parallel/context_parallel_feature.py) · [Megatron 配置转换](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.2/megatron/training/argument_utils.py)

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
        HANDLE["流水线末级：合并两元素指标<br/>启动 DP+CP 异步 all-reduce"]
        OPT["optimizer.step() → 常规路径调用 MA profile_step()"]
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

MindSpeed 训练步接收原生 loss 字典，在流水线末级启动异步归约，再进入优化器更新，最后等待归约完成并汇总日志。

1. `add_data_parallel_features()` 装入 `AsyncLogAllreduceFeature()`。启动参数含 `--async-log-allreduce --optimization-level 2` 时，MindSpeed 常规补丁登记并替换 `megatron.training.training.train_step`，`train()` 仍通过原目标名调用。
2. 替代实现接收训练循环传入的 `forward_backward_func` 和 `iteration`。前向/反向得到各 microbatch 的日志字典后，流水线末级调用 `start_async_loss_reductions()`。对包含分子和 token 数的两元素指标合并后，在包含 CP 的数据并行组发起异步 all-reduce。标量指标走本地 microbatch 平均。
3. 替代实现随后执行 `optimizer.step()`，在常规返回路径调用 MA 的 `profile_step()`，并在汇总指标时等待先前发起的句柄。开启 MA profiling 时，这个显式调用用于承接完整替换 `train_step` 后的采集窗口推进。日志回调继续返回 Megatron 的原生指标字典。

[Async Log Allreduce Feature](../../../mindspeed/features_manager/data_parallel/async_log_allreduce.py) · [训练步及异步归约实现](../../../mindspeed/core/data_parallel/async_log_allreduce.py) · [特性用法](../features/async-log-allreduce.md)

## 6. 接入新 Feature 与显式 repatch

1. 在 `mindspeed/features_manager/<领域>/` 添加继承 MindSpeed `MindSpeedFeature` 的类，设计名称、等级、args 字段及开关，并实现 `register_args`。已有原生参数时复用对应字段或扩展已有选项，避免向训练 parser 重复声明。
2. 把实例加入 `mindspeed/features_manager/__init__.py` 中由 `create_features_list()` 调用的对应 `add_*_features()`。`set_default_features_list()` 会追加至 MA 的统一列表。只改同文件中的独立 `FEATURES_LIST` 不会改变默认安装路径。
3. 按对象和时序设计校验钩子。涉及原生校验输入的转换放在 `pre_validate_args`，恢复临时值放在 `post_validate_args`，依赖和互斥通常放在最终 `validate_args`。如果需要覆盖 Megatron 或 MA 的函数，通过钩子收到的 `patch_manager` 登记；需要保留底层行为时选择 wrapper，直接替换时核对签名、返回值及 MA 功能是否需要显式承接。
4. 验证两种开关状态。沿 `FeaturesManager.FEATURES_LIST`、启动 args、`is_need_apply`、阶段状态、`MindSpeedPatchesManager.get_patch(target)` 和实际训练调用逐项追踪。阶段状态表示该轮注册钩子已执行，有条件的钩子可能没有为某个目标登记补丁，仍需查看最终绑定。

显式调用 `repatch(overrides)` 时，先移除 MindSpeed 层并重置其 Feature 阶段状态，再通过 `get_full_args()` 取得已有 Namespace，原地覆盖字典字段，并重新执行 prepatch、patch。`repatch` 本身不会重新解析 CLI、执行上述参数校验链或重建模型、优化器和进程组。常规初始化中，校验之后继续使用已经安装的补丁。[repatch 实现](../../../mindspeed/megatron_adaptor.py) · [特性开发指南](./feature_development.md) · [API 参考](./API.md)
