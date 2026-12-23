# 特性精度看护(Feature Precision Guarding)系统用例执行和添加说明

本文档介绍MindSpeed+Megatron特性的精度看护用例执行和构造

## 特性的精度看护用例执行

以llama模型的精度看护为例

### 0.环境搭建

参考MindSpeed环境安装相关内容

### 1.准备tokenizer和数据集

下载llama2模型的tokenizer

```shell
mkdir ./model_from_hf/llama-2-7b-hf/
cd ./model_from_hf/llama-2-7b-hf/
wget https://huggingface.co/daryl149/llama-2-7b-hf/resolve/main/tokenizer.json
wget https://huggingface.co/daryl149/llama-2-7b-hf/resolve/main/tokenizer.model
wget https://huggingface.co/daryl149/llama-2-7b-hf/resolve/main/tokenizer_config.json
cd ../../
```

下载llama2的数据集并且进行处理

```shell
# 下载数据
cd ./dataset
wget https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet
cd ..
# 处理数据   
mkdir ./dataset/llama-2-7b-hf/
python ./tools/preprocess_data.py \
    --input ./dataset/train-00000-of-00001-a09b74b3ef9c3b56.parquet \
    --tokenizer-name-or-path ./model_from_hf/llama-2-7b-hf/ \
    --output-prefix ./dataset/llama-2-7b-hf/alpaca \
    --workers 4 \
    --log-interval 1000 \
    --tokenizer-type PretrainedFromHF
```

### 2.准备初始参数

按TP1PP1准备一份参数，并保存在./ckpt_llama目录下（可以随机初始化，然后保存参数）

### 3.配置指定参数

结合训练脚本pretrain_fpg_llama.sh的配置，在fpg_llama_usecase.yaml里配置指定参数，如下所示：

```yaml
spec:
  data_path: /home/dataset/llama2/alpaca_text_document
  tokenizer_model: /home/dataset/model/llama-2-7b-hf/tokenizer.model
  mbs: 2 # MBS   micro-batch-size
  gbs: 16 # GBS  global-batch-size
  train_iters: 5000
```

### 4.配置基线参数和特性参数

参考fgp_llama_usecase.yaml配置，每个系统用例都包含pre_process和run和run步骤, 每个步骤可以配置多个处理实例，每个处理实例包含script_file和param两个配置；
**例如baseline的两个步骤**

- pre_process : 准备基线的初始化参数
- run : 执行脚本，获得loss基线

各特性的配置和baseline的配置规则一致，执行逻辑参见pretrain_gpt_fpg.py
**执行说明**

- 入口文件pretrain_gpt_fpg.py， python MindSpeed/tests_extend/system_tests/feature_precision_guarding/pretrain_gpt_fpg.py执行
- 日志存放在 ./{%YU_%m_%d}logs，日志文件命名规则：{feature_name}-{stage_name}-{stage_index}.log
- 执行完run实例后会自动和基线对比loss，并将结果写入按用例隔离的报告文件（`report-{用例yaml名}.jsonl`，位于当天的logs目录下，内容为逐行 JSON）

## 特性的精度看护用例添加

### 方式一： 用例配置文件中直接添加

举例说明：验证MC2+分布式优化器的精度
**分析**

- MC2需要设置参数--use-ascend-mc2，MC2依赖TP和序列并行 (SP基础脚本已配置)
- 分布式优化器需要添加额外参数 --use-distributed-optimizer
在fpg_llama_usecase.yaml的features下添加一条即可，如下所示：

```yaml
  - mc2_distributed-optim: 
      pre_process:
        - { script_file: llama_param_cvt.sh,
            param: {
              py_script_path: MindSpeed/tests_extend/system_tests/feature_precision_guarding/llama_param_cvt.py,
              input_model_dir: ./ckpt_llama,
              output_model_dir: ./ckpt_llama_tp2pp2,
              tp_size: 2,
              pp_size: 2,
              num_layers: 12,
              num_heads: 8,
              hidden_size: 512
            }
        }
      run:
        - { script_file: pretrain_fpg_llama.sh,
            param: { npu_per_node: 8,
                     tp_size: 2,
                     pp_size: 2,
                     load_ckpt_dir: ./ckpt_llama_tp2pp2,
                     extra_args: '"--use-distributed-optimizer"',
                     ascend_mc2: 1
            }
        }
```

其中num_per_node是每个节点用的卡数，必填
tp_size、pp_size必填，已验证TP1PP1的5kstep的loss和TP2PP2平均绝对/相对误差均<0.5%,可以以TP1PP1为基线，也可以修改baseline中的TP和PP设置；

### 方式二： 新实例化用例文件

按fpg_llama_usecase.yaml的格式新创建一个用例文件，例如fpg_qwen_usecase.yaml
然后在pretrain_gpt_fpg.py的main方法里添加一行即可，例如：

```python
    xtest_pretrain_fpg("fpg_qwen_usecase.yaml")
```

MoE用例统一维护在fpg_moe_usecase.yaml中，并使用pretrain_fpg_moe.sh作为运行脚本。
MoE基线模型和数据集与LLaMA不同，因此不能直接加入fpg_llama_usecase.yaml；后续MoE特性可在
fpg_moe_usecase.yaml的features列表中继续添加。用例中的precision_criterion会在运行结束后校验
平均相对误差和可比迭代数，不满足时命令直接失败。
零 loss 仍按实际差值计算误差；负值、NaN 和 Inf 会使比较失败。训练或预处理脚本非零退出时，
驱动会立即失败并保留日志，不再生成该次训练的通过报告，即使日志中已打印足够的迭代数。

MoE用例需显式调用，例如：`python pretrain_gpt_fpg.py fpg_moe_usecase.yaml`；不带参数执行 pretrain_gpt_fpg.py 时只运行 fpg_llama_usecase.yaml。

### MoE 同权重精度对照

在 Megatron 的 `pretrain_gpt.py` 所在目录启动驱动，将 `fpg_moe_usecase.yaml` 中的数据、GPT2 词表和 merges 文件改为本机路径。默认用例在 8 卡上运行 baseline 和 overlap 各 2000 步。

```bash
python /path/to/MindSpeed/tests_extend/system_tests/feature_precision_guarding/pretrain_gpt_fpg.py fpg_moe_usecase.yaml
```

baseline 在优化器构建前按 rank 和虚拟流水线阶段写出所有初始模型参数。TE 的 compatible、performance 和 MindSpeed 的分组专家布局统一保存为每个本地专家的 FC1、FC2 权重，矩阵维度为 `[out, in]`。每个 feature 都从同一组文件加载并逐块校验参数字节，即使特性开关通过 `extra_args` 传入。驱动使用 Megatron 日志中的 `world_size` 和 `virtual_pipeline_model_parallel_size` 核对所有 rank 和虚拟阶段的 `FPG_INITIAL_WEIGHTS`。同一分片的摘要冲突、分片缺失或多出、两次运行的摘要不同，都会使严格对照失败。训练结束后，每个 rank 的 `FPG_PEAK_MEMORY` 记录全程 allocated 和 reserved 峰值，单位为字节。

MoE 的日志和报告位于 `YYYY_MM_DDlogs/fpg_moe_usecase/`，LLaMA 继续使用 `YYYY_MM_DDlogs/`。权重临时目录建在 MoE 用例的日志目录下，用例结束时自动清理。示例模型约需 50 GiB 可用磁盘。已有同模型和同并行布局的规范权重时，可设置 `FPG_MOE_WEIGHTS_DIR=/path/to/weights`，两侧将直接加载其中的 `rank{rank}_vp{vp}.pt`。同一天重新运行默认用例会创建新的权重临时目录。复用旧 baseline 日志（`run_baseline: False`）时需要指定与其指纹匹配的权重目录。

`compare_initial_weights: True` 启用上述严格对照。两侧每条 loss 记录都必须报告零跳步和零 NaN。驱动遇到异常计数会报告对应的日志和迭代号。此模式要求训练使用已核对的初始参数，因此会拒绝 Megatron 在建模后加载权重的 `--load`、`--pretrained-checkpoint` 和 `--moe-use-upcycling`。未开启同权重对照的旧用例可继续通过 Megatron 原入口加载训练检查点。独立调用 `pretrain_fpg_moe.sh` 时，可用 `FPG_MOE_WEIGHTS_MODE=save` 和 `FPG_MOE_WEIGHTS_DIR=/path/to/weights` 保存一份规范权重，随后用 `FPG_MOE_WEIGHTS_MODE=load` 复用。

严格对照按确切文件名读取本次运行的日志，复用基线时读取同目录的 `baseline-run-00.log`。重跑基线时，驱动先移除上次的可复用日志，等基线的全部脚本成功退出后再发布新日志。如果训练失败或中断，可在 `incomplete-baseline-run-00-*.log` 查看当次训练输出。复用旧版驱动生成的日志前，需从原训练任务确认退出状态为 0。

比较范围包括两份日志共有的所有正数迭代号。AllGather 用例还会核对 Megatron 打印的生效参数 `moe_allgather_overlap_comm`。基线应为 `False`，特性侧应为 `True`，包括通过 `EXTRA_ARGS` 传参或复用基线的运行。其他布尔开关也可以在对应的 `features` 条目下用 `compare_flag` 指定 Megatron 日志中的参数名。
