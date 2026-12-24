# Ascend MegaMoe 融合 MoE 算子

## 背景与挑战

MoE 训练中，token 分发、专家计算与 token 合批由相互独立的算子承担：分发与合批走集合通信，专家计算由 GroupedMatmul 与逐元素算子串成链路。置换后的 token、路由表、通信缓冲等中间结果需要在算子之间反复写入与读回，带来三类开销：

- **激活显存**：前向的分发输出要保留给反向使用，每层 `max_recv_tokens * hidden_size * 2` 字节（bf16）。
- **通信**：分发与合批作为独立算子时，难以与专家计算流水化，也无法走对称内存通路。
- **启动开销**：每个 MoE 层每 micro batch 需要多次主机侧算子启动，单专家 token 数较小时该项占主导。

## 解决方案

将 MoE 层替换为 `deep_ep_experimental.megamoe` 的 BF16 可训练融合算子：一个 `SymmBuffer` 持有 SHMEM 运行时、窗口容量与每次调用的反向状态，`bf16_mega_moe(y, w1, w2, buffer)` 原位写出 y，反向由算子包自己的 autograd 函数给出 grad_x / grad_topk_weights / grad_w1 / grad_w2。专家并行通信走 SHMEM 对称内存，不再使用集合通信算子。

- **复用 megatron MoE 组件**：路由仍由 `TopKRouter` 完成（辅助损失挂在 `probs` 上），专家权重由 megatron 的 TE grouped experts 持有，仍是逐专家参数（`experts.linear_fc1.weight{i}` / `experts.linear_fc2.weight{i}`），前向在调用算子前 stack 成算子的规范布局 `[E, 2FFN, H]` / `[E, H, FFN]`。算子所需的稠密 `[M, topk]` 专家编号与权重，只在一处由 router 的公开输出推导得到。
- **反向由算子侧持有**：`bf16_mega_moe(y, w1, w2, buffer)` 原位写出 y，每次调用的反向状态由算子包自己保留，反向经包内 autograd 函数给出 grad_x / grad_topk_weights / grad_w1 / grad_w2。默认通路不做框架侧重算，也不增加额外 All-to-All。gate/up 以 bf16 持久化供该反向使用（每层 `max_recv_tokens * ffn * 4` 字节）。
- **可选的分发重算**：`--moe-megamoe-recompute-dispatch` 让前向不再保留分发输出，反向改为按重放"置换 → 专家并行 All-to-All → 本地专家重组"重建出打包缓冲，行序与算子前向一致。
- **进程级单例与窗口定容**：每进程一个 SHMEM 会话（按专家并行组隔离 bootstrap），全模型一个算子实例。对称窗口每次调用都会被完整重写、不跨调用保存状态，因此其大小不随层数或 micro batch 数增长。本侧只给出每个专家并行 rank 单次调用最多收到的行数上界，并在建窗口时把该上界交给算子包；容量与所需字节数由算子包的窗口规划器给出。
- **显存余量**：对称内存堆在仅分配了模型参数、尚未分配梯度缓冲与优化器状态时注册，此时连续大页余量最大；tp/dp/ep/dp_cp 通信域也在同一时机创建，避免训练中途惰性创建失败。

## 使用场景

- 采用专家并行的 dropless MoE 预训练，需要以全融合的分发-计算-合批链路减少中间激活与集合通信。
- 细粒度专家模型（单卡专家数量多、单个专家规模小），此时每层启动开销与分发/合批通信占主导。

## 使用方法

在训练命令中添加：

```bash
--moe-token-dispatcher-type alltoall \
--expert-model-parallel-size 8 \
--expert-tensor-parallel-size 1 \
--moe-megamoe \
--moe-megamoe-recompute-dispatch      # 可选，在反向重建分发输出
```

- `--moe-megamoe`：MoE 层走 MegaMoe BF16 融合算子。
- `--moe-megamoe-recompute-dispatch`：用一次反向 All-to-All 与两次置换，换取 `dispatch_output` 不再跨前反向驻留。
- `--moe-megamoe-gmm1-save`：算子为反向 GMM1 输入保留什么。`bf16`（默认）持久化 gate/up；`none` 不持久化，改由算子在反向里从分发输出重算 gate/up，省下的是框架侧为算子预留的 workspace（算子自身的对称堆不变），代价是每层每迭代多一次 GMM1。
- `DEEPEP_SHMEM_ENDPOINT`（环境变量，必选）：SHMEM bootstrap 的监听地址，格式 `tcp://<网卡 IP>:<非特权端口>`。每个专家并行组会在该端口上叠加偏移，因此该地址需对组内所有 rank 可达。

## 使用效果

- 每个在途层的 MoE 层仅驻留 `max_recv_tokens * hidden_size` 的 bf16 分发缓冲与路由元数据，以及算子为反向保留的 bf16 gate/up；`--moe-megamoe-recompute-dispatch` 进一步去掉分发缓冲，代价是反向一次 All-to-All。
- 分发与合批走对称内存，MoE token 交换不再有集合通信算子与分段拷贝，默认反向通路也不引入额外通信。
- 收行上界取单个 rank 单次融合调用最多能收到的行数，口径与算子包一致（`单次前向 token 数 × EP × min(topk, 卡内专家数)`）；开 `--fix-router` 时 (token, slot) 对按专家轮转，EP 因子不再出现。对称窗口字节数由算子包的规划器按该上界与模型形状给出，随上界与 `hidden_size` 增长；本侧不推导布局、也不在其上另加余量。

## 使用限制

- 算子包需提供 `deep_ep_experimental.megamoe` 的 `SymmBuffer` 与 `bf16_mega_moe`（构建时开 `DEEPEP_BUILD_MEGAMOE=ON`）；BF16 训练要求 MTE 运行时，`mma_type="bf16xbf16"`、`need_grad=True`。
- 专家权重取 megatron 的 TE grouped experts，需要 `transformer-engine>=1.9.0`；参数校验阶段检测不到即拒跑。
- 设备需支持 `deep_ep` 使用的对称内存运行时，开启本特性前先用算子自带的 SHMEM 冒烟用例确认。
- 分发器仅支持 `--moe-token-dispatcher-type alltoall`。
- 并行配置：`--expert-model-parallel-size` 需大于 1；`--expert-tensor-parallel-size` 需为 1；**张量并行不支持**（`--tensor-model-parallel-size` 只能为 1）：融合算子是纯 EP 的（它的约束与窗口定容都按 EP 口径，自己按“每个 rank 手上的 token 数”分发），而 Megatron 的 dispatcher 在 TP>1 时是**先在 TP 组 gather、再在 EP 组分发、算完再 scatter**，让复制在 TP 间的专家权重梯度保持一致；这一段融合算子里没有，TP>1 时需要框架侧自己补（实测 TP2+SP 的运行会在设备侧报错，同形状的裸 MoE 正常）。
- `--expert-tensor-parallel-size` 不给时，megatron 会把它继承成 `--tensor-model-parallel-size`，与上面的 ETP=1 直接相撞。所以 TP>1 的档位必须显式写 `--expert-tensor-parallel-size 1`；TP 本身是允许的（切的是输入序列分片），被禁的是专家权重分片——融合算子按整张读专家权重。
- 基座版本：本特性在 Megatron-LM `core_v0.18.0`（MindSpeed Core 分支 `26.2.0_core_r0.18.0`）上验证，MoE spec 与共享专家构建器的入参形态按该版本取。
- 仅支持 dropless：不要设置 `--moe-expert-capacity-factor`。
- 不可与 `--moe-shared-expert-overlap` 同时开启：共享专家与分发重叠需要 dispatcher，融合算子通路下没有 dispatcher。
- 共享专家取模型 spec 提供的模块（`SharedExpertMLP`），其 linear 实现随 `--transformer-impl` 走，与模型其余部分一致；掩盖模式把这个模块包在 megatron checkpoint 里放到掩盖侧流上跑：正向不驻留激活；反向的重放由本特性在框架侧启动，启动点是反向重建分发时两段专家并行 All-to-All 下发之后、第一个消费者同步之前，于是重放的计算落进等对端的这段时间；层输入的梯度钩子在 router 与算子两份梯度累加完毕之后才加上共享专家那份，只加一次，因此相加次序与不掩盖通路一致，逐位结果不变。带 gate 的共享专家也支持：掩盖路径把共享专家模块整体包进 checkpoint 重放，gate 在重放里同样生效（实测：带 gate 时重建档与不重建档的 loss 与 grad norm 逐位相同）。宽度取 `moe-shared-expert-intermediate-size`，`--n-shared-experts` 会被换算成 `个数 × ffn`，即"一个更宽的共享专家"，而不是多个模块。
- 模型需为 SwiGLU（`--swiglu`）。
- 不支持 MoE 层的选择性重算：`--moe-layer-recompute` 与 `--recompute-granularity selective --recompute-modules moe` 都写在被本特性替换的 `MoELayer.forward` 内部，开启即在参数校验阶段报错；整层重算 `--recompute-granularity full` 在层之外，不受影响。
- `--moe-megamoe-recompute-dispatch` 与 `--overlap-grad-reduce` 可以在带共享专家的模型上同时开启：共享专家的反向虽由框架侧启动，仍经 `AccumulateGrad` 写入参数梯度，挂在叶子参数上的就绪钩子照常触发，重叠分桶仍被标记就绪；该性质由单测 `test_replay_populates_param_grads_and_fires_their_hooks` 守住（断言重放后两个参数的梯度非零且多梯度钩子被触发）。参数校验不拦该组合。
- 形状约束分两道：参数校验阶段拦的是 `--expert-model-parallel-size` > 1、`--expert-tensor-parallel-size` == 1、dropless（`--moe-expert-capacity-factor` 未设）、`--moe-token-dispatcher-type alltoall`，以及与 `--moe-megamoe` 互斥的那批开关（含 `--moe-megamoe-recompute-dispatch` 需主开关）。而 `hidden_size % 256 == 0`、`2 * moe-ffn-hidden-size % 512 == 0`、专家总数、`--moe-router-topk` 上限、单次前向 token 数与单卡本地专家数属于算子的支持范围，由算子包在建立对称缓冲（会话定容）时校验，超出即拒跑，不会带着不支持的形状进内核；参数校验阶段不重复这些判断，以免两处口径不同步。
- 开启 `--moe-megamoe-recompute-dispatch` 时，建窗定容用的收行上界与反向重建打包缓冲用的上界必须是同一个值（两处调用同一个 helper），否则算子反向会拒收重建缓冲并报 `dispatch_output must be UInt8 with at least N bytes`。重建只写入实际收到的行，界内其余行不补齐——算子内核只读到 actualRows，与保留分发输出的通路一样，那些行本就没有定义值。
- 同样要改 MoE 层的特性不能与本特性同开：`--use-ascend-mc2`、`--moe-alltoall-overlap-comm`、`--moe-allgather-overlap-comm`、`--moe-fb-overlap`、`--moe-tp-extend-ep`、`--moe-alltoall-mc2`。它们都要 patch MoE 层，而 patch 管理器不允许同一个函数被 patch 两次，两个一起开时后者根本不会生效。
- 写在 MoE 层内部、但会被本特性替换掉的开关在同开时不生效：`--moe-grouped-gemm`、`--moe-permutation-async-comm`、`--moe-shared-expert-overlap`、`--overlap-dispatch-backward-with-experts-wgrad`、`--moe-single-grouped-weight`、`--moe-single-grouped-bias`、`--moe-mlp-glu-interleave-size`、`--glu-linear-offset`、`--activation-func-clamp-value`。本特性替换了 MoE 层，分发、专家计算与激活都由融合算子接管，这些开关不会被执行（实测：与不开时 loss 与 grad norm 逐位相同）。**运行本身不受影响**，所以不拒绝，只在参数校验阶段打一条 warning，提示把该开关从训练脚本里去掉。
- `--delay-wgrad-compute` 也不能同开，但原因不同：它那条通路会读 Megatron 在自己的 MoE 层上设的 `shared_experts_recompute` 属性，而本特性替换了那一层（实测直接 AttributeError 起不来）。
- `--moe-zero-memory` 的非 `disable` 档位不能与本特性同开：它只支持 `--moe-alltoall-overlap-comm` 或 `--moe-fb-overlap`，而那两个都要 patch MoE 层。
- 专家权重按逐专家的 BF16 gate|up 对读取，且不带 bias：本特性不支持 FP8 / FP4 量化的专家权重，也不支持带 bias 的专家权重（018 的命令行没有 `--add-bias-linear`），量化或带 bias 的专家权重不要与本特性同开。
- 模型实现档位：`--transformer-impl` 决定各层用哪套实现搭出来 —— `transformer_engine`（TE 实现，默认）、`local`（MCore 本地实现）、`inference_optimized`（推理实现：dense 层用 `InferenceColumnParallelLinear` 这类推理专用模块，MoE 层额外挂推理分发器，config 还要求 RMSNorm-only、无 bias、ETP 为 1）。本特性把 MoE 层换成融合算子实现，**MoE 层内部用哪套实现不影响**（自建 TE grouped experts 与分发）；但 `inference_optimized` 意味着整模型是推理栈，而本特性是训练通路（融合算子提供反向、共享专家掩盖要梯度回放），两者不搭，因此只拒这一档。`local` 档支持（实测：10 步跑通、融合算子路径生效、步时与 loss 与同档裸 MoE 同量级）。
