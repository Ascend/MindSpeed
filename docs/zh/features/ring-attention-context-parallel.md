# Ring Attention长序列并行

## 背景与挑战

从生成式AI到科研模型，长序列训练正在变得非常重要。在生成式AI领域，会话式AI、长文档摘要和视频生成等任务都需要在空间和时间层面对长上下文进行推理。同样，章节和书籍级别的摘要（数万甚至数十万字）在会话式AI和摘要任务中也非常重要。现有的数据、张量和流水线等并行方法无法在序列维度进行切分。当序列维度(S)增长时，训练内存开销会以 $O$($S^2$) 的速度增长。因此需要针对长序列场景进行特定的优化解决长训练场景的训练需求。

## 解决方案

支持Ring Attention长序列并行方案，以此解决序列维度扩展问题。具体细节参见原文：
> Ring Attention with Blockwise Transformers for Near-Infinite Context (<https://arxiv.org/pdf/2310.01889>)

支持Double Ring Attention算法，进一步加速原始Ring Attention实现。算法细节参见原文：
> LoongTrain: Efficient Training of Long-Sequence LLMs with Head-Context Parallelism (<https://arxiv.org/pdf/2406.18485>)

### 解决思路

Ring Attention借鉴了分块Softmax原理，在不需要获取整个序列的完整矩阵情况下进行分块attention计算。因此作者提出以分块方式执行自注意力和前馈网络计算，跨多个设备分布序列维度。具体地，该方法在进程之间构建注意力计算块的环状通信结构（Ring），每个进程具有一个切分后的本地QKV块。在计算完本地的attention后，通过向后发送和向前获取KV块，遍历进程设备环，以逐块的方式进行注意力和前馈网络计算。同时，本地的attention计算和KV块的通信理想情况下可以互相掩盖，从而消除了额外引入的通信开销。另外该方案在计算attention的过程中全程不需要数据拼接，支持的序列长度理论上可以无限拓展。

## 使用场景

**后端限制：** CP>1 必须设置 `--transformer-impl transformer_engine`。

当使用GPT类模型进行训练且数据需要进入MoE层时，实际序列长度通常在8K以上。

不同于Ulysses方案，该方案不需要确保head_size被cp_size整除。

可兼容Flash Attention，目前已默认开启Flash Attention。

如果想要使得计算和通信可以互相掩盖，理论上需要确保每个计算块分到的序列长度$c \geq F/B$。其中F是每个device的FLOPS，B是每个device间的带宽。具体推导过程参见原文。在实践中，需要确保每个计算块分到的序列长度足够大，才能较好掩盖。

## 使用方法

| 训练类型 | 支持的 mask 类型 |
| --- | --- |
| 普通训练 | causal、general |
| EOD Reset | causal，需满足 [EOD Reset 配置约束](eod-reset.md) |

使用 `--cp-comm-type` 选择通信方式。

| 重要参数                                     | 参数说明                                                                                                                                                         |
|------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| --context-parallel-size [int]            | 开启CP对应的数量，默认为1，根据用户需求配置。                                                                                                                                     |
| --seq-length [int]                       | 输入序列的长度。                                                                                                                                                     |
| --use-cp-send-recv-overlap               | 建议开启，开启后支持send receive overlap功能。                                                                                                                            |
| --attention-mask-type [general/causal]   | 可选，默认 causal（因果掩码）；general 为非因果全量计算。EOD Reset 仅支持 causal。                                                                                                          |
| --cp-comm-type <b>p2p</b> | 长序列并行算法选项，默认项为`p2p`，开启Ring Attention。                                                                                     |
| --megatron-cp-in-bnsd                    | 开启后，FA使用BNSD计算。                                                          |
| --cp-window-size [int]                   | 可选，默认为1，即使用原始的Ring Attention算法；当设置为大于`1`时，即使用Double Ring Attention算法，优化原始Ring Attention性能，--cp-window-size即为算法中双层Ring Attention的内层窗口大小，该值必须小于 CP 度数且能整除 CP 度数。|

TENPU 的 Ring 更新统一调用 `torch_npu.npu_ring_attention_update`，不再提供融合开关或小算子回退。

### ALiBi / PSE 训练入口

使用以下参数进行配置：

```bash
--transformer-impl transformer_engine \
--context-parallel-size 2 \
--cp-comm-type p2p \
--attention-mask-type causal \
--position-embedding-type alibi \
--alibi-fusion-attn-type 2
```

## 使用效果

利用多个计算设备对输入序列进行并行切分，降低单设备的内存消耗，相比不开启序列并行单步耗时增加，相比重计算计算效率提升。

## 注意事项

1. CP>1 时需设置 `--transformer-impl transformer_engine`，并开启 Flash Attention。EOD Reset 仅支持 causal mask，详见 [EOD Reset](eod-reset.md)。
2. 在使用GPT类模型进行训练的场景下，建议`--attention-mask-type`设置为`causal`。
3. 在8k的序列长度情况下，由于计算的时间缩短，CP功能分割之后的send receive的时间反而会长于计算时间，造成性能的下降，所以建议配置seq-length / context-parallel-size> 8k以获取最佳效果。具体公式参考：S/(Talpha) >= 1/(Wbeta)，其中，S=seq-length / context-parallel-size，T表示芯片的理论算力，alpha表示计算效率，W表示理论通信带宽，beta表示带宽利用率。
4. 内层窗口`--cp-window-size`增大时，通信与计算并发程度更高，但是计算、通信并发时可能由于片上内存带宽抢占，整体效率下降，需要结合实际场景进行调试，例如Llama2裁剪模型32k序列长度，CP为16且无其他并行切分时，实测内层窗口大小为2时性能最优。
