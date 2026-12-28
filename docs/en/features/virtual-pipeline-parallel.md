# Megatron Virtual Pipeline Parallelism

## Background and Challenges

Although the [Megatron pipeline parallel](./pipeline-parallel.md) strategy can effectively partition models, it still suffers from a high bubble ratio during execution, leaving room for improvement in computing resource utilization.

## Solution

To address this issue, virtual pipeline parallelism technology was proposed, aiming to further subdivide computing tasks, reduce the bubble ratio, and improve training efficiency.

The core of Virtual Pipeline Parallelism (VPP) lies in further subdividing the model into more stages without increasing the number of devices, trading increased communication volume for a lower bubble ratio. With the same number of devices, more pipeline stages are created, exchanging more communication for a reduced bubble ratio.

**Figure 1** Virtual Pipeline Parallelism Diagram

![Virtual pipeline parallelism stage partition diagram](../figures/virtual-pipeline.PNG)

For more details, refer to [the original paper](https://dl.acm.org/doi/10.1145/3458817.3476209).

For example, assuming the model has a total of 16 layers, tensor parallelism size is 1, pipeline parallelism size is 4, and virtual pipeline parallelism size is 2, the model will be divided into 4 * 2 = 8 stages, with each stage containing 16/8 = 2 layers, as shown below:

```text
    Device 0: [1, 2] [9, 10]
    Device 1: [3, 4] [11, 12]
    Device 2: [5, 6] [13, 14]
    Device 3: [7, 8] [15, 16]
```

The forward order is Device 0 -> Device 1 -> Device 2 -> Device 3 -> Device 0 -> Device 1 -> Device 2 -> Device 3.

## Application Scenario

Given the performance bottlenecks in current data processing and model training, especially the need to optimize the bubble ratio (i.e., the proportion of idle or inefficient computation cycles), virtual pipeline parallelism demonstrates its unique advantages. This technology aims to effectively reduce the bubble ratio through an innovative parallel processing mechanism, significantly improving the overall performance and efficiency of model training. Specifically, it can optimize resource allocation and accelerate data processing workflows, thereby shortening training cycles and reducing computational costs.

## Usage

Virtual pipeline parallelism depends on pipeline parallelism. To enable virtual pipeline parallelism, add the following parameter configuration to the training script:
`--num-layers-per-virtual-pipeline-stage N`, where N is the number of layers per virtual pipeline stage; you can also use `--num-virtual-stages-per-pipeline-rank` to specify the number of virtual stages for each PP rank.

Additionally, when enabling this feature, the total number of model layers `L % N == 0` must hold, and `--pipeline-model-parallel-size` must be greater than or equal to `2`.

### Notes

If `N * PP == num_layers`, remove `--num-layers-per-virtual-pipeline-stage`; when the VPP size is 1, it degrades to normal PP, and `--overlap-p2p-communication` is disabled.

1. Megatron virtual pipeline parallelism (VPP) directly affects how weights are partitioned. When saving or loading weight files, you must maintain consistency in VPP configuration parameters to ensure accurate model weight loading and stable system operation.

2. When training with the verl framework, mbridge is currently incompatible with VPP. Please use this feature when mbridge is not enabled.

## Effects

Through the virtual pipeline parallelism strategy, the bubble ratio is successfully reduced, further improving model training performance and resource utilization.
