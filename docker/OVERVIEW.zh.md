# ma_tenpu_mindspeed-core Docker 镜像概述

## MindSpeed Core

MindSpeed Core是面向华为昇腾设备的大模型加速库，提供昇腾专有的训练优化能力。该镜像以Megatron-LM为训练框架，集成MindSpeed Core 0.18.0、MegatronAdaptor（MA）和TransformerEngineNPU（TENPU），帮助用户将已有的Megatron-LM训练业务迁移至昇腾设备。

- **MegatronAdaptor（MA）** 为Megatron-LM提供在华为昇腾NPU上运行所需的基础适配。
- **TransformerEngineNPU（TENPU）** 是Transformer Engine在华为昇腾设备上的适配实现，为Transformer模型的训练和推理提供计算加速。

## 快速参考

| 项目 | 说明 |
| ------ | ------ |
| 镜像名称 | `ma_tenpu_mindspeed-core` |
| 源码仓库 | [https://gitcode.com/Ascend/MindSpeed/tree/26.2.0_core_r0.18.0](https://gitcode.com/Ascend/MindSpeed/tree/26.2.0_core_r0.18.0) |
| Dockerfile 路径 | `docker/Dockerfile` |
| 默认场景 | MindSpeed Core 训练与开发 |
| 基础镜像 | 可配置 CANN 镜像，默认 `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12` |
| 默认工作目录 | `/MindSpeed` |

## 镜像 Tag 关键字段描述

推荐 Tag 模板：

`{MindSpeed版本}-cann{CANN版本}-torch_npu{TorchNPU版本}-{NPU类型}-{操作系统}-py{Python版本}`

镜像 tag 和 CANN 基础镜像名中的“NPU 类型”必须使用小写：`a3`、`910b` 或 `950`。完整 `--base-image` 会原样传入，因此其中的 tag 必须与已发布的 CANN 镜像名完全一致。

使用非标准基础镜像（包括`-devel`变体、digest或其他仓库来源）时，必须通过`--image-name`指定独立的产物名称，避免复用默认镜像tag。

示例：

- `v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu22.04-py3.12`
- `v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.12`

## 最新版本 CANN 9.2.0

下表列出配套 CANN 9.2.0 的镜像标签。

| Tag | Dockerfile | Content |
| ------ | ------ | ------ |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu22.04-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-950-openeuler24.03-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-950-ubuntu22.04-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |

> 上表中的最新 Tag 为多架构镜像（x86 与 aarch64 二合一）。该 Dockerfile 实际构建完成后会生成带架构后缀的 Tag，例如 `-aarch64` / `-x86_64` 后缀（如 `v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12-aarch64`）。镜像标签列表请参考 [Supported Tags](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/support_tags.md)。

## 构建参数

推荐使用 `docker/build.sh` 作为构建入口。脚本支持按操作系统、NPU 类型、Python 标签、CANN 基础镜像版本和目标架构选择基础镜像。

| 参数 | 说明 | 默认值 |
| ------ | ------ | ------ |
| `-t, --npu-type` | NPU 类型：`a3`、`910b` 或 `950` | `910b` |
| `-o, --os` | 操作系统：`openeuler24.03` 或 `ubuntu22.04` | `openeuler24.03` |
| `-a, --arch` | 目标架构：`aarch64` 或 `x86_64` | 当前宿主机架构 |
| `--base-image-version` | CANN 基础镜像版本 | `9.2.0` |
| `--base-image` | 完整 CANN 基础镜像名，优先级高于 `--base-image-version`；会原样传入 | 空 |
| `--python-version` | CANN 基础镜像中的 Python 标签 | `3.12` |
| `--torch-version` | PyTorch 版本 | `2.10.0` |
| `--torch-npu-version` | torch_npu 版本 | `2.10.0.post7` |
| `--numpy-version` | 所有依赖安装完成后恢复的 NumPy 版本 | `1.26.4` |
| `--mindspeed-branch` | 克隆 MindSpeed 使用的分支、标签或 ref | `v26.2.0_core_r0.18.0` |
| `--megatron-branch` | checkout Megatron-LM 使用的分支、标签或 ref | `core_v0.18.2` |
| `--megatron-adaptor-branch` | checkout MegatronAdaptor 使用的分支、标签或 ref | `v26.2.0_core_r0.18.0` |
| `--transformer-engine-npu-branch` | checkout TransformerEngineNPU 使用的分支、标签或 ref | `v26.2.0_release_v2.17` |
| `--image-version` | 默认镜像 tag 中使用的 MindSpeed 版本字段 | `v26.2.0_core_r0.18.0` |

宿主机设置了 `http_proxy`、`https_proxy`、`HTTP_PROXY`、`HTTPS_PROXY`、`NO_PROXY` 或 `no_proxy` 时，脚本会自动将其作为 Docker 构建参数转发；这些值不会保留在最终镜像中。

## 快速开始

默认构建：

```bash
cd docker
bash build.sh
```

构建 a3 + openEuler + aarch64 + CANN 9.2.0 基础镜像：

```bash
cd docker
bash build.sh -t a3 -o openeuler24.03 -a aarch64
```

使用完整基础镜像名构建。脚本会尽量从镜像 tag 自动识别 CANN 版本、NPU 类型、操作系统和 Python 版本：

```bash
cd docker
bash build.sh \
  --arch aarch64 \
  --base-image swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12
```

下载镜像：

```bash
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/ma_tenpu_mindspeed-core:v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.12
```

运行镜像：

复制下方启动命令前，请将参数内的`{path-to-data}`、`{path-to-weights}`两处路径，替换为宿主机真实数据、模型权重存储路径，否则容器启动后无法正确挂载宿主机路径。

```bash
docker run -it -d \
  --name mindspeed-core \
  --privileged \
  --network host \
  --ipc=host \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v {path-to-data}:/data \
  -v {path-to-weights}:/weights \
  swr.cn-south-1.myhuaweicloud.com/ascendhub/ma_tenpu_mindspeed-core:v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.12 \
  /bin/bash
```

进入已启动容器：

```bash
docker exec -it mindspeed-core /bin/bash
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
```

## 兼容性说明

- 当前版本采用统一 Dockerfile + 构建脚本结构，支持可配置的 CANN 基础镜像选择。
- 默认基础镜像使用 CANN 9.2.0、910b、openEuler 24.03、Python 3.12。
- 可以通过 `docker/build.sh` 切换操作系统、NPU 类型（`a3`、`910b` 或 `950`）、目标架构或 CANN 基础镜像版本。
- MindSpeed 克隆到 `/MindSpeed`，Megatron-LM 克隆到 `/Megatron-LM`，MegatronAdaptor 克隆到 `/MegatronAdaptor`，TransformerEngineNPU 克隆到 `/TransformerEngineNPU`。
- 镜像安装 PyTorch、TorchNPU、MindSpeed Core、Megatron-LM、MegatronAdaptor、TransformerEngineNPU 以及 `requirements.txt` 中的 Python 依赖，随后恢复并校验配置的 PyTorch、TorchNPU 和 NumPy 版本。

## 许可证

MindSpeed 基于 Apache License 2.0 许可证发布。详见 [LICENSE](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/LICENSE) 文件。

与所有 Docker 镜像一样，这些镜像可能还包含受其他许可证约束的其他软件（例如基础发行版中的 Bash，以及所包含主要软件的任何直接或间接依赖项）。

对于预构建镜像的任何使用，镜像用户有责任确保对此镜像的任何使用符合其中包含的所有软件的相关许可证。

## 免责声明

发布的*昇腾*软件镜像均是社区版本，不对商业负责、仅作为生产实践的参考。

## 安全风险

在运行容器时，需要注意以下安全风险：

- 使用 `root` 用户运行：容器默认以 `root` 用户身份运行，可能带来安全隐患。建议在生产环境中创建非特权用户来运行应用程序。

- 缺少 CPU 和内存资源限制：未设置资源限制可能导致容器消耗过多系统资源，影响宿主机性能。建议使用 `--cpus` 和 `--memory` 参数限制资源使用。

- 设备使用 `rwm` 权限：为 NPU 设备分配了读写和 `mknod` 权限，虽然功能运行需要，但在安全敏感环境中应谨慎评估权限范围。
