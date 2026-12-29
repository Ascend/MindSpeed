# MindSpeed CI Docker 镜像概述

## 快速参考

| 项目 | 说明 |
| ------ | ------ |
| 镜像名称 | `mindspeed-ci` |
| 源码仓库 | [https://gitcode.com/Ascend/MindSpeed](https://gitcode.com/Ascend/MindSpeed) |
| Dockerfile 路径 | `ci/Dockerfile` |
| 默认场景 | MindSpeed 单元测试、基础预训练和 MindSpeed-LLM 系统测试 |
| 基础镜像 | 默认使用 MindSpeed Core 镜像 `swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-core:v26.2.0_core_r0.12.1-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12` |
| 默认工作目录 | `/mindspeed_ci_deps/MindSpeed` |

master 和 core_r0.18.0 共用由 master 构建的 CI 镜像。流水线从 PR 合并后的代码运行对应分支的 UT、ST 脚本。master 使用 Megatron-LM 的 core_v0.12.1 标签。core_r0.18.0 在运行时安装 TransformerEngineNPU 和 MegatronAdaptor，并将工作目录中的 Megatron-LM 切换到 core_r0.18.0 分支。

## 镜像 Tag 关键字段描述

推荐 Tag 模板：

`{版本号}-{芯片信息}-{操作系统}-{Python标签}-{架构类型}`

镜像 tag 和 MindSpeed Core 基础镜像名中的“芯片信息”必须使用小写，例如 `a3` 和 `910b`。完整 `--base-image` 会原样传入，因此其中的 tag 必须与已发布的镜像名完全一致。

示例：

- `master-910b-openeuler24.03-py3.12-aarch64`
- `master-a3-openeuler24.03-py3.12-aarch64`
- `master-950-openeuler24.03-py3.12-aarch64`

## Dockerfile 归档路径

- `ci/Dockerfile`
- `ci/build.sh`
- `ci/configure_apt_repo.sh`
- `ci/configure_yum_repo.sh`
- `ci/configure_repo.sh`

## 包含的组件

CI 镜像在 MindSpeed Core 之上额外包含以下组件，用于集成测试和系统测试：

| 组件 | 默认版本 | 镜像内路径 |
| ------ | ------ | ------ |
| CANN | 9.2.0 | `/usr/local/Ascend` |
| PyTorch | 2.10.0 | pip |
| torch_npu | 2.10.0.post7 | pip |
| NumPy | 1.26.4 | pip |
| Triton / Triton-Ascend | 3.6.0 | pip |
| Megatron-LM | core_v0.12.1 | `/mindspeed_ci_deps/Megatron-LM` |
| MindSpeed | master | `/mindspeed_ci_deps/MindSpeed` |
| MindSpeed-LLM | master | `/mindspeed_ci_deps/MindSpeed-LLM` |
| vLLM | v0.23.0 | `/mindspeed_ci_deps/vllm` |
| vLLM-ascend | v0.23.0.post1 | `/mindspeed_ci_deps/vllm-ascend` |
| verl | v0.7.0 | `/mindspeed_ci_deps/verl` |
| mbridge | latest | pip |
| Transformers | 4.57.1 | pip |

master 的 ST 已下线 verl。仍运行 Qwen2.5 GRPO 的分支会通过镜像中的启动脚本自动激活 `/mindspeed_ci_deps/verl-env`。该环境复用镜像中的 PyTorch，并为 vLLM 提供 Transformers 5.5.4 和 protobuf 7.37.1。

## 构建参数

推荐使用 `ci/build.sh` 作为构建入口。脚本根据 CANN、torch_npu、NPU 类型、操作系统和 Python 版本选择已发布的 MindSpeed Core 镜像，再安装 CI 专属组件。

| 参数 | 说明 | 默认值 |
| ------ | ------ | ------ |
| `-t, --npu-type` | NPU 类型：`910b`、`a3` 或 `950`（A5） | `910b` |
| `-o, --os` | 操作系统：`openeuler24.03` 或 `ubuntu22.04` | `openeuler24.03` |
| `-i, --image-name` | 镜像名称（默认根据分支和配置自动生成） | 自动 |
| `-n, --no-cache` | 不使用缓存构建 | 关闭 |
| `--base-image-version` | MindSpeed Core 标签中的 CANN 版本 | `9.2.0` |
| `--base-image` | 完整基础镜像名，优先级高于 `--base-image-version`；会原样传入 | 空 |
| `--python-version` | MindSpeed Core 镜像中的 Python 标签 | `3.12` |
| `--torch-version` | PyTorch 版本 | `2.10.0` |
| `--torch-npu-version` | 基础镜像标签和 CI 环境使用的 torch_npu 版本 | `2.10.0.post7` |
| `--numpy-version` | NumPy 版本 | `1.26.4` |
| `--mindspeed-branch` | 克隆 MindSpeed 使用的分支、标签或 ref | `master` |
| `--megatron-branch` | checkout Megatron-LM 使用的分支、标签或 ref | `core_v0.12.1` |
| `--mindspeed-llm-branch` | checkout MindSpeed-LLM 使用的分支、标签或 ref | `master` |
| `--vllm-version` | vLLM 版本 | `v0.23.0` |
| `--vllm-ascend-version` | vLLM-ascend 版本 | `v0.23.0.post1` |
| `--verl-version` | verl 版本 | `v0.7.0` |
| `--cleanup-on-fail` | 构建失败时清理悬空镜像和对应容器 | 关闭 |

## 快速开始

默认构建：

```bash
cd ci
bash build.sh
```

基于 910b、openEuler 和 CANN 9.2.0 的 MindSpeed Core 镜像构建 CI 镜像：

```bash
cd ci
bash build.sh -t 910b -o openeuler24.03
```

在仓库根目录执行以下命令，使用 A5 对应的 `950` 基础镜像构建 CI 镜像。

```bash
bash ci/build.sh -t 950
```

使用完整基础镜像名构建。脚本会尽量从镜像 tag 自动识别 NPU 类型、操作系统和 Python 版本：

```bash
cd ci
bash build.sh \
  --base-image swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-core:v26.2.0_core_r0.12.1-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12
```

指定自定义组件版本构建：

```bash
cd ci
bash build.sh \
  --mindspeed-branch master \
  --megatron-branch core_v0.12.1
```

> **注意：** CI 环境不允许使用特权容器，请使用下方的 `--device` + `--cap-add` 方式替代 `--privileged`。

运行示例：

镜像名使用 `docker images` 中的 `REPOSITORY:TAG`，例如 `mindspeed-ci:master-910b-openeuler24.03-py3.12-aarch64`。

```bash
docker run -itd \
  --name mindspeed-ci \
  --pid=host \
  --network host \
  --ipc host \
  --cgroupns host \
  --security-opt seccomp=unconfined \
  --cap-add=CAP_SYS_RESOURCE \
  --cap-add=CAP_SYS_ADMIN \
  --cap-add=CAP_MKNOD \
  --cap-add=CAP_SYS_PTRACE \
  --cap-add=CAP_IPC_LOCK \
  -e ASCEND_VISIBLE_DEVICES=0-7 \
  --device=/dev/davinci0 \
  --device=/dev/davinci1 \
  --device=/dev/davinci2 \
  --device=/dev/davinci3 \
  --device=/dev/davinci4 \
  --device=/dev/davinci5 \
  --device=/dev/davinci6 \
  --device=/dev/davinci7 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  --security-opt label=disable \
  --shm-size=32G \
  -v /home/dataset:/home/dataset \
  -v /mindspeed_ci_deps/MindSpeed:/mindspeed_ci_deps/MindSpeed \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /usr/local/sbin/:/usr/local/sbin/ \
  mindspeed-ci:master-910b-openeuler24.03-py3.12-aarch64
```

进入已启动容器：

```bash
docker exec -it mindspeed-ci /bin/bash
```

## 兼容性说明

- 基础镜像中的 MindSpeed Core 版本为 `v26.2.0_core_r0.12.1`，CI 另行检出待测试的分支。
- 默认基础镜像使用 CANN 9.2.0、910b、openEuler 24.03、Python 3.12。
- 可以通过 `ci/build.sh` 切换至已发布的 Ubuntu 22.04、a3 或其他 MindSpeed Core 镜像。
- MindSpeed、Megatron-LM 和 MindSpeed-LLM 克隆到 `/mindspeed_ci_deps/`。
- 环境变量 `ENABLE_ATB=1` 和 `PYTHONPATH` 已预配置，用于 NPU 开发。
- 此镜像专用于 CI/测试场景，不适用于生产部署。

## 许可证

MindSpeed 基于 Apache License 2.0 许可证发布。详见 [LICENSE](https://gitcode.com/Ascend/MindSpeed/blob/master/LICENSE) 文件。

与所有 Docker 镜像一样，这些镜像可能还包含受其他许可证约束的其他软件（例如基础发行版中的 Bash，以及所包含主要软件的任何直接或间接依赖项）。

对于预构建镜像的任何使用，镜像用户有责任确保对此镜像的任何使用符合其中包含的所有软件的相关许可证。
