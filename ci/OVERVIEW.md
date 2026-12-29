# MindSpeed CI Docker Overview

## Quick Reference

| Item | Description |
| ------ | ------ |
| Image Name | `mindspeed-ci` |
| Repository | [https://gitcode.com/Ascend/MindSpeed](https://gitcode.com/Ascend/MindSpeed) |
| Dockerfile Path | `ci/Dockerfile` |
| Default Scenario | MindSpeed unit tests, base pretraining and MindSpeed-LLM system tests |
| Base Image | Default MindSpeed Core image `swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-core:v26.2.0_core_r0.12.1-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12` |
| Default Working Directory | `/mindspeed_ci_deps/MindSpeed` |

Both master and core_r0.18.0 use the CI image built from master. The pipeline runs the UT and ST scripts from the merged PR checkout. The master scripts select Megatron-LM core_v0.12.1. The core_r0.18.0 scripts install TransformerEngineNPU and MegatronAdaptor at runtime and switch the workspace copy of Megatron-LM to the core_r0.18.0 branch.

## Key Fields in the Image Tag

Recommended tag template:

`{version}-{chip_info}-{os}-{python_tag}-{arch}`

`chip_info` must use lowercase values in image tags and MindSpeed Core base image names, for example `a3` and `910b`. A full `--base-image` value is passed through unchanged, so its tag must match the published image name exactly.

Examples:

- `master-910b-openeuler24.03-py3.12-aarch64`
- `master-a3-openeuler24.03-py3.12-aarch64`
- `master-950-openeuler24.03-py3.12-aarch64`

## Dockerfile Archive Path

- `ci/Dockerfile`
- `ci/build.sh`
- `ci/configure_apt_repo.sh`
- `ci/configure_yum_repo.sh`
- `ci/configure_repo.sh`

## Included Components

The CI image contains additional components beyond MindSpeed Core for integration and system testing:

| Component | Default Version | Path in Image |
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

The master ST script skips verl. Branches that run the Qwen2.5 GRPO script automatically activate `/mindspeed_ci_deps/verl-env`. This environment reuses PyTorch from the image and provides Transformers 5.5.4 and protobuf 7.37.1 for vLLM.

## Build Options

`ci/build.sh` is the recommended build entry point. It selects a published MindSpeed Core image by CANN version, torch_npu version, NPU type, OS and Python version, then installs the CI dependencies.

| Option | Description | Default |
| ------ | ------ | ------ |
| `-t, --npu-type` | NPU type: `910b`, `a3` or `950` (A5) | `910b` |
| `-o, --os` | Operating system: `openeuler24.03` or `ubuntu22.04` | `openeuler24.03` |
| `-i, --image-name` | Image name (default: auto-generated from branch + config) | auto |
| `-n, --no-cache` | Build without cache | off |
| `--base-image-version` | CANN version in the MindSpeed Core tag | `9.2.0` |
| `--base-image` | Full base image name, higher priority than `--base-image-version`; passed through unchanged | empty |
| `--python-version` | Python tag in the MindSpeed Core image | `3.12` |
| `--torch-version` | PyTorch version | `2.10.0` |
| `--torch-npu-version` | torch_npu version in the base image tag and CI environment | `2.10.0.post7` |
| `--numpy-version` | NumPy version | `1.26.4` |
| `--mindspeed-branch` | MindSpeed branch/tag/ref to clone | `master` |
| `--megatron-branch` | Megatron-LM branch/tag/ref to checkout | `core_v0.12.1` |
| `--mindspeed-llm-branch` | MindSpeed-LLM branch/tag/ref to checkout | `master` |
| `--vllm-version` | vLLM version | `v0.23.0` |
| `--vllm-ascend-version` | vLLM-ascend version | `v0.23.0.post1` |
| `--verl-version` | verl version | `v0.7.0` |
| `--cleanup-on-fail` | Clean dangling images/containers if build fails | off |

## Quick Start

Build with defaults:

```bash
cd ci
bash build.sh
```

Build from the MindSpeed Core image for 910b, openEuler and CANN 9.2.0.

```bash
cd ci
bash build.sh -t 910b -o openeuler24.03
```

Run the following command from the repository root to build the CI image for A5 using the `950` base image.

```bash
bash ci/build.sh -t 950
```

Build from a full base image name. The script auto-detects NPU type, OS, and Python version from the tag when possible:

```bash
cd ci
bash build.sh \
  --base-image swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-core:v26.2.0_core_r0.12.1-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12
```

Build with custom component versions:

```bash
cd ci
bash build.sh \
  --mindspeed-branch master \
  --megatron-branch core_v0.12.1
```

> **Note:** CI environment does not permit privileged containers. Use the `--device` + `--cap-add` pattern below instead of `--privileged`.

Run example:

Use the `REPOSITORY:TAG` value from `docker images`, such as `mindspeed-ci:master-910b-openeuler24.03-py3.12-aarch64`.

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

Enter the running container:

```bash
docker exec -it mindspeed-ci /bin/bash
```

## Compatibility Notes

- The base image includes MindSpeed Core `v26.2.0_core_r0.12.1`. CI checks out the branch under test separately.
- The default base image uses CANN 9.2.0, 910b, openEuler 24.03, and Python 3.12.
- You can select another published MindSpeed Core image, including Ubuntu 22.04 or a3, through `ci/build.sh`.
- MindSpeed, Megatron-LM, and MindSpeed-LLM are cloned to `/mindspeed_ci_deps/`.
- Environment variables `ENABLE_ATB=1` and `PYTHONPATH` are pre-configured for NPU development.
- This image is intended for CI/testing scenarios, not production deployment.

## License

MindSpeed is released under the Apache License 2.0. See the [LICENSE](https://gitcode.com/Ascend/MindSpeed/blob/master/LICENSE) file for details.

Like all Docker images, these images may also contain other software under other licenses, such as Bash from the base distribution and any direct or indirect dependencies of the included main software.

For any use of pre-built images, it is the responsibility of the image user to ensure that any use of this image complies with the relevant licenses of all software contained therein.
