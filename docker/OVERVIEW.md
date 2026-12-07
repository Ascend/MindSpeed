# ma_tenpu_mindspeed-core Docker Image Overview

## MindSpeed Core

MindSpeed Core accelerates large model training on Huawei Atlas devices with Atlas-specific optimizations. This image uses Megatron-LM as the training framework and includes MindSpeed Core 0.18.0, MegatronAdaptor (MA), and TransformerEngineNPU (TENPU) to help users migrate existing Megatron-LM training workloads to Atlas devices.

- **MegatronAdaptor (MA)** provides the NPU adaptations required to run Megatron-LM on Huawei Atlas devices.
- **TransformerEngineNPU (TENPU)** implements Transformer Engine for Huawei Atlas devices to accelerate Transformer model training and inference.

## Quick Reference

| Name | Description |
| ------ | ------ |
| Image name | `ma_tenpu_mindspeed-core` |
| Source repository | [https://gitcode.com/Ascend/MindSpeed/tree/26.2.0_core_r0.18.0](https://gitcode.com/Ascend/MindSpeed/tree/26.2.0_core_r0.18.0) |
| Dockerfile path | `docker/Dockerfile` |
| Default scenario | MindSpeed Core training and development |
| Base image | Configurable CANN image, defaulted to `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12` |
| Default working directory | `/MindSpeed` |

## Key Field Description of Image Tags

Recommended tag template:

`{mindspeed_version}-cann{cann_version}-torch_npu{TorchNPU_version}-{npu_type}-{os}-py{python_version}`

The NPU type in the image tag and CANN base image name must be in lowercase: `a3`, `910b`, or `950`. The complete `--base-image` is passed through as-is, so its tag must exactly match the published CANN image name.

When using a nonstandard base image (including a `-devel` variant, digest, or another registry), specify a distinct output name with `--image-name` to avoid reusing the default image tag.

Examples:

- `v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu22.04-py3.12`
- `v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.12`

## Latest CANN 9.2.0

The following image tags use CANN 9.2.0.

| Tag | Dockerfile | Content |
| ------ | ------ | ------ |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu22.04-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-950-openeuler24.03-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |
| v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-950-ubuntu22.04-py3.12 | [Dockerfile](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/Dockerfile) | MindSpeed-Core/Megatron-LM/MegatronAdaptor/TransformerEngineNPU |

> The latest tags in the table above are multi-architecture images (x86 and aarch64 combined). Once actually built, this Dockerfile generates tags with architecture suffixes such as `-aarch64` / `-x86_64` (for example, `v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12-aarch64`). See [Supported Tags](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/docker/support_tags.md) for the image tag list.

## Build Parameters

It is recommended to use `docker/build.sh` as the build entry point. The script supports selecting the CANN base image by operating system, NPU type, Python tag, CANN base image version, and target architecture.

| Name | Description | Default Value |
| ------ | ------ | ------ |
| `-t, --npu-type` | NPU type: `a3`, `910b`, or `950` | `910b` |
| `-o, --os` | Operating system: `openeuler24.03` or `ubuntu22.04` | `openeuler24.03` |
| `-a, --arch` | Target architecture: `aarch64` or `x86_64` | Current host architecture |
| `--base-image-version` | CANN base image version | `9.2.0` |
| `--base-image` | Full CANN base image name, which takes precedence over `--base-image-version`; it is passed through as-is | Empty |
| `--python-version` | Python tag in the CANN base image | `3.12` |
| `--torch-version` | PyTorch version | `2.10.0` |
| `--torch-npu-version` | TorchNPU version | `2.10.0.post7` |
| `--numpy-version` | NumPy version restored after all dependency installation steps | `1.26.4` |
| `--mindspeed-branch` | MindSpeed branch/tag/ref to clone | `v26.2.0_core_r0.18.0` |
| `--megatron-branch` | Megatron-LM branch/tag/ref to checkout | `core_v0.18.2` |
| `--megatron-adaptor-branch` | MegatronAdaptor branch/tag/ref to checkout | `v26.2.0_core_r0.18.0` |
| `--transformer-engine-npu-branch` | TransformerEngineNPU branch/tag/ref to checkout | `v26.2.0_release_v2.17` |
| `--image-version` | MindSpeed version field used in the default image tag | `v26.2.0_core_r0.18.0` |

If `http_proxy`, `https_proxy`, `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, or `no_proxy` is set on the host, the script automatically forwards it as a Docker build argument. These values are not persisted in the final image.

## Quick Start

Default:

```bash
cd docker
bash build.sh
```

Build the A3 + openEuler + aarch64 + CANN 9.2.0 base image:

```bash
cd docker
bash build.sh -t a3 -o openeuler24.03 -a aarch64
```

Build using the full base image name. The script will try to automatically identify the CANN version, NPU type, operating system, and Python version from the image tag:

```bash
cd docker
bash build.sh \
  --arch aarch64 \
  --base-image swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12
```

Download the image:

```bash
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/ma_tenpu_mindspeed-core:v26.2.0_core_r0.18.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.12
```

Run image:

Before copying the startup command below, replace the two paths `{path-to-data}` and `{path-to-weights}` in the parameters with the actual host paths for data and model weights. Otherwise, the container will fail to mount the host paths correctly after startup.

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

Enter the started container:

```bash
docker exec -it mindspeed-core /bin/bash
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
```

## Compatibility Notes

- The current version uses a unified Dockerfile plus build script structure, supporting configurable CANN base image selection.
- The default base image uses CANN 9.2.0, 910B, openEuler 24.03, and Python 3.12.
- You can switch the operating system, NPU type (`a3`, `910b`, or `950`), target architecture, or CANN base image version via `docker/build.sh`.
- MindSpeed is cloned to `/MindSpeed`, Megatron-LM to `/Megatron-LM`, MegatronAdaptor to `/MegatronAdaptor`, and TransformerEngineNPU to `/TransformerEngineNPU`.
- The image installs PyTorch, TorchNPU, MindSpeed Core, Megatron-LM, MegatronAdaptor, TransformerEngineNPU, and the Python dependencies in `requirements.txt`, then restores and verifies the configured PyTorch, TorchNPU, and NumPy versions.

## License

MindSpeed is released under the Apache License 2.0. For details, see the [LICENSE](https://gitcode.com/Ascend/MindSpeed/blob/26.2.0_core_r0.18.0/LICENSE) file.

As with all Docker images, these images may also contain other software that is subject to other licenses (such as Bash from the base distribution, and any direct or indirect dependencies of the primary software being included).

For any use of pre-built images, it is the image user's responsibility to ensure that any use of this image complies with the relevant licenses of all software contained within it.

## Disclaimer

The released Atlas software images are community versions and are not intended for commercial accountability. They are provided solely as references for production practices.

## Security Risks

When running containers with these images, be aware of the following security risks:

- Running as the `root` user: Containers run as the `root` user by default, which can introduce security risks. In production environments, it is recommended to create a non-privileged user to run the application.

- Lack of CPU and memory resource limits: Not setting resource limits may cause a container to consume excessive system resources and affect host performance. It is recommended to use the `--cpus` and `--memory` parameters to limit resource usage.

- Device use with `rwm` permissions: The NPU device is assigned read, write, and `mknod` permissions. Although these are required for functionality, the scope of permissions should be carefully evaluated in security-sensitive environments.
