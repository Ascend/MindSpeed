# ============================================
# MindSpeed CI Docker Image (shared across branches)
# Run bash ci/build.sh from the repository root to prepare configure_repo.sh.
# NPU Type: Configurable (910b, a3, 950)
# Supports: x86_64 and aarch64
# Supports: Ubuntu and openEuler MindSpeed Core images
# ============================================

ARG OS=openeuler24.03
ARG BASE_IMAGE_VERSION=9.2.0
ARG TORCH_NPU_VERSION=2.10.0.post7
ARG NPU_TYPE=910b
ARG PYTHON_VERSION=3.12
ARG BASE_IMAGE=""

FROM ${BASE_IMAGE:-swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-core:v26.2.0_core_r0.12.1-cann${BASE_IMAGE_VERSION}-torch_npu${TORCH_NPU_VERSION}-${NPU_TYPE}-${OS}-py${PYTHON_VERSION}}

USER root
SHELL ["/bin/bash", "-c"]

ARG OS_FAMILY=openeuler
ARG TORCH_VERSION=2.10.0
ARG TORCH_NPU_VERSION
ARG NUMPY_VERSION=1.26.4
ARG MINDSPEED_BRANCH=master
ARG MEGATRON_BRANCH=core_v0.12.1
ARG MINDSPEED_LLM_BRANCH=master
ARG VLLM_VERSION=v0.23.0
ARG VLLM_ASCEND_VERSION=v0.23.0.post1
ARG VERL_VERSION=v0.7.0

# ============================================
# System dependencies
# ============================================
COPY configure_repo.sh configure_yum_repo.sh configure_apt_repo.sh /tmp/
RUN chmod +x /tmp/configure_repo.sh && \
    bash /tmp/configure_repo.sh && \
    rm -f /tmp/configure_repo.sh /tmp/configure_yum_repo.sh /tmp/configure_apt_repo.sh

RUN ARCH=$(uname -m) && \
    echo "Detected CPU architecture: ${ARCH}" && \
    if [ "$ARCH" != "x86_64" ] && [ "$ARCH" != "aarch64" ]; then \
        echo "ERROR: Unsupported architecture: ${ARCH}"; \
        exit 1; \
    fi

RUN echo "Installing system dependencies for ${OS_FAMILY}..." && \
    if [ "$OS_FAMILY" = "ubuntu" ]; then \
        apt-get install -y --no-install-recommends \
            build-essential \
            cmake \
            curl \
            gcc \
            g++ \
            git \
            jq \
            patch \
            libnuma-dev \
            vim \
            wget && \
        apt-get clean && \
        rm -rf /var/lib/apt/lists/*; \
    elif [ "$OS_FAMILY" = "openeuler" ]; then \
        yum install -y \
            cmake \
            curl \
            findutils \
            gcc \
            gcc-c++ \
            git \
            jq \
            patch \
            make \
            numactl-devel \
            tar \
            vim \
            wget \
            which && \
        yum clean all && \
        rm -rf /var/cache/yum; \
    else \
        echo "ERROR: Unsupported OS family: ${OS_FAMILY}"; \
        exit 1; \
    fi && \
    rm -rf /tmp/* /var/tmp/* && \
    if ! command -v python3-config >/dev/null; then ln -s "$(command -v python3.12-config)" /usr/local/bin/python3-config; fi && \
    pip install --upgrade pip packaging setuptools==80.10.2 && \
    pip cache purge

# ============================================
# Use separate CI checkouts so each job can select its own Megatron branch.
# ============================================
RUN mkdir -p /mindspeed_ci_deps && cd /mindspeed_ci_deps && \
    git clone https://gitcode.com/Ascend/MindSpeed.git && \
    cd MindSpeed && git checkout ${MINDSPEED_BRANCH} && cd .. && \
    for i in 1 2 3; do \
        git clone https://github.com/NVIDIA/Megatron-LM.git && break || sleep 5; \
    done && \
    cd Megatron-LM && git checkout ${MEGATRON_BRANCH} && cd .. && \
    git clone https://gitcode.com/Ascend/MindSpeed-LLM.git && \
    cd MindSpeed-LLM && git checkout ${MINDSPEED_LLM_BRANCH} && cd .. && \
    for i in 1 2 3; do \
        git clone --depth 1 --branch ${VLLM_VERSION} https://github.com/vllm-project/vllm.git && break || sleep 5; \
    done && \
    for i in 1 2 3; do \
        git clone --depth 1 --branch ${VLLM_ASCEND_VERSION} https://github.com/vllm-project/vllm-ascend.git && break || sleep 5; \
    done && \
    for i in 1 2 3; do \
        git clone -b ${VERL_VERSION} https://github.com/verl-project/verl.git && break || sleep 5; \
    done && \
    cd /mindspeed_ci_deps/verl && \
    if [ "$VERL_VERSION" = "v0.7.0" ]; then \
        sed -i '1i source /mindspeed_ci_deps/verl-env/bin/activate || exit 1' tests/special_npu/run_qwen2_5_05b_grpo_mindspeed.sh && \
        model_files="verl/utils/model.py verl/workers/fsdp_workers.py verl/model_merger/base_model_merger.py" && \
        sed -Ei '/^ *(from transformers import |AutoModelForVision2Seq,)/s/AutoModelForVision2Seq/AutoModelForImageTextToText as &/' $model_files && \
        test "$(grep -hF ' as AutoModelForVision2Seq' $model_files | wc -l)" -eq 4 && \
        sed -i 's/tokenize=True/&, return_dict=False/' verl/utils/chat_template.py && \
        test "$(grep -Fc 'return_dict=False' verl/utils/chat_template.py)" -eq 5 && \
        sed -i '/tokenizer[.]apply_chat_template/s/\*\*apply_kwargs/**{&, "return_dict": False}/' verl/utils/dataset/rl_dataset.py && \
        grep -Fq '**{**apply_kwargs, "return_dict": False}' verl/utils/dataset/rl_dataset.py && \
        sed -i '/self[.]tokenizer[.]apply_chat_template(/,/^ *),/s/\*\*self[.]apply_chat_template_kwargs/**{&, "return_dict": False}/' \
            verl/experimental/agent_loop/agent_loop.py && \
        grep -Fq '**{**self.apply_chat_template_kwargs, "return_dict": False}' verl/experimental/agent_loop/agent_loop.py && \
        sed -i 's/modeling_qwen2_5_vl[.]Qwen2RMSNorm[.]forward/modeling_qwen2_5_vl.Qwen2_5_VLRMSNorm.forward/' verl/models/transformers/npu_patch.py && \
        grep -Fq 'modeling_qwen2_5_vl.Qwen2_5_VLRMSNorm.forward' verl/models/transformers/npu_patch.py; \
    fi && \
    sed -i 's/WorkerWrapperBase(vllm_config=self.vllm_config)/WorkerWrapperBase(rpc_rank=0)/' \
        verl/workers/rollout/vllm_rollout/vllm_rollout.py && \
    grep -q 'rpc_rank=0' verl/workers/rollout/vllm_rollout/vllm_rollout.py || { echo "ERROR: WorkerWrapperBase patch failed"; exit 1; } && \
    sed -i 's/return self.inference_engine.execute_method(method, \*args, \*\*kwargs)/return getattr(self.inference_engine, method)(*args, **kwargs)/' \
        verl/workers/rollout/vllm_rollout/vllm_rollout.py && \
    grep -q 'getattr(self.inference_engine, method)' verl/workers/rollout/vllm_rollout/vllm_rollout.py || { echo "ERROR: execute_method patch failed"; exit 1; } && \
    sed -i 's/triton-ascend==3.2.0rc4/triton-ascend==3.6.0/' requirements-npu.txt && \
    grep -Fxq 'triton-ascend==3.6.0' requirements-npu.txt || { echo "ERROR: triton-ascend version patch failed"; exit 1; }

# ============================================
# Install MindSpeed + Megatron-LM + MindSpeed-LLM
# ============================================
RUN ARCH=$(uname -m) && \
    DEVLIB_DIR=$(find /usr/local/Ascend -type d -path "*/devlib/linux/${ARCH}" | head -n 1) && \
    if [ -n "$DEVLIB_DIR" ]; then \
        export LD_LIBRARY_PATH="${DEVLIB_DIR}:${LD_LIBRARY_PATH}"; \
    fi && \
    source /usr/local/Ascend/cann/set_env.sh && \
    if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then \
        source /usr/local/Ascend/nnal/atb/set_env.sh; \
    fi && \
    PIP_EXTRA="--extra-index-url https://mirrors.aliyun.com/pypi/simple/" && \
    if [ "$ARCH" = "x86_64" ]; then \
        PIP_EXTRA="--extra-index-url https://download.pytorch.org/whl/cpu/"; \
    fi && \
    pip install ${PIP_EXTRA} torch==${TORCH_VERSION} torch_npu==${TORCH_NPU_VERSION} && \
    pip install ${PIP_EXTRA} -r /mindspeed_ci_deps/MindSpeed/requirements.txt && \
    pip install ${PIP_EXTRA} -e /mindspeed_ci_deps/MindSpeed && \
    pip install ${PIP_EXTRA} --no-deps -e /mindspeed_ci_deps/Megatron-LM && \
    pip install ${PIP_EXTRA} -e /mindspeed_ci_deps/MindSpeed-LLM && \
    pip install ${PIP_EXTRA} triton==3.6.0 triton-ascend==3.6.0 \
        --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi && \
    pip install ${PIP_EXTRA} protobuf==6.31.1 && \
    pip install ${PIP_EXTRA} pytest-timeout && \
    pip install ${PIP_EXTRA} nltk pyarrow && \
    pip install ${PIP_EXTRA} coverage && \
    rm -rf /tmp/* /var/tmp/* && \
    pip cache purge

ENV ENABLE_ATB=1
ENV PYTHONPATH="/mindspeed_ci_deps/Megatron-LM:/mindspeed_ci_deps/MindSpeed-LLM${PYTHONPATH:+:${PYTHONPATH}}"

WORKDIR /mindspeed_ci_deps/MindSpeed

# Restore the core image versions after all CI dependencies have been installed.
RUN PIP_EXTRA="--extra-index-url https://mirrors.aliyun.com/pypi/simple/" && \
    if [ "$(uname -m)" = "x86_64" ]; then \
        PIP_EXTRA="--extra-index-url https://download.pytorch.org/whl/cpu/"; \
    fi && \
    pip install ${PIP_EXTRA} transformers==4.57.1 datasets==4.8.5 ml-dtypes==0.5.4 zarr==2.18.7 numcodecs==0.15.1 && \
    pip install ${PIP_EXTRA} --no-deps \
        torch==${TORCH_VERSION} \
        torch_npu==${TORCH_NPU_VERSION} \
        numpy==${NUMPY_VERSION} && \
    python -c "from importlib.metadata import version; from packaging.version import Version; expected = {'torch': '${TORCH_VERSION}', 'torch_npu': '${TORCH_NPU_VERSION}', 'numpy': '${NUMPY_VERSION}', 'triton': '3.6.0', 'triton-ascend': '3.6.0'}; actual = {name: version(name) for name in expected}; mismatched = {name: (expected[name], actual[name]) for name in expected if Version(actual[name]).public != Version(expected[name]).public}; assert not mismatched, f'Version mismatch: {mismatched}'; print(f'Pinned versions verified: {actual}')" && \
    pip cache purge

# ============================================
# Keep the Transformers 5 and protobuf requirements of vLLM separate from the default CI environment.
ARG NPU_TYPE
ARG SOC_VERSION
RUN ARCH=$(uname -m) && \
    DEVLIB_DIR=$(find /usr/local/Ascend -type d -path "*/devlib/linux/${ARCH}" | head -n 1) && \
    if [ -n "$DEVLIB_DIR" ]; then \
        export LD_LIBRARY_PATH="${DEVLIB_DIR}:${LD_LIBRARY_PATH}"; \
    fi && \
    source /usr/local/Ascend/cann/set_env.sh && \
    if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then \
        source /usr/local/Ascend/nnal/atb/set_env.sh; \
    fi && \
    PIP_EXTRA="--extra-index-url https://mirrors.aliyun.com/pypi/simple/ --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/" && \
    if [ "$ARCH" = "x86_64" ]; then \
        PIP_EXTRA="--extra-index-url https://download.pytorch.org/whl/cpu/"; \
    fi && \
    python3 -m venv --system-site-packages /mindspeed_ci_deps/verl-env && \
    source /mindspeed_ci_deps/verl-env/bin/activate && \
    cd /mindspeed_ci_deps/vllm && \
    pip install ${PIP_EXTRA} 'setuptools>=77.0.3,<81' setuptools-scm 'setuptools-rust==1.11.1' wheel packaging build jinja2 ninja && \
    sed -i 's/^opencv-python-headless .*/opencv-python-headless==4.11.0.86/' requirements/common.txt && \
    pip install ${PIP_EXTRA} -r requirements/common.txt protobuf==7.37.1 transformers==5.5.4 huggingface-hub==1.32.0 kernels==0.12.0 \
        numpy==${NUMPY_VERSION} ml-dtypes==0.5.4 'fastapi<0.124.0' llguidance==1.7.0 && \
    SETUPTOOLS_SCM_PRETEND_VERSION="${VLLM_VERSION#v}" TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_TARGET_DEVICE=empty pip install ${PIP_EXTRA} --no-build-isolation --no-deps -v -e . && cd .. && \
    cd /mindspeed_ci_deps/vllm-ascend && \
    sed -i -e "s/^torch==.*/torch==${TORCH_VERSION}/" \
        -e "s/^torch-npu==.*/torch-npu==${TORCH_NPU_VERSION}/" \
        -e 's/^torchvision==.*/torchvision==0.25.0/' \
        -e "s/^torchaudio==.*/torchaudio==${TORCH_VERSION}/" \
        -e 's/^triton-ascend==.*/triton-ascend==3.6.0/' requirements.txt && \
    pip install ${PIP_EXTRA} -r requirements.txt && \
    case "$NPU_TYPE" in \
        910b) export SOC_VERSION="${SOC_VERSION:-ascend910b1}" ;; \
        a3)   export SOC_VERSION="${SOC_VERSION:-ascend910_9391}" ;; \
        950)  export SOC_VERSION="${SOC_VERSION:-ascend950dt_9581}" ;; \
        *) echo "ERROR: Unsupported NPU type: $NPU_TYPE" >&2; exit 1 ;; \
    esac && \
    export COMPILE_CUSTOM_KERNELS=1 MAX_JOBS="${MAX_JOBS:-6}" SETUPTOOLS_SCM_PRETEND_VERSION="${VLLM_ASCEND_VERSION#v}" && \
    pip install ${PIP_EXTRA} --no-build-isolation --no-deps -v -e . && cd .. && \
    rm -rf /tmp/* /var/tmp/* && \
    pip cache purge

# ============================================
# Install verl
# Limit the Qwen2 RoPE, PyTorch 2.10 checkpoint and vLLM AOT workarounds to verl 0.7.
# ============================================
RUN source /usr/local/Ascend/cann/set_env.sh && \
    if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then \
        source /usr/local/Ascend/nnal/atb/set_env.sh; \
    fi && \
    PIP_EXTRA="--extra-index-url https://mirrors.aliyun.com/pypi/simple/ --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/" && \
    source /mindspeed_ci_deps/verl-env/bin/activate && \
    cd /mindspeed_ci_deps/verl && \
    pip install ${PIP_EXTRA} -r requirements-npu.txt && \
    pip install ${PIP_EXTRA} -v -e . && \
    pip install mbridge==0.15.1 --extra-index-url https://mirrors.aliyun.com/pypi/simple/ && \
    if [ "$VERL_VERSION" = "v0.7.0" ]; then \
        grpo=tests/special_npu/run_qwen2_5_05b_grpo_mindspeed.sh && \
        converter=scripts/converter_hf_to_mcore.py && \
        sed -i '1a export VLLM_USE_AOT_COMPILE=0' "$grpo" && \
        grep -Fxq 'export VLLM_USE_AOT_COMPILE=0' "$grpo" && \
        for file in "$converter" verl/workers/megatron_workers.py; do \
            sed -Ei 's/^( +)hf_config = AutoConfig[.]from_pretrained[(].*/&\n\1if hf_config.model_type == "qwen2" and not hasattr(hf_config, "rope_theta"):\n\1    hf_config.rope_theta = hf_config.rope_parameters["rope_theta"]/' "$file" && \
            grep -Fq 'hf_config.rope_theta = hf_config.rope_parameters["rope_theta"]' "$file" || exit 1; \
        done && \
        sed -i -e '/^        dist_checkpointing[.]save(/{' \
            -e 'i\        from functools import partial' \
            -e 'i\        from megatron.core.dist_checkpointing.strategies import filesystem_async' \
            -e 'i\        from torch.distributed.checkpoint.filesystem import SerializationFormat' \
            -e 'i\        filesystem_async._write_item = partial(filesystem_async._write_item, serialization_format=SerializationFormat.TORCH_SAVE)' \
            -e '}' "$converter" && \
        grep -Fq 'serialization_format=SerializationFormat.TORCH_SAVE' "$converter" && \
        python -m py_compile "$converter" verl/workers/megatron_workers.py; \
    fi && \
    python -c "from importlib.metadata import version; print({name: version(name) for name in ('vllm', 'vllm-ascend', 'verl', 'mbridge', 'transformers', 'protobuf')})" && \
    rm -rf /tmp/* /var/tmp/* && \
    pip cache purge

RUN pip list

CMD ["/bin/bash"]
