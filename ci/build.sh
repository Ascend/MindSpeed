#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKERFILE="${SCRIPT_DIR}/Dockerfile"

NPU_TYPE="910b"
OS="openeuler24.03"
BASE_IMAGE_VERSION="9.2.0"
BASE_IMAGE=""
PYTHON_VERSION="3.12"
TORCH_VERSION="2.10.0"
TORCH_NPU_VERSION="2.10.0.post7"
NUMPY_VERSION="1.26.4"
MINDSPEED_BRANCH="master"
MEGATRON_BRANCH="core_v0.12.1"
MINDSPEED_LLM_BRANCH="master"
VLLM_VERSION="v0.23.0"
VLLM_ASCEND_VERSION="v0.23.0.post1"
VERL_VERSION="v0.7.0"
IMAGE_NAME=""
NO_CACHE=""
CLEANUP_ON_FAIL=false
NPU_TYPE_EXPLICIT=false
OS_EXPLICIT=false
PYTHON_VERSION_EXPLICIT=false

cleanup_dangling() {
    echo ">>> Cleaning up dangling images and corresponding containers..."
    local dangling_images
    dangling_images=$(docker images -f "dangling=true" -q 2>/dev/null || true)
    if [ -n "$dangling_images" ]; then
        for img_id in $dangling_images; do
            local containers
            containers=$(docker ps -a -q --filter "ancestor=$img_id" 2>/dev/null || true)
            if [ -n "$containers" ]; then
                docker rm -f $containers 2>/dev/null || true
            fi
        done
        docker rmi $dangling_images 2>/dev/null || true
    fi
}

show_help() {
    cat << EOF
Usage: $0 [OPTIONS]

Build the shared MindSpeed CI image with MindSpeed-LLM, vLLM, vLLM-Ascend and verl

Options:
    -t, --npu-type TYPE          NPU type: a3, 910b or 950 (default: 910b)
    -o, --os OS                  OS: openeuler24.03 or ubuntu22.04 (default: openeuler24.03)
    -i, --image-name NAME        Image name (default: mindspeed-ci:{branch}-{chip}-{os}-py{py_ver}-{arch})
    -n, --no-cache               Build without cache
    --base-image-version VER     CANN version in the MindSpeed Core tag (default: 9.2.0)
    --base-image IMAGE           Full base image name (higher priority than --base-image-version)
    --python-version VER         Python tag in the MindSpeed Core image (default: 3.12)
    --torch-version VER          PyTorch version (default: 2.10.0)
    --torch-npu-version VER      torch_npu version in the image tag and environment (default: 2.10.0.post7)
    --numpy-version VER          NumPy version (default: 1.26.4)
    --mindspeed-branch REF       MindSpeed branch (default: master)
    --megatron-branch REF        Megatron-LM branch (default: core_v0.12.1)
    --mindspeed-llm-branch REF   MindSpeed-LLM branch (default: master)
    --vllm-version VER           vLLM version (default: v0.23.0)
    --vllm-ascend-version VER    vLLM-ascend version (default: v0.23.0.post1)
    --verl-version VER           verl version (default: v0.7.0)
    --cleanup-on-fail            Clean dangling images/containers if build fails
    -h, --help                   Show help
EOF
}

parse_base_image_tag() {
    local image="$1"
    local tag="${image##*:}"
    local tag_lower
    tag_lower=$(echo "$tag" | tr '[:upper:]' '[:lower:]')

    if [[ "$tag_lower" == *"910b"* ]]; then
        DETECTED_NPU_TYPE="910b"
    elif [[ "$tag_lower" == *"-a3-"* ]] || [[ "$tag_lower" == *"-a3-py"* ]]; then
        DETECTED_NPU_TYPE="a3"
    elif [[ "$tag_lower" == *"-950-"* ]]; then
        DETECTED_NPU_TYPE="950"
    fi

    if [[ "$tag_lower" == *"openeuler24.03"* ]]; then
        DETECTED_OS="openeuler24.03"
    elif [[ "$tag_lower" == *"ubuntu22.04"* ]]; then
        DETECTED_OS="ubuntu22.04"
    fi

    if [[ "$tag_lower" =~ py([0-9]+\.[0-9]+) ]]; then
        DETECTED_PYTHON_VERSION="${BASH_REMATCH[1]}"
    fi
}

while [[ $# -gt 0 ]]; do
    case $1 in
        -t|--npu-type)            NPU_TYPE="$2"; NPU_TYPE_EXPLICIT=true; shift 2 ;;
        -o|--os)                  OS="$2"; OS_EXPLICIT=true; shift 2 ;;
        -i|--image-name)          IMAGE_NAME="$2"; shift 2 ;;
        -n|--no-cache)            NO_CACHE="--no-cache"; shift ;;
        --base-image-version)     BASE_IMAGE_VERSION="$2"; shift 2 ;;
        --base-image)             BASE_IMAGE="$2"; shift 2 ;;
        --python-version)         PYTHON_VERSION="$2"; PYTHON_VERSION_EXPLICIT=true; shift 2 ;;
        --torch-version)          TORCH_VERSION="$2"; shift 2 ;;
        --torch-npu-version)      TORCH_NPU_VERSION="$2"; shift 2 ;;
        --numpy-version)          NUMPY_VERSION="$2"; shift 2 ;;
        --mindspeed-branch)       MINDSPEED_BRANCH="$2"; shift 2 ;;
        --megatron-branch)        MEGATRON_BRANCH="$2"; shift 2 ;;
        --mindspeed-llm-branch)   MINDSPEED_LLM_BRANCH="$2"; shift 2 ;;
        --vllm-version)           VLLM_VERSION="$2"; shift 2 ;;
        --vllm-ascend-version)    VLLM_ASCEND_VERSION="$2"; shift 2 ;;
        --verl-version)           VERL_VERSION="$2"; shift 2 ;;
        --cleanup-on-fail)        CLEANUP_ON_FAIL=true; shift ;;
        -h|--help)                show_help; exit 0 ;;
        *)                        echo "Unknown argument: $1"; show_help; exit 1 ;;
    esac
done

if [ ! -f "$DOCKERFILE" ]; then
    echo "Error: Dockerfile not found: $DOCKERFILE"
    exit 1
fi

DETECTED_NPU_TYPE=""
DETECTED_OS=""
DETECTED_PYTHON_VERSION=""
if [ -n "$BASE_IMAGE" ]; then
    parse_base_image_tag "$BASE_IMAGE"
    if [ "$NPU_TYPE_EXPLICIT" = false ] && [ -n "$DETECTED_NPU_TYPE" ]; then
        NPU_TYPE="$DETECTED_NPU_TYPE"
    fi
    if [ "$OS_EXPLICIT" = false ] && [ -n "$DETECTED_OS" ]; then
        OS="$DETECTED_OS"
    fi
    if [ "$PYTHON_VERSION_EXPLICIT" = false ] && [ -n "$DETECTED_PYTHON_VERSION" ]; then
        PYTHON_VERSION="$DETECTED_PYTHON_VERSION"
    fi
fi

NPU_TYPE_LOWER=$(echo "$NPU_TYPE" | tr '[:upper:]' '[:lower:]')
OS=$(echo "$OS" | tr '[:upper:]' '[:lower:]')

if [ "$NPU_TYPE_LOWER" != "a3" ] && [ "$NPU_TYPE_LOWER" != "910b" ] && [ "$NPU_TYPE_LOWER" != "950" ]; then
    echo "Error: NPU type must be a3, 910b or 950"
    exit 1
fi

if [ "$OS" != "ubuntu22.04" ] && [ "$OS" != "openeuler24.03" ]; then
    echo "Error: OS must be ubuntu22.04 or openeuler24.03"
    exit 1
fi

case "$OS" in
    ubuntu*) OS_FAMILY="ubuntu"; REPO_SCRIPT="configure_apt_repo.sh" ;;
    openeuler*) OS_FAMILY="openeuler"; REPO_SCRIPT="configure_yum_repo.sh" ;;
esac

HOST_ARCH=$(uname -m)
case "$HOST_ARCH" in
    arm64) ARCH_NAME="aarch64" ;;
    *)     ARCH_NAME="$HOST_ARCH" ;;
esac
if [ -z "$IMAGE_NAME" ]; then
    TAG_REF=$(echo "$MINDSPEED_BRANCH" | tr '/:' '--')
    IMAGE_NAME="mindspeed-ci:${TAG_REF}-${NPU_TYPE_LOWER}-${OS}-py${PYTHON_VERSION}-${ARCH_NAME}"
fi

cd "$SCRIPT_DIR"

# Prepare configure_repo.sh for Docker build context
ORIG_REPO_SCRIPT="${SCRIPT_DIR}/configure_repo.sh"
if [ -f "$ORIG_REPO_SCRIPT" ]; then
    cp "$ORIG_REPO_SCRIPT" "${ORIG_REPO_SCRIPT}.bak"
fi
cp "${SCRIPT_DIR}/${REPO_SCRIPT}" configure_repo.sh
trap 'rm -f configure_repo.sh; [ -f "${ORIG_REPO_SCRIPT}.bak" ] && mv "${ORIG_REPO_SCRIPT}.bak" "${ORIG_REPO_SCRIPT}"' EXIT

BUILD_ARGS="--build-arg OS=${OS}"
BUILD_ARGS="$BUILD_ARGS --build-arg OS_FAMILY=${OS_FAMILY}"
BUILD_ARGS="$BUILD_ARGS --build-arg NPU_TYPE=${NPU_TYPE_LOWER}"
BUILD_ARGS="$BUILD_ARGS --build-arg PYTHON_VERSION=${PYTHON_VERSION}"
BUILD_ARGS="$BUILD_ARGS --build-arg TORCH_VERSION=${TORCH_VERSION}"
BUILD_ARGS="$BUILD_ARGS --build-arg TORCH_NPU_VERSION=${TORCH_NPU_VERSION}"
BUILD_ARGS="$BUILD_ARGS --build-arg NUMPY_VERSION=${NUMPY_VERSION}"
BUILD_ARGS="$BUILD_ARGS --build-arg MINDSPEED_BRANCH=${MINDSPEED_BRANCH}"
BUILD_ARGS="$BUILD_ARGS --build-arg MEGATRON_BRANCH=${MEGATRON_BRANCH}"
BUILD_ARGS="$BUILD_ARGS --build-arg MINDSPEED_LLM_BRANCH=${MINDSPEED_LLM_BRANCH}"
BUILD_ARGS="$BUILD_ARGS --build-arg VLLM_VERSION=${VLLM_VERSION}"
BUILD_ARGS="$BUILD_ARGS --build-arg VLLM_ASCEND_VERSION=${VLLM_ASCEND_VERSION}"
BUILD_ARGS="$BUILD_ARGS --build-arg VERL_VERSION=${VERL_VERSION}"

if [ -n "$BASE_IMAGE" ]; then
    BUILD_ARGS="$BUILD_ARGS --build-arg BASE_IMAGE=${BASE_IMAGE}"
else
    BUILD_ARGS="$BUILD_ARGS --build-arg BASE_IMAGE_VERSION=${BASE_IMAGE_VERSION}"
fi

echo "=========================================="
echo "MindSpeed CI Docker Build Configuration"
echo "=========================================="
echo "NPU Type:            ${NPU_TYPE_LOWER}"
echo "OS:                  ${OS} (${OS_FAMILY})"
echo "CPU Architecture:    ${ARCH_NAME}"
echo "Image Name:          ${IMAGE_NAME}"
echo "CANN Version:        ${BASE_IMAGE_VERSION}"
if [ -n "$BASE_IMAGE" ]; then
    echo "Base Image:          ${BASE_IMAGE}"
fi
echo "PyTorch Version:     ${TORCH_VERSION}"
echo "torch_npu Version:   ${TORCH_NPU_VERSION}"
echo "NumPy Version:       ${NUMPY_VERSION}"
echo "MindSpeed Ref:       ${MINDSPEED_BRANCH}"
echo "Megatron-LM Ref:     ${MEGATRON_BRANCH}"
echo "MindSpeed-LLM Ref:   ${MINDSPEED_LLM_BRANCH}"
echo "vLLM Version:        ${VLLM_VERSION}"
echo "vLLM-ascend Version: ${VLLM_ASCEND_VERSION}"
echo "verl Version:        ${VERL_VERSION}"
echo "No Cache:            ${NO_CACHE:-No}"
echo "=========================================="

set +e
docker build \
    -t "$IMAGE_NAME" \
    -f "$DOCKERFILE" \
    $BUILD_ARGS \
    $NO_CACHE \
    --network=host \
    .
BUILD_RESULT=$?
set -e

if [ $BUILD_RESULT -eq 0 ]; then
    echo "=========================================="
    echo "Build Complete!"
    echo "Image: ${IMAGE_NAME}"
    echo "=========================================="
    exit 0
fi

echo "=========================================="
echo "Build Failed!"
echo "=========================================="
if [ "$CLEANUP_ON_FAIL" = true ]; then
    cleanup_dangling
fi
exit $BUILD_RESULT
