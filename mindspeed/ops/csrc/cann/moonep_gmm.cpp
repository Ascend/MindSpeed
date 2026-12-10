// Copyright 2024 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <torch/extension.h>
#include <algorithm>
#include <c10/core/StreamGuard.h>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits.h>
#include <memory>
#include <mutex>
#include <map>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <thread>
#include <utility>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include "inc/aclnn_common.h"

namespace moonep_standard {
using Run = int (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);
using V5Query = int (*)(const aclTensorList *, const aclTensorList *, const aclTensorList *, const aclTensorList *,
    const aclTensorList *, const aclTensorList *, const aclTensorList *, const aclTensorList *, const aclTensor *,
    const aclTensorList *, const aclTensorList *, const aclTensorList *, int64_t, int64_t, int64_t, int64_t,
    aclIntArray *, aclTensorList *, aclTensorList *, aclTensorList *, uint64_t *, aclOpExecutor **);
using AddQuery = int (*)(const aclTensor *, const aclTensor *, const aclTensor *, aclTensor *, bool, bool, int64_t,
    int64_t, uint64_t *, aclOpExecutor **);

std::string canonical(const char *value) {
    TORCH_CHECK(value && value[0] == '/', "MoonEP requires an absolute standard library path");
    char resolved[PATH_MAX];
    TORCH_CHECK(realpath(value, resolved), "cannot resolve standard library: ", value);
    struct stat st;
    TORCH_CHECK(stat(resolved, &st) == 0 && S_ISREG(st.st_mode), "standard library is not a regular file");
    const std::string path(resolved);
    TORCH_CHECK(path.find("cust") == std::string::npos, "custom opapi libraries are forbidden");
    return path;
}

struct Library {
    std::string selection;
    std::string path;
    std::string dependencies;
    std::set<std::string> allowed;
    std::vector<void *> handles;
    std::map<std::string, std::string> owners;
    V5Query v5_query = nullptr;
    Run v5_run = nullptr;
    AddQuery add_query = nullptr;
    Run add_run = nullptr;
    _aclCreateTensor create_tensor = nullptr;
    _aclDestroyTensor destroy_tensor = nullptr;
    _aclCreateTensorList create_list = nullptr;
    _aclDestroyTensorList destroy_list = nullptr;
    InitHugeMemThreadLocal init_memory = nullptr;
    UnInitHugeMemThreadLocal uninit_memory = nullptr;
    ReleaseHugeMem release_memory = nullptr;

    Library() {
        const char *selected = std::getenv("MINDSPEED_MOONEP_OPAPI");
        selection = selected ? selected : "";
        path = canonical(selection.c_str());
        TORCH_CHECK(path.substr(path.find_last_of('/') + 1) == "libopapi.so", "select standard libopapi.so");
        const char *raw = std::getenv("MINDSPEED_MOONEP_OPAPI_DEPENDENCIES");
        dependencies = raw ? raw : "";
        allowed.insert(path);
        std::stringstream parts(dependencies);
        std::string item;
        while (std::getline(parts, item, ':')) {
            TORCH_CHECK(!item.empty(), "empty standard dependency path");
            const auto dependency = canonical(item.c_str());
            TORCH_CHECK(allowed.insert(dependency).second, "duplicate standard dependency");
            void *handle = dlopen(dependency.c_str(), RTLD_NOW | RTLD_LOCAL);
            TORCH_CHECK(handle, "cannot load declared standard dependency: ", dependency);
            handles.push_back(handle);
        }
        TORCH_CHECK(dependencies.empty() || dependencies.back() != ':', "empty standard dependency path");
        void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        TORCH_CHECK(handle, "cannot load selected standard libopapi.so");
        handles.insert(handles.begin(), handle);
        // Publish this process-lifetime owner only after the entire fixed ABI
        // has been resolved and each symbol's actual provider has been checked.
        v5_query = symbol<V5Query>("aclnnGroupedMatmulV5GetWorkspaceSize", true);
        v5_run = symbol<Run>("aclnnGroupedMatmulV5", true);
        add_query = symbol<AddQuery>("aclnnGroupedMatmulAddV2GetWorkspaceSize", true);
        add_run = symbol<Run>("aclnnGroupedMatmulAddV2", true);
        create_tensor = symbol<_aclCreateTensor>("aclCreateTensor");
        destroy_tensor = symbol<_aclDestroyTensor>("aclDestroyTensor");
        create_list = symbol<_aclCreateTensorList>("aclCreateTensorList");
        destroy_list = symbol<_aclDestroyTensorList>("aclDestroyTensorList");
        init_memory = symbol<InitHugeMemThreadLocal>("InitHugeMemThreadLocal");
        uninit_memory = symbol<UnInitHugeMemThreadLocal>("UnInitHugeMemThreadLocal");
        release_memory = symbol<ReleaseHugeMem>("ReleaseHugeMem");
    }

    void unchanged() const {
        const char *selected = std::getenv("MINDSPEED_MOONEP_OPAPI");
        const char *raw = std::getenv("MINDSPEED_MOONEP_OPAPI_DEPENDENCIES");
        TORCH_CHECK(selection == (selected ? selected : "") && dependencies == (raw ? raw : ""),
            "MoonEP standard library selection changed");
    }

    template <class F> F symbol(const char *name, bool operation = false) {
        void *address = nullptr;
        for (auto handle : handles) {
            address = dlsym(handle, name);
            if (address) {
                break;
            }
        }
        TORCH_CHECK(address, "missing standard symbol: ", name);
        Dl_info info{};
        TORCH_CHECK(dladdr(address, &info) && info.dli_fname, "missing symbol owner: ", name);
        const auto owner = canonical(info.dli_fname);
        TORCH_CHECK(operation ? owner == path : allowed.count(owner) == 1, "undeclared standard symbol owner: ", name,
            " at ", owner);
        owners[name] = owner;
        return reinterpret_cast<F>(address);
    }
};

Library &library() {
    // Library handles deliberately remain loaded while any failed call may own
    // an executor or device-visible descriptor from that library.
    static auto *value = new Library();
    value->unchanged();
    return *value;
}

std::map<std::string, std::string> backend_info() { return library().owners; }

struct Call {
    Library *owner = nullptr; // Library and its validated handles outlive every Call.
    // Captured by value until the TorchNPU task has submitted.
    std::function<void(Call &, uint64_t &)> prepare;
    at::Tensor workspace;
    bool defer_backing = false;
    std::vector<c10::Storage> operands;
    std::shared_ptr<Call> next_failed;
    bool retained_on_failure = false;
    std::vector<aclTensor *> descriptors;
    std::vector<aclTensorList *> lists;
    aclOpExecutor *executor = nullptr;

    aclTensor *tensor(const at::Tensor &value) {
        TORCH_CHECK(!value.unsafeGetTensorImpl()->is_wrapped_number(), "wrapped scalars are forbidden");
        TORCH_CHECK(at_npu::native::get_npu_format(value) == ACL_FORMAT_ND, "MoonEP tensors must be ND");
        auto storage = value.storage();
        const int64_t storage_size = storage.nbytes() / value.element_size();
        auto descriptor = owner->create_tensor(value.sizes().data(), value.dim(),
            kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(value.scalar_type())], value.strides().data(),
            value.storage_offset(), ACL_FORMAT_ND, &storage_size, 1, const_cast<void *>(storage.data()));
        TORCH_CHECK(descriptor, "aclCreateTensor failed");
        descriptors.push_back(descriptor);
        if (defer_backing) {
            operands.push_back(std::move(storage));
        }
        return descriptor;
    }

    aclTensorList *list(const std::vector<at::Tensor> &values) {
        std::vector<const aclTensor *> items;
        for (const auto &value : values) {
            items.push_back(tensor(value));
        }
        auto result = owner->create_list(items.data(), items.size());
        TORCH_CHECK(result, "aclCreateTensorList failed");
        lists.push_back(result);
        // Fixed opbase aclDestroyTensorList destroys its element descriptors.
        // Transfer only after successful list creation; failed construction
        // leaves the individual descriptors owned by this Call.
        descriptors.resize(descriptors.size() - items.size());
        return result;
    }

    void release_descriptors() {
        auto &lib = *owner;
        while (!lists.empty()) {
            TORCH_CHECK(lib.destroy_list(lists.back()) == 0, "aclDestroyTensorList failed");
            lists.pop_back();
        }
        while (!descriptors.empty()) {
            TORCH_CHECK(lib.destroy_tensor(descriptors.back()) == 0, "aclDestroyTensor failed");
            descriptors.pop_back();
        }
    }
};

bool failed = false;
std::exception_ptr submission_error;

std::vector<std::pair<aclrtStream, at::Tensor>> &pending_workspaces() {
    // Device backing with unknown completion stays allocated until process exit.
    static auto *value = new std::vector<std::pair<aclrtStream, at::Tensor>>();
    return *value;
}

std::mutex &owner_mutex() {
    static auto *value = new std::mutex();
    return *value;
}

void check_failure() {
    if (submission_error) {
        std::rethrow_exception(submission_error);
    }
    TORCH_CHECK(!failed, "MoonEP standard compute owner is failed; process restart required");
}

struct FbBacking {
    aclrtStream stream = nullptr;
    std::thread::id thread;
    std::vector<c10::Storage> foreign;

    void track(const c10::Storage &storage, c10_npu::NPUStream current) {
        const auto &data = storage.data_ptr();
        if (!data.get()) {
            return;
        }
        auto *allocator = c10_npu::NPUCachingAllocator::get();
        if (data.get_deleter() == allocator->raw_deleter()) {
            allocator->recordStream(data, current);
        } else if (std::none_of(foreign.begin(), foreign.end(),
                       [&](const c10::Storage &other) { return other.is_alias_of(storage); })) {
            foreign.push_back(storage);
        }
    }
};

FbBacking &fb_backing() {
    // A failed segment leaves foreign storage here until the worker exits.
    static auto *value = new FbBacking();
    return *value;
}

void begin_fb_backing() {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    std::lock_guard<std::mutex> lock(owner_mutex());
    check_failure();
    auto &backing = fb_backing();
    TORCH_CHECK(stream && !backing.stream && backing.foreign.empty(), "MoonEP FB backing scope is not idle");
    backing.stream = stream;
    backing.thread = std::this_thread::get_id();
}

pybind11::object take_fb_backing() {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    std::lock_guard<std::mutex> lock(owner_mutex());
    check_failure();
    auto &backing = fb_backing();
    TORCH_CHECK(stream == backing.stream && backing.thread == std::this_thread::get_id(),
        "MoonEP FB backing scope changed thread or stream");
    pybind11::object result = pybind11::none();
    if (!backing.foreign.empty()) {
        using StorageList = std::vector<c10::Storage>;
        auto storage = std::make_unique<StorageList>();
        auto pin = pybind11::capsule(storage.get(), [](void *ptr) { delete static_cast<StorageList *>(ptr); });
        storage.release()->swap(backing.foreign);
        result = std::move(pin);
    }
    backing.stream = nullptr;
    backing.thread = {};
    return result;
}

void retain_failed_call(const std::shared_ptr<Call> &call) {
    // A failed launch can still own device work. Keep its backing until exit.
    static auto *retained = new std::shared_ptr<Call>();
    if (!call->retained_on_failure) {
        call->retained_on_failure = true;
        call->next_failed = *retained;
        *retained = call;
    }
    if (!submission_error) {
        submission_error = std::current_exception();
    }
    failed = true;
}

uint64_t stream_handle(bool drain) {
    auto current = c10_npu::getCurrentNPUStream();
    {
        std::lock_guard<std::mutex> lock(owner_mutex());
        check_failure();
    }
    try {
        // Drop the lock while the TorchNPU worker might publish a failure.
        auto stream = current.stream(drain);
        std::lock_guard<std::mutex> lock(owner_mutex());
        check_failure();
        return reinterpret_cast<uintptr_t>(stream);
    } catch (...) {
        std::lock_guard<std::mutex> lock(owner_mutex());
        if (submission_error) {
            std::rethrow_exception(submission_error);
        }
        failed = true;
        throw;
    }
}

void abort_submissions() {
    std::lock_guard<std::mutex> lock(owner_mutex());
    failed = true;
}

pybind11::tuple take_workspaces() {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    std::lock_guard<std::mutex> lock(owner_mutex());
    check_failure();
    auto &pending = pending_workspaces();
    pybind11::tuple workspaces(pending.size());
    for (size_t index = 0; index < pending.size(); ++index) {
        TORCH_CHECK(pending[index].first == stream, "MoonEP workspace belongs to a different stream");
        workspaces[index] = pybind11::cast(pending[index].second);
    }
    pending.clear();
    return workspaces;
}

void release_huge_memory_on_error(Library &lib) noexcept {
    try {
        lib.release_memory(nullptr, false);
    } catch (...) {
    }
}

template <class Query> void execute(const at::Tensor &input, const char *operation, Run Library::*run, Query query) {
    auto current = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(input.device().index() == current.device_index(), "wrong current NPU device");
    auto stream = current.stream(false);
    auto call = std::make_shared<Call>();
    call->owner = &library();
    call->prepare = std::move(query);
    {
        std::lock_guard<std::mutex> lock(owner_mutex());
        check_failure();
        const auto &backing = fb_backing();
        if (backing.stream) {
            TORCH_CHECK(backing.stream == stream && backing.thread == std::this_thread::get_id(),
                "MoonEP FB backing scope changed thread or stream");
            call->defer_backing = true;
        }
    }
    auto &lib = *call->owner;
    bool host_tls = false;
    bool enqueue_attempted = false;
    try {
        // Like TorchNPU V1, keep Init/UnInit on the submitter and
        // ReleaseHugeMem in the handler after the ACLNN launch.
        TORCH_CHECK(lib.init_memory(nullptr, false) == 0, "InitHugeMemThreadLocal failed");
        host_tls = true;
        uint64_t bytes = 0;
        call->prepare(*call, bytes);
        TORCH_CHECK(call->executor, "standard workspace query returned a null executor");
        TORCH_CHECK(bytes <= static_cast<uint64_t>(INT64_MAX), "workspace size overflow");
        if (bytes) {
            call->workspace = at::empty({static_cast<int64_t>(bytes)}, input.options().dtype(at::kByte));
        }
        if (call->defer_backing) {
            std::lock_guard<std::mutex> lock(owner_mutex());
            auto &backing = fb_backing();
            for (const auto &storage : call->operands) {
                backing.track(storage, current);
            }
            if (call->workspace.defined()) {
                backing.track(call->workspace.storage(), current);
            }
            // The handler captures the Call through submission. After that
            // the allocator follows Q1 and the scope owns foreign storage.
            call->operands.clear();
        }
        auto handler = [call, current, stream, run, operation, bytes]() -> int {
            try {
                {
                    std::lock_guard<std::mutex> lock(owner_mutex());
                    check_failure();
                }
                c10::StreamGuard guard(current.unwrap());
                auto &lib = *call->owner;
                try {
                    auto *workspace = call->workspace.defined() ? call->workspace.data_ptr() : nullptr;
                    TORCH_CHECK((lib.*run)(workspace, bytes, call->executor, stream) == 0,
                        "standard operator launch failed: ", operation);
                    call->release_descriptors();
                } catch (...) {
                    release_huge_memory_on_error(lib);
                    throw;
                }
                lib.release_memory(nullptr, false);
                return 0;
            } catch (...) {
                std::lock_guard<std::mutex> lock(owner_mutex());
                retain_failed_call(call);
                return 1;
            }
        };
        enqueue_attempted = true;
        at_npu::native::OpCommand::RunOpApiV2(operation, handler, false);
        host_tls = false;
        lib.uninit_memory(nullptr, false);
        std::lock_guard<std::mutex> lock(owner_mutex());
        check_failure(); // Also covers inline execution and a fast worker failure.
        if (!call->defer_backing && call->workspace.defined()) {
            pending_workspaces().emplace_back(stream, call->workspace);
        }
    } catch (...) {
        if (!enqueue_attempted) {
            try {
                call->release_descriptors();
            } catch (...) {
            }
            if (host_tls) {
                release_huge_memory_on_error(lib);
            }
        }
        if (host_tls) {
            try {
                lib.uninit_memory(nullptr, false);
            } catch (...) {
            }
        }
        std::lock_guard<std::mutex> lock(owner_mutex());
        retain_failed_call(call);
        throw;
    }
}

void metadata(const at::Tensor &value, const at::Tensor &reference) {
    TORCH_CHECK(value.device() == reference.device() && value.device().type() == c10::DeviceType::PrivateUse1,
        "MoonEP tensors must use one NPU device");
    TORCH_CHECK(!value.requires_grad(), "MoonEP standard compute requires detached aliases");
    TORCH_CHECK(!value.is_neg() && !value.is_conj(), "lazy negative/conjugate views are forbidden");
    TORCH_CHECK(value.storage_offset() >= 0, "negative storage offset");
    int64_t last = value.storage_offset();
    for (int64_t dim = 0; dim < value.dim(); ++dim) {
        TORCH_CHECK(value.stride(dim) >= 0, "negative strides are forbidden");
        if (value.size(dim)) {
            last += (value.size(dim) - 1) * value.stride(dim);
        }
    }
    TORCH_CHECK(!value.numel() || static_cast<uint64_t>(last + 1) <= value.storage().nbytes() / value.element_size(),
        "Tensor view exceeds its backing");
}

void disjoint(const at::Tensor &out, const at::Tensor &input) {
    if (!out.numel() || !input.numel()) {
        return;
    }
    const auto begin = reinterpret_cast<uintptr_t>(out.data_ptr());
    const auto other = reinterpret_cast<uintptr_t>(input.data_ptr());
    TORCH_CHECK(
        begin + out.numel() * out.element_size() <= other || other + input.numel() * input.element_size() <= begin,
        "MoonEP output aliases an input");
}
}

at::Tensor npu_gmm_v5_out(
    const at::Tensor &x, const std::vector<at::Tensor> &weight, const at::Tensor &out, const at::Tensor &group_list) {
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "npu_gmm_v5_out requires BF16 x");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16, "npu_gmm_v5_out requires BF16 out");
    TORCH_CHECK(group_list.scalar_type() == at::kLong && group_list.dim() == 1,
        "npu_gmm_v5_out requires a 1-D INT64 group count tensor");
    TORCH_CHECK(!weight.empty() && weight.size() == static_cast<size_t>(group_list.size(0)),
        "weight refs and group counts must have the same non-zero length");
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && group_list.is_contiguous(),
        "npu_gmm_v5_out forbids implicit contiguous/copy fallbacks");
    for (size_t index = 0; index < weight.size(); ++index) {
        TORCH_CHECK(weight[index].scalar_type() == at::kBFloat16, "every weight ref must be BF16");
        TORCH_CHECK(weight[index].is_contiguous() ||
                (weight[index].dim() == 2 && weight[index].stride(0) == 1 &&
                    weight[index].stride(1) == weight[index].size(0)),
            "every weight ref must be contiguous or a zero-copy 2-D transpose view");
    }

    TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && x.size(0) == out.size(0), "V5 requires matching token matrices");
    moonep_standard::metadata(x, x);
    moonep_standard::metadata(out, x);
    moonep_standard::metadata(group_list, x);
    moonep_standard::disjoint(out, x);
    moonep_standard::disjoint(out, group_list);
    for (const auto &item : weight) {
        moonep_standard::metadata(item, x);
        TORCH_CHECK(item.dim() == 2 && item.size(0) == x.size(1) && item.size(1) == out.size(1),
            "V5 weight ref shape mismatch");
        moonep_standard::disjoint(out, item);
    }
    moonep_standard::execute(x, "aclnnGroupedMatmulV5", &moonep_standard::Library::v5_run,
        [x, weight, out, group_list](moonep_standard::Call &call, uint64_t &bytes) {
            auto inputs = call.list({x});
            auto weights = call.list(weight);
            auto outputs = call.list({out});
            auto groups = call.tensor(group_list);
            TORCH_CHECK(call.owner->v5_query(inputs, weights, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            groups, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, outputs, nullptr, nullptr, &bytes,
                            &call.executor) == 0,
                "GroupedMatmulV5 workspace query failed");
        });
    return out;
}

at::Tensor npu_grouped_matmul_add_fp32_out(
    const at::Tensor &dy, const at::Tensor &x, const at::Tensor &scratch, const at::Tensor &prefix) {
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && dy.scalar_type() == at::kBFloat16, "AddV2 requires BF16 x and dy");
    TORCH_CHECK(x.dim() == 2 && dy.dim() == 2 && x.size(0) == dy.size(0), "AddV2 token matrix mismatch");
    TORCH_CHECK(prefix.scalar_type() == at::kLong && prefix.dim() == 1 && prefix.numel() > 0,
        "AddV2 requires an INT64 prefix vector");
    TORCH_CHECK(scratch.scalar_type() == at::kFloat && scratch.dim() == 3 && scratch.size(0) == prefix.numel() &&
            scratch.size(1) == dy.size(1) && scratch.size(2) == x.size(1),
        "AddV2 requires FP32 scratch[G,O,I]");
    for (const auto &item : {x, dy, scratch, prefix}) {
        moonep_standard::metadata(item, x);
        TORCH_CHECK(item.is_contiguous(), "AddV2 forbids implicit copies");
    }
    for (const auto &item : {x, dy, prefix}) {
        moonep_standard::disjoint(scratch, item);
    }
    moonep_standard::execute(x, "aclnnGroupedMatmulAddV2", &moonep_standard::Library::add_run,
        [dy, x, scratch, prefix](moonep_standard::Call &call, uint64_t &bytes) {
            auto grad = call.tensor(dy);
            auto input = call.tensor(x);
            auto groups = call.tensor(prefix);
            auto output = call.tensor(scratch);
            TORCH_CHECK(
                call.owner->add_query(grad, input, groups, output, true, false, 2, 0, &bytes, &call.executor) == 0,
                "GroupedMatmulAddV2 workspace query failed");
        });
    return scratch;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("npu_gmm_v5_out", &npu_gmm_v5_out, "GroupedMatmulV5 with caller-owned output");
    m.def("npu_grouped_matmul_add_fp32_out", &npu_grouped_matmul_add_fp32_out,
        "BF16 grouped producer into caller-owned FP32 full-G scratch");
    m.def("moonep_standard_backend_info", &moonep_standard::backend_info);
    m.def("moonep_standard_stream_handle", &moonep_standard::stream_handle);
    m.def("moonep_standard_abort_submissions", &moonep_standard::abort_submissions);
    m.def("moonep_standard_take_workspace_tensors", &moonep_standard::take_workspaces);
    m.def("moonep_standard_begin_fb_backing", &moonep_standard::begin_fb_backing);
    m.def("moonep_standard_take_fb_backing", &moonep_standard::take_fb_backing);
}
