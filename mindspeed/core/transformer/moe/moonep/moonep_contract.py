# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared MoonEP configuration checks with explicit synchronous/FB admission."""

from __future__ import annotations


def moonep_enabled(args) -> bool:
    """Return whether the Flex dispatcher selected the MoonEP backend."""
    return (
        getattr(args, "moe_token_dispatcher_type", None) == "flex"
        and getattr(args, "moe_flex_dispatcher_backend", None) == "moonep"
    )


def _enabled(args, name, default=False):
    value = getattr(args, name, default)
    if isinstance(value, str):
        disabled_values = {"", "disable", "disabled", "false", "none", "off"}
        return value.strip().lower() not in disabled_values
    return bool(value)


def is_builtin_int(value) -> bool:
    """Return True only for exact built-in ints (bool excluded)."""
    return type(value) is int  # pylint: disable=unidiomatic-typecheck


MOONEP_TRANSPORT_OPS = ("dispatch", "combine", "prefetch", "grad_reduce")


def moonep_transport_options(args):
    """Resolve fixed per-operation transport choices; missing fields mean MTE."""
    options = {}
    for operation in MOONEP_TRANSPORT_OPS:
        name = f"moonep_{operation}_use_udma"
        value = getattr(args, name, False)
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a bool")
        options[f"{operation}_use_udma"] = value
    return options


def sequence_parallel_size(args) -> int:
    """Return the Attention-TP sequence split, independent of expert TP."""
    tp = int(getattr(args, "tensor_model_parallel_size", 1))
    if tp <= 0:
        raise ValueError("tensor model parallel size must be positive")
    sp = _enabled(args, "sequence_parallel")
    if tp > 1 and not sp:
        raise ValueError("TP > 1 requires sequence_parallel for MoonEP")
    return tp if sp else 1


def validate_moonep_args(args, *, for_fb_overlap=False) -> None:
    """Keep shared restrictions; let FB own its overlap and recompute policy."""
    if not moonep_enabled(args):
        return
    moonep_transport_options(args)
    errors = []
    ep = int(getattr(args, "expert_model_parallel_size", 1))
    # Raw Core args own num_experts; TransformerConfig owns num_moe_experts.
    # Original MA may carry both, so never silently prefer a conflicting value.
    counts = [getattr(args, name, None) for name in ("num_experts", "num_moe_experts")]
    counts = [value for value in counts if value is not None]
    experts = 0
    if any(not is_builtin_int(value) for value in counts):
        errors.append("num_experts/num_moe_experts must be integers (not bool, float, or string)")
    elif len(counts) == 2 and counts[0] != counts[1]:
        errors.append("conflicting num_experts and num_moe_experts")
    elif counts:
        experts = counts[0]
    if ep <= 1 or experts <= 0 or experts % ep:
        errors.append("EP must be >1 and num_moe_experts must be positive and divisible by EP")
    if int(getattr(args, "expert_tensor_parallel_size", 1)) != 1:
        errors.append("expert tensor parallel size must be 1")
    try:
        sequence_parallel_size(args)
    except ValueError as exc:
        errors.append(str(exc))
    if not _enabled(args, "bf16") or _enabled(args, "fp16"):
        errors.append("activation and expert weights must use BF16")
    # Feature validation sees raw args and original MA's TransformerConfig
    # post-init; runtime initialization sees get_full_args(). A config does not
    # itself own the optimizer setting, so validate it only when propagated.
    use_distributed_optimizer = getattr(args, "use_distributed_optimizer", None)
    if use_distributed_optimizer is not None and not bool(use_distributed_optimizer):
        errors.append("distributed optimizer is required")
    if not _enabled(args, "moe_grouped_gemm"):
        errors.append("moe_grouped_gemm must be enabled")
    if _enabled(args, "moe_single_grouped_weight"):
        errors.append("moe_single_grouped_weight must be false (per-expert checkpoint schema)")
    if _enabled(args, "add_bias_linear"):
        errors.append("grouped expert bias is unsupported")
    # This expert-only MS flag is propagated by original MA into configs.
    # It is not an alias for Core's global gradient_accumulation_fusion flag.
    if not _enabled(args, "gemm_gradient_accumulation_fusion"):
        errors.append("gemm_gradient_accumulation_fusion must be enabled")
    if _enabled(args, "moe_shared_expert_overlap"):
        errors.append("shared expert overlap must be disabled")
    if _enabled(args, "moe_apply_probs_on_input"):
        errors.append("moe_apply_probs_on_input is not adapted; MoonEP applies probabilities after SwiGLU")
    if getattr(args, "moe_expert_capacity_factor", None) is not None:
        errors.append("moe_expert_capacity_factor must be None; MoonEP requires dropless Top-K routing")
    if _enabled(args, "moe_pad_expert_input_to_capacity"):
        errors.append("moe_pad_expert_input_to_capacity must be disabled")
    for name in (
        "overlap_moe_expert_parallel_comm",
        "overlap_param_gather",
        "overlap_param_gather_with_optimizer_step",
        "moe_fb_overlap",
        "moe_enable_fb_overlap",
        "moe_zero_memory",
        "use_cuda_graphs",
        "fp8",
        "fp4",
    ):
        if for_fb_overlap and name in ("moe_fb_overlap", "moe_enable_fb_overlap"):
            continue
        if _enabled(args, name):
            errors.append(f"{name} is unsupported by synchronous MoonEP v1")
    for name in (
        "moe_permute_fusion",
        "moe_token_dispatcher_fused_permute",
        "use_fused_moe_token_permute_and_unpermute",
    ):
        if _enabled(args, name):
            errors.append(f"{name} must be disabled")
    recompute_modules = tuple(getattr(args, "recompute_modules", ()) or ())
    # Full checkpoint's no-grad forward retires its plan; replay creates the
    # exact plan consumed by backward. Output-discarding selective MoE
    # checkpointing has a different lifetime and remains unsupported.
    if "moe_act" in recompute_modules:
        errors.append("selective moe_act recompute is unsupported")
    if _enabled(args, "moe_enable_moonep"):
        errors.append("legacy moe_enable_moonep is removed; use flex + moonep")
    recompute = getattr(args, "recompute_granularity", None)
    # FB retains its fixed policy in moonep_fb_overlap.config_validation.
    if recompute and not for_fb_overlap:
        if recompute != "full":
            errors.append("MoonEP recompute supports only full granularity")
        else:
            if getattr(args, "recompute_method", None) not in ("uniform", "block"):
                errors.append("MoonEP full recompute requires uniform or block method")
            layers = getattr(args, "recompute_num_layers", None)
            if not is_builtin_int(layers) or layers <= 0:
                errors.append("MoonEP full recompute requires positive integer recompute_num_layers")
            # Core owns PP/VPP scheduling, CP slicing, saved-activation TP
            # partitioning and per-microbatch checkpoint selection. Preserve
            # its validation rather than imposing MoonEP-only topology limits.
    for name in ("use_te_activation", "use_te_activation_func"):
        if _enabled(args, name):
            errors.append(f"{name} is not adapted for the plain SwiGLU profile")
    if getattr(args, "moe_mlp_glu_interleave_size", None) is not None:
        errors.append("moe_mlp_glu_interleave_size is not adapted")
    if hasattr(args, "gated_linear_unit") and not args.gated_linear_unit:
        errors.append("gated_linear_unit is required")
    if getattr(args, "activation_func_clamp_value", None) is not None:
        errors.append("activation_func_clamp_value is not adapted")
    if float(getattr(args, "glu_linear_offset", 0) or 0) != 0:
        errors.append("glu_linear_offset is not adapted")
    if errors:
        raise ValueError("invalid MoonEP L+B configuration: " + "; ".join(errors))
