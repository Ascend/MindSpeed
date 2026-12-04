# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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

"""TransformerEngine NPU patches.

Provides NPU-specific wrappers for TransformerEngine-related functions:
  - FP8 recipe with HiF8 format support
  - FP4 recipes with MXFP4 and W4A16 support
"""

from dataclasses import replace
from functools import wraps

from megatron.core.transformer.transformer_config import TransformerConfig

HAVE_TE = False
try:
    import transformer_engine  # pylint: disable=W0611

    HAVE_TE = True
except (ImportError, ModuleNotFoundError):
    pass


def get_fp8_recipe_wrapper(fn):
    """Wrap get_fp8_recipe to support MindSpeed/TENPU recipe extensions."""

    @wraps(fn)
    def wrapper(config: TransformerConfig):
        fp8_recipe = getattr(config.fp8_recipe, "value", config.fp8_recipe)

        if fp8_recipe == "mxfp8" and getattr(config, "mxfp8_2d_quantization", False):
            # MXFP8 32x32 2D block quantization is exposed as a dedicated
            # boolean flag on top of --fp8-recipe mxfp8. Look up the TENPU
            # format enum by name to avoid mirroring the upstream if/elif
            # recipe-construction shape.
            format_names = {"e4m3": "E4M3", "hybrid": "HYBRID"}
            format_name = format_names.get(config.fp8)
            if format_name is None:
                raise ValueError("MXFP8 2D quantization supports E4M3 and HYBRID FP8 formats only.")
            fp8_format = getattr(transformer_engine.common.recipe.Format, format_name)
            return transformer_engine.common.recipe.MXFP8BlockScaling(
                fp8_format=fp8_format, enable_2d_quantization=True
            )

        if config.fp8 == "hif8":
            fp8_format = transformer_engine.common.recipe.Format.HIF8
            if fp8_recipe == "delayed":
                # Megatron schedules fp8_recipe="delayed" with a single outer
                # quantization context per model chunk; the recipe itself keeps
                # the independent HiF8 policy.
                if getattr(config, "qat_scope", "all") != "all":
                    raise ValueError("HiF8 recipes do not support --qat-scope.")
                return transformer_engine.common.recipe.HIF8DelayedScaling(
                    fp8_format=fp8_format,
                    amax_compute_algo=config.fp8_amax_compute_algo,
                    amax_history_len=getattr(config, "hif8_amax_history_len", 128),
                    override_linear_precision=(False, False, not config.fp8_wgrad),
                    hif8_input_margin=getattr(config, "hif8_input_margin", 11),
                    hif8_weight_margin=getattr(config, "hif8_weight_margin", 12),
                    hif8_grad_margin=getattr(config, "hif8_grad_margin", 11),
                    amax_collect_interval=getattr(config, "hif8_amax_collect_interval", 5),
                    scale_update_interval=getattr(config, "hif8_scale_update_interval", 10),
                )
            if fp8_recipe == "tensorwise":
                return transformer_engine.common.recipe.Float8CurrentScaling(
                    fp8_format=fp8_format, fp8_dpa=config.fp8_dot_product_attention
                )
            raise ValueError(
                "DelayedScaling, Float8CurrentScaling and HIF8DelayedScaling are the only supported HIF8 recipes."
            )

        return fn(config)

    return wrapper


_HIF8_CONFIG_FIELDS = (
    "hif8_amax_history_len",
    "hif8_input_margin",
    "hif8_weight_margin",
    "hif8_grad_margin",
    "hif8_amax_collect_interval",
    "hif8_scale_update_interval",
)


def core_transformer_config_from_args_wrapper(fn):
    """Propagate MindSpeed-only arguments into the model configuration."""

    @wraps(fn)
    def wrapper(args, *pos_args, **kwargs):
        config = fn(args, *pos_args, **kwargs)
        config.qat_scope = getattr(args, "qat_scope", "all")
        # TransformerConfig has no mxfp8_2d_quantization field, so copy it
        # explicitly; get_fp8_recipe consumes this attribute.
        config.mxfp8_2d_quantization = getattr(args, "mxfp8_2d_quantization", False)
        # TransformerConfig has no HiF8 fields, so copy them explicitly;
        # get_fp8_recipe consumes these attributes.
        for name in _HIF8_CONFIG_FIELDS:
            if hasattr(args, name):
                setattr(config, name, getattr(args, name))
        return config

    return wrapper


def get_fp4_recipe_wrapper(fn):
    """Wrap get_fp4_recipe to support NPU FP4 recipes."""

    @wraps(fn)
    def wrapper(config):
        fp4_recipe = getattr(config.fp4_recipe, "value", config.fp4_recipe)
        recipe_cls_name = {
            "mxfp4": "MXFP4BlockScaling",
            "w4a16": "W4A16BlockScaling",
        }.get(fp4_recipe)
        recipes = transformer_engine.common.recipe
        scope = getattr(config, "qat_scope", "all")
        if recipe_cls_name is not None:
            recipe = getattr(recipes, recipe_cls_name)()
        else:
            recipe = fn(config)
        if isinstance(recipe, recipes.ScopedRecipe):
            return replace(recipe, quantization_scope=scope)
        if scope != "all":
            raise ValueError(f"{fp4_recipe} does not support --qat-scope.")
        return recipe

    return wrapper
