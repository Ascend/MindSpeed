# Copyright 2025 Huawei Technologies Co., Ltd.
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
import inspect
from logging import getLogger
from functools import wraps
from dataclasses import make_dataclass, field

from mindspeed.args_utils import get_full_args
from mindspeed.features_manager.features_manager import MindSpeedFeaturesManager

LOG = getLogger(__name__)


def extra_args_provider_decorator(extra_args_provider):
    """Make a extra args parser  for megatron."""

    @wraps(extra_args_provider)
    def wrapper(parser):
        if extra_args_provider is not None:
            parser = extra_args_provider(parser)
        MindSpeedFeaturesManager.register_features_args(parser)
        return parser

    return wrapper


def parse_args_wrapper(parse_args):
    """Decorate parse_args function of megatron."""

    @wraps(parse_args)
    def wrapper(extra_args_provider=None, ignore_unknown_args=False):
        decorated_provider = extra_args_provider_decorator(extra_args_provider)
        return parse_args(decorated_provider, ignore_unknown_args)

    return wrapper


def validate_args_wrapper(validate_args):
    """A decorator for megatron arguments validation function."""

    @wraps(validate_args)
    def wrapper(args, defaults=None):
        if defaults is None:
            defaults = {}
        # make prev validation and copy some args.
        MindSpeedFeaturesManager.pre_validate_features_args(args)

        # make megatron args validation then restore args that are copied.
        args = validate_args(args, defaults)

        # make post validation after megatron validation.
        MindSpeedFeaturesManager.post_validate_features_args(args=args)

        MindSpeedFeaturesManager.validate_features_args(args=args)

        # _print_args is patched, so it has three arguments.
        from megatron.training.arguments import _print_args
        _print_args("arguments", args, True)

        return args

    return wrapper


def print_args_wrapper(fn):
    """Print arguments only from the post-validation call to _print_args."""

    @wraps(fn)
    def wrapper(title, args, after_validate=False):
        if after_validate:
            fn(title, args)

    return wrapper


def transformer_config_post_init_wrapper(fn):
    """Wrap ``TransformerConfig.__post_init__`` to run MindSpeed feature pre/post validation."""

    @wraps(fn)
    def wrapper(self):
        # make prev validation and copy some args.
        MindSpeedFeaturesManager.pre_validate_features_args(self)

        fn(self)

        MindSpeedFeaturesManager.post_validate_features_args(args=self)

        MindSpeedFeaturesManager.validate_features_args(args=self)

    return wrapper


def transformer_config_init_wrapper(fn):
    """Wrap ``TransformerConfig.__init__`` to accept unknown distributed args as dataclass fields."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        known_config = {}
        unknown_config = {}
        full_args = vars(get_full_args()).copy()
        full_args.update(dict(kwargs))

        config_key = inspect.signature(self.__class__).parameters
        for key, value in full_args.items():
            if key in config_key:
                known_config[key] = value
            else:
                unknown_config[key] = value

        fields = []
        for key, value in unknown_config.items():
            if not hasattr(self, key):
                fields.append((str(key), type(value), field(init=False)))
        self.__class__ = make_dataclass(self.__class__.__name__, fields=fields, bases=(self.__class__,))
        for key, value in unknown_config.items():
            if not hasattr(self, key):
                setattr(self, key, value)
        fn(self, *args, **known_config)

    return wrapper


def transformer_config_init_subclass(cls, **kwargs):
    """Classmethod hook that adds unknown distributed args as fields to TransformerConfig subclasses."""

    mutable_types = (list, dict, set, bytearray)
    unknown_config = {}
    full_args = vars(get_full_args()).copy()
    full_args.update(kwargs)

    config_key = inspect.signature(cls).parameters
    for key, value in full_args.items():
        if key not in config_key:
            unknown_config[key] = value

    for key, value in unknown_config.items():
        if not hasattr(cls, key):
            cls.__annotations__[key] = type(value)
            value = field(default_factory=value) if callable(value) and not isinstance(value, type) else value
            if callable(value) and not isinstance(value, type):
                value = field(default_factory=value)
            elif type(value) in mutable_types:
                value = field(default_factory=lambda: value)
            else:
                value = value
            setattr(cls, key, value)
