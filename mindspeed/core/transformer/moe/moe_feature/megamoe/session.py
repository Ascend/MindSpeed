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

"""Process-local ownership for the MegaMoe symmetric buffer and its runtime.

One SymmBuffer per process: it registers the SHMEM symmetric heap once and serves every layer
and microbatch.
"""

import logging
import math
import os
import threading

import torch

from mindspeed.core.transformer.moe.moe_feature import parallel_state
from mindspeed.args_utils import get_full_args
from mindspeed.log_config import log_rank_0

logger = logging.getLogger(__name__)


class _MegaMoeSession:
    """Own one SymmBuffer: the SHMEM runtime plus the BF16 plan for this process."""

    def __init__(self):
        self._lock = threading.Lock()
        self._buffer = None
        self._shape = None

    @staticmethod
    def _shape_fingerprint(ep_group, num_global_experts, m, topk, k, ffn, max_recv_tokens, save_dispatched_x):
        """The named shape dimensions this one buffer is valid for."""
        ep_world = torch.distributed.get_world_size(ep_group)
        return {
            "m": m,
            "topk": topk,
            "k": k,
            "ffn": ffn,
            "num_global_experts": num_global_experts,
            "ep_world": ep_world,
            "num_local_experts": num_global_experts // ep_world,
            "max_recv_tokens": max_recv_tokens,
            "save_dispatched_x": save_dispatched_x,
        }

    def initialize(
        self,
        *,
        ep_group,
        num_global_experts: int,
        m: int,
        topk: int,
        k: int,
        ffn: int,
        max_recv_tokens: int,
        save_dispatched_x: bool,
    ):
        """Construct the one buffer, collectively, and return it.

        Idempotent for the same shape; a different shape after initialization raises.

        Args:
            ep_group (ProcessGroup): The expert-parallel process group.
            num_global_experts (int): The experts over the whole group.
            m (int): The tokens per rank.
            topk (int): The experts per token.
            k (int): The hidden size.
            ffn (int): The expert intermediate size.
            max_recv_tokens (int): The receive-row bound.
            save_dispatched_x (bool): Whether the operator keeps the dispatch output.

        Returns:
            SymmBuffer: The operator buffer of this process.
        """
        fingerprint = self._shape_fingerprint(
            ep_group, num_global_experts, m, topk, k, ffn, max_recv_tokens, save_dispatched_x
        )
        with self._lock:
            if self._buffer is not None:
                differing = {
                    key: (self._shape[key], value) for key, value in fingerprint.items() if self._shape[key] != value
                }
                if differing:
                    raise RuntimeError(
                        "MegaMoe session shape changed after initialization: "
                        f"differing={differing} as (existing, requested)"
                    )
                return self._buffer

        # The package Runtime reads its bootstrap address from the environment
        # (DEEPEP_SHMEM_ENDPOINT). Each EP group is a separate SHMEM domain, so each group
        # offsets the shared port by its smallest global rank.
        port_offset = min(torch.distributed.get_process_group_ranks(ep_group))
        endpoint = os.environ.get("DEEPEP_SHMEM_ENDPOINT")
        if not endpoint:
            raise RuntimeError("SHMEM endpoint missing: export DEEPEP_SHMEM_ENDPOINT=tcp://<NIC IP>:<unused port>")
        scheme, host_port = endpoint.split("://", 1)
        host, port = host_port.rsplit(":", 1)
        os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"{scheme}://{host}:{int(port) + port_offset}"

        from deep_ep_experimental.megamoe import SymmBuffer

        # num_shared_experts stays 0: the BF16 path has no in-operator shared expert, and this
        # feature runs the shared expert as a module outside the operator.
        buffer = SymmBuffer(
            ep_group,
            # The declared expert count, not ep_world * num_local_experts: the package checks
            # that the experts divide EP, and a derived product would pass that check by
            # construction.
            num_experts=num_global_experts,
            num_max_tokens_per_rank=m,
            num_topk=topk,
            hidden=k,
            intermediate_hidden=ffn,
            mma_type="bf16xbf16",
            need_grad=True,
            # "none" => gate/up are recomputed from ptrA in the backward; "bf16" => persisted.
            gmm1_save_type=_gmm1_save_type(),
            max_recv_tokens=max_recv_tokens,
            save_dispatched_x=save_dispatched_x,
        )

        with self._lock:
            self._buffer = buffer
            self._shape = fingerprint
        return buffer


_PROCESS_SESSION = _MegaMoeSession()


def _gmm1_save_type() -> str:
    """Return what the operator persists for the backward GMM1 input.

    Returns:
        str: "bf16" (gate/up are persisted) or "none" (the kernel recomputes them).
    """
    value = getattr(get_full_args(), "moe_megamoe_gmm1_save", None)
    if value is None:
        return "bf16"
    value = str(value)
    if value not in ("bf16", "none"):
        log_rank_0(
            logger.warning,
            f"megamoe: invalid gmm1 save type {value!r}, falling back to bf16.",
        )
        return "bf16"
    return value


def _create_buffer_singleton(m, topk, k, ffn, num_local_experts, num_global_experts, ep_world):
    """Create the process-wide SymmBuffer (idempotent).

    Args:
        m (int): The tokens per rank.
        topk (int): The experts per token.
        k (int): The hidden size.
        ffn (int): The expert intermediate size.
        num_local_experts (int): The experts owned by this rank.
        num_global_experts (int): The experts over the whole group.
        ep_world (int): The number of ranks in the group.

    Returns:
        SymmBuffer: The operator buffer of this process.
    """
    session = _PROCESS_SESSION
    ep_group = parallel_state.get_expert_model_parallel_group()
    # The receive-row bound: the rows this rank can receive per fused call, derived here only;
    # the forward reads it back from the operator buffer, so the rebuild buffer and the operator
    # window cannot disagree.
    # Generic top-k, the default of the operator package (num_max_tokens_per_rank x EP x
    # min(K, L)). --fix-router routes the pairs round-robin over the experts (expert = pair
    # index % E_global), so every expert gets ceil(m*topk/E_global) rows and the EP factor drops
    # out.
    if bool(getattr(get_full_args(), "fix_router", False)):
        # Round-robin routing gives every expert the same number of rows, so this rank receives
        # EP x E_local x ceil(m*topk/E_global) rows.
        rows_per_expert = math.ceil(m * topk / num_global_experts)
        max_recv_tokens = num_global_experts * rows_per_expert
    else:
        max_recv_tokens = m * ep_world * min(topk, num_local_experts)
    # The operator keeps the dispatch output unless the rebuild mode is on; its own backward
    # reads the same field when it decides whether to call the framework rebuilder.
    save_dispatched_x = not bool(getattr(get_full_args(), "moe_megamoe_recompute_dispatch", False))
    buffer = session.initialize(
        ep_group=ep_group,
        num_global_experts=num_global_experts,
        m=m,
        topk=topk,
        k=k,
        ffn=ffn,
        max_recv_tokens=max_recv_tokens,
        save_dispatched_x=save_dispatched_x,
    )
    log_rank_0(
        logger.info,
        f"megamoe symmetric buffer={buffer.symmetric_buffer_bytes / 2**20:.0f}MiB "
        f"workspace={buffer.workspace_bytes / 2**20:.0f}MiB "
        f"(M={m} topk={topk} EP={ep_world} K={k} E_local={num_local_experts} "
        f"max_recv={max_recv_tokens} save_dispatched_x={save_dispatched_x} "
        f"dispatch_source={'operator' if save_dispatched_x else 'framework-rebuild'} "
        f"gmm1_save_type={getattr(buffer, 'gmm1_save_type', _gmm1_save_type())})",
    )
    return buffer
