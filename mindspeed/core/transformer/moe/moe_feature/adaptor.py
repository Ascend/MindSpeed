# Copyright 2025 Huawei Technologies Co., Ltd.
# All rights reserved.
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

from mindspeed.core.transformer.moe.moe_feature import MoELayer as MegatronMoELayer
from mindspeed.core.transformer.moe.moe_feature import GroupedMLP as MegatronGroupedMLP
from mindspeed.core.transformer.moe.moe_feature import MoEAlltoAllSEQTokenDispatcher as MegatronMoEAlltoAllSEQTokenDispatcher
from mindspeed.core.transformer.moe.moe_feature import MoEAllGatherTokenDispatcher as MegatronMoEAllGatherTokenDispatcher
from mindspeed.core.transformer.moe.moe_feature import MoEAlltoAllTokenDispatcher as MegatronMoEAlltoAllTokenDispatcher

from mindspeed.core.transformer.moe.moe_feature.tp_extend_ep.moe_layer import All2AllSeqTpExtendEpMoELayerImpl
from mindspeed.core.transformer.moe.moe_feature.tp_extend_ep.token_dispatcher import All2AllSeqTp2epDispatcherImpl
from mindspeed.core.transformer.moe.moe_feature.tp_extend_ep.experts import TpExtendEpGmmExpertsImpl

from mindspeed.core.transformer.moe.moe_feature.overlap.moe_layer import (AlltoAllSeqOverlapMoeLayer,
                                                                          AllGatherOverlapMoeLayer,
                                                                          AlltoAllOverlapMoeLayer
                                                                         )
from mindspeed.core.transformer.moe.moe_feature.overlap.token_dispatcher import (MoEAlltoAllSeqOverLapDispatcher,
                                                                                 MoEAllGatherOverLapDispatcher,
                                                                                 MoEAlltoAllOverLapDispatcher
                                                                                )
from mindspeed.core.transformer.moe.moe_feature.overlap.experts import OverLapGmmExpertsImpl, AlltoAllOverLapGmmExpertsImpl
from mindspeed.core.transformer.moe.moe_feature.gmm.experts import GmmExpertsImpl
from mindspeed.core.transformer.moe.moe_feature.mc2moe.legacy_a2a_token_dispatcher import MoEAlltoAllSEQMC2TokenDispatcher
from mindspeed.core.transformer.moe.moe_feature.mc2moe.token_dispatcher import MoEAlltoAllMC2TokenDispatcher
from mindspeed.core.transformer.moe.moe_feature.mc2moe.experts import GmmExpertsMC2Impl
from mindspeed.core.transformer.moe.moe_feature.mc2moe.moe_layer import AlltoAllMC2MoeLayer


class MindSpeedMOEAlltoAllSEQTptoEpTokenDispatcher(All2AllSeqTp2epDispatcherImpl, MegatronMoEAlltoAllSEQTokenDispatcher):
    """AlltoAll_seq token dispatcher adapted for ``--moe-tp-extend-ep``."""

    def __init__(self, *args, **kwargs):
        All2AllSeqTp2epDispatcherImpl.__init__(self, *args, **kwargs)


class MindSpeedTpExtendEpGmmExperts(TpExtendEpGmmExpertsImpl, MegatronGroupedMLP):
    """Grouped GEMM experts adapted for ``--moe-tp-extend-ep``."""

    def __init__(self, *args, **kwargs):
        TpExtendEpGmmExpertsImpl.__init__(self, *args, **kwargs)


class MindSpeedAlltoAllSEQTptoEpMoELayer(All2AllSeqTpExtendEpMoELayerImpl, MegatronMoELayer):
    """AlltoAll_seq MoE layer adapted for ``--moe-tp-extend-ep``; derives
    moe_shared_expert_intermediate_size from n_shared_experts.
    """

    def __init__(self, *args, **kwargs):

        # shared_expert two param mutual conversion
        if kwargs['config'].n_shared_experts:
            kwargs['config'].moe_shared_expert_intermediate_size = (
                kwargs['config'].n_shared_experts *
                (kwargs['config'].moe_ffn_hidden_size
                 if kwargs['config'].moe_ffn_hidden_size is not None
                 else kwargs['config'].ffn_hidden_size)
            )
        All2AllSeqTpExtendEpMoELayerImpl.__init__(self, *args, **kwargs)


class MindSpeedAlltoAllSeqOverlapMoeLayerAdaptor(AlltoAllSeqOverlapMoeLayer, MegatronMoELayer):
    """AlltoAll_seq overlap MoE layer replacement."""

    def __init__(self, *args, **kwargs):

        AlltoAllSeqOverlapMoeLayer.__init__(self, *args, **kwargs)


class MindSpeedAlltoAllMC2MoeLayerAdaptor(AlltoAllMC2MoeLayer, MegatronMoELayer):
    """MoE layer replacement using MC2 fused AlltoAll/AlltoAll_seq collectives."""

    def __init__(self, *args, **kwargs):
        AlltoAllMC2MoeLayer.__init__(self, *args, **kwargs)


class MoEAlltoAllSEQMC2TokenDispatcherAdaptor(MoEAlltoAllSEQMC2TokenDispatcher, MegatronMoEAlltoAllSEQTokenDispatcher):
    """AlltoAll_seq token dispatcher replacement using MC2 fused collectives."""

    def __init__(self, *args, **kwargs):
        MoEAlltoAllSEQMC2TokenDispatcher.__init__(self, *args, **kwargs)


class MindSpeedMOEAlltoAllSeqOverLapDispatcherAdaptor(MoEAlltoAllSeqOverLapDispatcher, MegatronMoEAlltoAllSEQTokenDispatcher):
    """AlltoAll_seq token dispatcher replacement with communication/compute overlap."""

    def __init__(self, *args, **kwargs):
        MoEAlltoAllSeqOverLapDispatcher.__init__(self, *args, **kwargs)


class MindSpeedAllGatherOverlapMoeLayerAdaptor(AllGatherOverlapMoeLayer, MegatronMoELayer):
    """AllGather MoE layer replacement with communication/compute overlap."""

    def __init__(self, *args, **kwargs):

        AllGatherOverlapMoeLayer.__init__(self, *args, **kwargs)


class MindSpeedMOEAllGatherOverLapDispatcherAdaptor(MoEAllGatherOverLapDispatcher, MegatronMoEAllGatherTokenDispatcher):
    """AllGather token dispatcher replacement with communication/compute overlap."""

    def __init__(self, *args, **kwargs):
        MoEAllGatherOverLapDispatcher.__init__(self, *args, **kwargs)


class MindSpeedOverLapGmmExperts(OverLapGmmExpertsImpl, MegatronGroupedMLP):
    """Grouped GEMM experts with overlap scheduling."""

    def __init__(self, *args, **kwargs):
        OverLapGmmExpertsImpl.__init__(self, *args, **kwargs)


class MindSpeedGmmExperts(GmmExpertsImpl, MegatronGroupedMLP):
    """Grouped GEMM experts implementation."""

    def __init__(self, *args, **kwargs):
        GmmExpertsImpl.__init__(self, *args, **kwargs)


#------------for alltoall dispatcher
class MindSpeedAlltoAllOverlapMoeLayerAdaptor(AlltoAllOverlapMoeLayer):
    """AlltoAll MoE layer replacement with communication/compute overlap."""

    def __init__(self, *args, **kwargs):
        AlltoAllOverlapMoeLayer.__init__(self, *args, **kwargs)


class MindSpeedMOEAlltoAllOverLapDispatcherAdaptor(MoEAlltoAllOverLapDispatcher, MegatronMoEAlltoAllTokenDispatcher):
    """AlltoAll token dispatcher replacement with communication/compute overlap."""

    def __init__(self, *args, **kwargs):
        MoEAlltoAllOverLapDispatcher.__init__(self, *args, **kwargs)


class MoEAlltoAllMC2TokenDispatcherAdaptor(MoEAlltoAllMC2TokenDispatcher, MegatronMoEAlltoAllTokenDispatcher):
    """AlltoAll token dispatcher replacement using MC2 fused collectives."""

    def __init__(self, *args, **kwargs):
        MoEAlltoAllMC2TokenDispatcher.__init__(self, *args, **kwargs)


class MindSpeedAlltoALLOverLapGmmExperts(AlltoAllOverLapGmmExpertsImpl, MegatronGroupedMLP):
    """Grouped GEMM experts for AlltoAll overlap with delayed wgrad."""

    def __init__(self, *args, **kwargs):
        AlltoAllOverLapGmmExpertsImpl.__init__(self, *args, **kwargs)


class MindSpeedGmmMC2Experts(GmmExpertsMC2Impl, MegatronGroupedMLP):
    """Grouped GEMM experts using MC2 fused collectives."""

    def __init__(self, *args, **kwargs):
        GmmExpertsMC2Impl.__init__(self, *args, **kwargs)
