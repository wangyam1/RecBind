"""RecBind neural modules, topologies, and recursive contrastive objectives."""

from .links import (
    CrossModalOuterLink,
    CrossModalThoughtBridge,
    InnerLink,
    LanguageAnchoredArbitrator,
    LatentThoughtPooler,
)
from .losses import (
    RecBindCompositeLoss,
    Stage1ManifoldAlignmentLoss,
    compute_gram_volume_matrix,
    symmetric_infonce,
)
from .recbind import (
    LateFusionArbBaseline,
    LateFusionBaseline,
    LateViTLoRAAdapter,
    NON_RECURSIVE_TOPOLOGIES,
    RecBindModel,
    VALID_TOPOLOGIES,
)

__all__ = [
    "LatentThoughtPooler",
    "InnerLink",
    "CrossModalOuterLink",
    "CrossModalThoughtBridge",
    "LanguageAnchoredArbitrator",
    "RecBindModel",
    "LateFusionBaseline",
    "LateFusionArbBaseline",
    "LateViTLoRAAdapter",
    "VALID_TOPOLOGIES",
    "NON_RECURSIVE_TOPOLOGIES",
    "Stage1ManifoldAlignmentLoss",
    "RecBindCompositeLoss",
    "compute_gram_volume_matrix",
    "symmetric_infonce",
]
