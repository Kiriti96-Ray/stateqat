"""StateQAT: Quantization-Aware Gate Adaptation for Low-Bit Recurrent States."""

from stateqat.config import HybridModelConfig, StateQuantConfig
from stateqat.quantization import (
    FP4_E2M1_LEVELS,
    PackedRecurrentState,
    RecurrentStateQuantizer,
    pack_state,
    unpack_state,
)
from stateqat.scheduler import (
    MODEL_PRESETS,
    BudgetAllocation,
    DualMemoryBudgetScheduler,
    ModelMemorySpec,
)

__version__ = "0.1.0"

__all__ = [
    "FP4_E2M1_LEVELS",
    "MODEL_PRESETS",
    "BudgetAllocation",
    "DualMemoryBudgetScheduler",
    "HybridModelConfig",
    "ModelMemorySpec",
    "PackedRecurrentState",
    "RecurrentStateQuantizer",
    "StateQuantConfig",
    "__version__",
    "pack_state",
    "unpack_state",
]
