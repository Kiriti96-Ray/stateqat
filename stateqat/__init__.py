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
    BudgetAllocation,
    DualMemoryBudgetScheduler,
    MODEL_PRESETS,
    ModelMemorySpec,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BudgetAllocation",
    "DualMemoryBudgetScheduler",
    "FP4_E2M1_LEVELS",
    "HybridModelConfig",
    "MODEL_PRESETS",
    "ModelMemorySpec",
    "PackedRecurrentState",
    "RecurrentStateQuantizer",
    "StateQuantConfig",
    "pack_state",
    "unpack_state",
]
