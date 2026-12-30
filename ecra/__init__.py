"""ECRA — Extreme Conv-RNN Architecture.

Compact autoregressive language model for training from scratch on small corpora.
"""

from .bpe import DEFAULT_BPE_STAGES, BPEMerge, BPEStage, BPETokenizer
from .data import make_windows, pad_batch, split_contiguous
from .generate import generate, sample
from .losses import sequence_loss
from .model import (
    CausalDWConv1d,
    ECRA,
    ECRAConfig,
    ECRAState,
    ECRABlock,
    expected_parameter_count,
)
from .tokenizers import ByteTokenizer, CharTokenizer, tokenizer_from_dict
from .training import (
    EvalMetrics,
    TrainConfig,
    TrainHistory,
    evaluate,
    learning_rate_at_step,
    load_model_from_checkpoint,
    train_ecra,
)
from .variants import ECRA_MTP_RMSNorm, ECRA_MTP_RMSNormLayerScale, RMSNorm
from .highe import ECRA_HighE

__version__ = "0.1.0"

__all__ = [
    "BPEMerge",
    "BPEStage",
    "BPETokenizer",
    "ByteTokenizer",
    "CausalDWConv1d",
    "CharTokenizer",
    "DEFAULT_BPE_STAGES",
    "ECRA",
    "ECRAConfig",
    "ECRAState",
    "ECRA_MTP_RMSNorm",
    "ECRA_MTP_RMSNormLayerScale",
    "ECRA_HighE",
    "ECRABlock",
    "EvalMetrics",
    "RMSNorm",
    "TrainConfig",
    "TrainHistory",
    "evaluate",
    "expected_parameter_count",
    "generate",
    "learning_rate_at_step",
    "load_model_from_checkpoint",
    "make_windows",
    "pad_batch",
    "sample",
    "sequence_loss",
    "split_contiguous",
    "tokenizer_from_dict",
    "train_ecra",
]
