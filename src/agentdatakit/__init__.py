"""Provider-neutral synthetic tool-call datasets."""
from .builder import DatasetBuilder, GenerationError
from .validation import Issue, validate
from .evaluation import compare
from .io import load, export
from .audit import audit, split_overlap
from .formats import to_openai, to_anthropic, to_huggingface

__version__ = "0.2.0"
__all__ = ["DatasetBuilder", "GenerationError", "Issue", "validate", "compare", "load", "export", "audit", "split_overlap", "to_openai", "to_anthropic", "to_huggingface"]
