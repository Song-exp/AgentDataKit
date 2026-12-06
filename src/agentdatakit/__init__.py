"""Provider-neutral synthetic tool-call datasets."""
from .builder import DatasetBuilder, GenerationError
from .validation import Issue, validate
from .evaluation import compare
from .io import load, export

__version__ = "0.1.0"
__all__ = ["DatasetBuilder", "GenerationError", "Issue", "validate", "compare", "load", "export"]
