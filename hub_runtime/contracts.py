"""Public identifiers shared by inference, routing, graph export and HTTP."""

MODEL = 'BAAI/bge-m3'
DIMENSIONS = 1024
CONTRACT = 'bge-m3-cls-l2-v1'
PROFILE_LENGTHS = (512, 1024)
RANK_MODEL = 'BAAI/bge-reranker-v2-m3'
RANK_LENGTH = 128


class InputTooLong(ValueError):
    """The entire embedding input must fit without truncation."""


class Busy(RuntimeError):
    """The encoder cannot accept additional work right now."""
