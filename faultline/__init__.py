"""faultline: classical fault injection for quantum error-correction memories.

A classical bit flip anywhere on the path from qubit readout to logical answer is injected into
otherwise identical shots, and each corrupted shot is decoded next to its clean twin, so new
failures (harm) and accidental repairs are counted separately.
"""
from faultline.pipeline import Fault, Pipeline, inject, memory, summarize, wilson

__all__ = ["Fault", "Pipeline", "inject", "memory", "summarize", "wilson"]
