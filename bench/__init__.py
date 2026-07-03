"""Shared benchmark harness for the LLM-inference-performance curriculum.

Every module imports from here so results are comparable across techniques and
land in one CSV that the capstone chart is built from.
"""

from .harness import (
    BenchResult,
    benchmark_generate,
    device_info,
    log_result,
    RESULTS_CSV,
)

__all__ = [
    "BenchResult",
    "benchmark_generate",
    "device_info",
    "log_result",
    "RESULTS_CSV",
]
