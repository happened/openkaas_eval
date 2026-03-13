"""
OpenKAAS Eval - 评测内核
纯 Python 库，无 UI 依赖，供 openkaas_bench 调用
"""

from .models.schemas import (
    TraceStep,
    TraceResult,
    JudgeResult,
    AnalysisResult,
    EvalResult,
    ErrorType,
)
from .core.dataset import FinanceBenchLoader
from .core.tracer import RetrievalTracer
from .core.evaluator import AnswerEvaluator
from .core.analyzer import ErrorAnalyzer
from .core.runner import EvalRunner
from .adapters.openkaas_adapter import OpenKAASAdapter
from .config import eval_config, EvalConfig, EvalSettings, JudgeConfig, AnalyzerConfig

__version__ = "0.1.0"
__all__ = [
    "TraceStep",
    "TraceResult",
    "JudgeResult",
    "AnalysisResult",
    "EvalResult",
    "ErrorType",
    "FinanceBenchLoader",
    "RetrievalTracer",
    "AnswerEvaluator",
    "ErrorAnalyzer",
    "EvalRunner",
    "OpenKAASAdapter",
    "eval_config",
    "EvalConfig",
    "EvalSettings",
    "JudgeConfig",
    "AnalyzerConfig",
]
