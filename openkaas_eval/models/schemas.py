"""
数据模型定义
定义评测过程中使用的所有数据结构
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class ErrorType(Enum):
    """错误类型枚举"""
    
    # 检索阶段错误
    RETRIEVAL_EMPTY = "retrieval_empty"  # 检索结果为空
    RETRIEVAL_IRRELEVANT = "retrieval_irrelevant"  # 检索结果不相关
    RETRIEVAL_INCOMPLETE = "retrieval_incomplete"  # 检索结果不完整
    
    # 探索阶段错误
    EXPLORE_WRONG_PATH = "explore_wrong_path"  # 探索路径错误
    EXPLORE_DEPTH_LIMIT = "explore_depth_limit"  # 探索深度不足
    EXPLORE_CYCLE = "explore_cycle"  # 探索陷入循环
    
    # 内容获取错误
    CONTENT_PARSE_FAILED = "content_parse_failed"  # 内容解析失败
    CONTENT_TRUNCATED = "content_truncated"  # 内容被截断
    
    # 推理阶段错误
    REASONING_LOGIC_ERROR = "reasoning_logic_error"  # 推理逻辑错误
    REASONING_CALCULATION_ERROR = "reasoning_calculation_error"  # 计算错误
    REASONING_HALLUCINATION = "reasoning_hallucination"  # 幻觉
    
    # 答案生成错误
    ANSWER_INCOMPLETE = "answer_incomplete"  # 答案不完整
    ANSWER_WRONG_FORMAT = "answer_wrong_format"  # 答案格式错误
    ANSWER_WRONG_VALUE = "answer_wrong_value"  # 答案数值错误
    
    # 其他错误
    SYSTEM_ERROR = "system_error"  # 系统错误
    TIMEOUT = "timeout"  # 超时
    UNKNOWN = "unknown"  # 未知错误
    
    @classmethod
    def get_category(cls, error_type: "ErrorType") -> str:
        """获取错误类别"""
        categories = {
            cls.RETRIEVAL_EMPTY: "retrieval",
            cls.RETRIEVAL_IRRELEVANT: "retrieval",
            cls.RETRIEVAL_INCOMPLETE: "retrieval",
            cls.EXPLORE_WRONG_PATH: "explore",
            cls.EXPLORE_DEPTH_LIMIT: "explore",
            cls.EXPLORE_CYCLE: "explore",
            cls.CONTENT_PARSE_FAILED: "content",
            cls.CONTENT_TRUNCATED: "content",
            cls.REASONING_LOGIC_ERROR: "reasoning",
            cls.REASONING_CALCULATION_ERROR: "reasoning",
            cls.REASONING_HALLUCINATION: "reasoning",
            cls.ANSWER_INCOMPLETE: "answer",
            cls.ANSWER_WRONG_FORMAT: "answer",
            cls.ANSWER_WRONG_VALUE: "answer",
            cls.SYSTEM_ERROR: "system",
            cls.TIMEOUT: "system",
            cls.UNKNOWN: "unknown",
        }
        return categories.get(error_type, "unknown")


@dataclass
class TraceStep:
    """追踪步骤 - 记录探索路径中的每一步"""
    
    action: str  # 动作类型: search, explore, get_content
    params: Dict[str, Any]  # 动作参数
    result: Optional[Dict[str, Any]] = None  # 动作结果
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    duration_ms: Optional[float] = None  # 执行耗时（毫秒）
    error: Optional[str] = None  # 错误信息
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "action": self.action,
            "params": self.params,
            "result": self.result,
            "timestamp": self.timestamp,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraceStep":
        """从字典创建"""
        return cls(
            action=data["action"],
            params=data["params"],
            result=data.get("result"),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
            duration_ms=data.get("duration_ms"),
            error=data.get("error"),
        )


@dataclass
class TraceResult:
    """检索结果 - 记录完整的探索路径"""
    
    question: str  # 原始问题
    answer: str  # 生成的答案
    trace: List[TraceStep] = field(default_factory=list)  # 探索路径
    success: bool = True  # 是否成功
    error: Optional[str] = None  # 错误信息
    total_duration_ms: Optional[float] = None  # 总耗时
    kb_id: Optional[str] = None  # 知识库ID
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "question": self.question,
            "answer": self.answer,
            "trace": [step.to_dict() for step in self.trace],
            "success": self.success,
            "error": self.error,
            "total_duration_ms": self.total_duration_ms,
            "kb_id": self.kb_id,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraceResult":
        """从字典创建"""
        return cls(
            question=data["question"],
            answer=data["answer"],
            trace=[TraceStep.from_dict(s) for s in data.get("trace", [])],
            success=data.get("success", True),
            error=data.get("error"),
            total_duration_ms=data.get("total_duration_ms"),
            kb_id=data.get("kb_id"),
        )


@dataclass
class JudgeResult:
    """评测判断结果"""
    
    is_correct: bool  # 是否正确
    confidence: float = 1.0  # 置信度 (0-1)
    reason: Optional[str] = None  # 判断理由
    model_used: Optional[str] = None  # 使用的评测模型
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "is_correct": self.is_correct,
            "confidence": self.confidence,
            "reason": self.reason,
            "model_used": self.model_used,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JudgeResult":
        """从字典创建"""
        return cls(
            is_correct=data["is_correct"],
            confidence=data.get("confidence", 1.0),
            reason=data.get("reason"),
            model_used=data.get("model_used"),
        )


@dataclass
class AnalysisResult:
    """错误分析结果"""
    
    error_step: Optional[int] = None  # 错误发生的步骤索引
    error_type: Optional[ErrorType] = None  # 错误类型
    reason: Optional[str] = None  # 错误原因
    code_modules: List[str] = field(default_factory=list)  # 涉及的代码模块
    suggestion: Optional[str] = None  # 改进建议
    trace_analysis: Optional[Dict[str, Any]] = None  # 详细分析
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "error_step": self.error_step,
            "error_type": self.error_type.value if self.error_type else None,
            "reason": self.reason,
            "code_modules": self.code_modules,
            "suggestion": self.suggestion,
            "trace_analysis": self.trace_analysis,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnalysisResult":
        """从字典创建"""
        error_type = None
        if data.get("error_type"):
            try:
                error_type = ErrorType(data["error_type"])
            except ValueError:
                error_type = ErrorType.UNKNOWN
        
        return cls(
            error_step=data.get("error_step"),
            error_type=error_type,
            reason=data.get("reason"),
            code_modules=data.get("code_modules", []),
            suggestion=data.get("suggestion"),
            trace_analysis=data.get("trace_analysis"),
        )


@dataclass
class EvalResult:
    """完整评测结果"""
    
    question_id: str  # 问题ID
    question: str  # 问题内容
    gold_answer: str  # 标准答案
    model_answer: str  # 模型答案
    label: str  # 标签（如难度等级）
    trace_result: TraceResult  # 探索结果
    judge_result: Optional[JudgeResult] = None  # 判断结果
    analysis: Optional[AnalysisResult] = None  # 错误分析
    metadata: Dict[str, Any] = field(default_factory=dict)  # 元数据
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "question_id": self.question_id,
            "question": self.question,
            "gold_answer": self.gold_answer,
            "model_answer": self.model_answer,
            "label": self.label,
            "trace_result": self.trace_result.to_dict(),
            "judge_result": self.judge_result.to_dict() if self.judge_result else None,
            "analysis": self.analysis.to_dict() if self.analysis else None,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalResult":
        """从字典创建"""
        return cls(
            question_id=data["question_id"],
            question=data["question"],
            gold_answer=data["gold_answer"],
            model_answer=data["model_answer"],
            label=data["label"],
            trace_result=TraceResult.from_dict(data["trace_result"]),
            judge_result=JudgeResult.from_dict(data["judge_result"]) if data.get("judge_result") else None,
            analysis=AnalysisResult.from_dict(data["analysis"]) if data.get("analysis") else None,
            metadata=data.get("metadata", {}),
        )
