"""
OpenKAAS Eval 集成指南
======================

本文件展示如何将 openkaas_eval 集成到 openkaas_bench_backend 中。

包含：
1. 创建 retrieve_func 的完整示例
2. 单条评测处理
3. 错误处理最佳实践
"""

import asyncio
import logging
import os
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from openkaas_eval import (
    AnalysisResult,
    AnswerEvaluator,
    ErrorAnalyzer,
    EvalResult,
    EvalRunner,
    FinanceBenchLoader,
    JudgeResult,
    OpenKAASAdapter,
    TraceResult,
    TraceStep,
    ErrorType,
)
from openkaas_eval.config import eval_config


async def create_retrieve_func_basic() -> Callable[[str, str, Dict], TraceResult]:
    async def retrieve_func(
        question: str,
        kb_id: str,
        config: Dict[str, Any],
    ) -> TraceResult:
        adapter = OpenKAASAdapter()
        return await adapter.retrieve(question, kb_id, config)
    
    return retrieve_func


class RetrieveFuncFactory:
    def __init__(
        self,
        default_config: Optional[Dict[str, Any]] = None,
    ):
        self.default_config = default_config or {}
        self._adapter: Optional[OpenKAASAdapter] = None
    
    def get_adapter(self) -> OpenKAASAdapter:
        if self._adapter is None:
            self._adapter = OpenKAASAdapter()
        return self._adapter
    
    async def retrieve(
        self,
        question: str,
        kb_id: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> TraceResult:
        merged_config = {**self.default_config, **(config or {})}
        adapter = self.get_adapter()
        return await adapter.retrieve(question, kb_id, merged_config)
    
    def as_callable(self) -> Callable[[str, str, Dict], TraceResult]:
        return self.retrieve


@dataclass
class SingleEvalConfig:
    openkaas_api_key: str = ""
    openkaas_base_url: Optional[str] = None
    default_kb_id: str = field(default_factory=lambda: eval_config.get_eval_settings().default_kb_id)
    judge_model: str = field(default_factory=lambda: eval_config.get_eval_settings().judge_model)
    judge_api_key: Optional[str] = field(default_factory=lambda: eval_config.get_judge_config().api_key)
    judge_base_url: Optional[str] = field(default_factory=lambda: eval_config.get_judge_config().base_url)
    analyzer_model: str = field(default_factory=lambda: eval_config.get_eval_settings().analyzer_model)
    analyzer_api_key: Optional[str] = field(default_factory=lambda: eval_config.get_analyzer_config().api_key)
    analyzer_base_url: Optional[str] = field(default_factory=lambda: eval_config.get_analyzer_config().base_url)
    explore_depth: int = field(default_factory=lambda: eval_config.get_eval_settings().explore_depth)
    answer_model: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None


class SingleEvalService:
    def __init__(self, config: SingleEvalConfig):
        self.config = config
        
        self._adapter_factory = RetrieveFuncFactory(
            default_config={
                "explore_depth": config.explore_depth,
                "answer_model": config.answer_model,
                "llm_api_key": config.llm_api_key,
                "llm_base_url": config.llm_base_url,
            },
        )
        
        self._evaluator = AnswerEvaluator(
            model=config.judge_model,
            api_key=config.judge_api_key,
            base_url=config.judge_base_url,
        )
        
        self._analyzer = ErrorAnalyzer(
            model=config.analyzer_model,
            api_key=config.analyzer_api_key,
            base_url=config.analyzer_base_url,
        )
    
    async def evaluate_single(
        self,
        question: str,
        gold_answer: str,
        question_id: str = "",
        label: str = "",
        kb_id: Optional[str] = None,
    ) -> EvalResult:
        """
        执行单条评测
        
        Args:
            question: 问题
            gold_answer: 标准答案
            question_id: 问题 ID
            label: 标签
            kb_id: 知识库 ID（可选，使用默认值）
        
        Returns:
            评测结果
        """
        kb_id = kb_id or self.config.default_kb_id
        
        # Step 1: 检索
        trace_result = await self._adapter_factory.retrieve(question, kb_id)
        
        # Step 2: 评估答案
        judge_result = await self._evaluator.judge(
            model_answer=trace_result.answer,
            gold_answer=gold_answer,
            question=question,
        )
        
        # Step 3: 如果错误，分析原因
        analysis = None
        if not judge_result.is_correct:
            analysis = await self._analyzer.analyze(trace_result, gold_answer)
        
        return EvalResult(
            question_id=question_id,
            question=question,
            gold_answer=gold_answer,
            model_answer=trace_result.answer,
            label=label,
            trace_result=trace_result,
            judge_result=judge_result,
            analysis=analysis,
            metadata={
                "kb_id": kb_id,
                "evaluated_at": datetime.now().isoformat(),
            },
        )
    
    async def close(self):
        """关闭资源"""
        await self._evaluator.close()
        await self._analyzer.close()


# FastAPI 端点示例
async def fastapi_endpoint_example():
    eval_service = SingleEvalService(
        config=SingleEvalConfig(
            judge_api_key=os.environ.get("OPENAI_API_KEY"),
            analyzer_api_key=os.environ.get("OPENAI_API_KEY"),
        )
    )
    
    @dataclass
    class EvalRequest:
        question: str
        gold_answer: str
        question_id: str = ""
        kb_id: Optional[str] = None
    
    async def evaluate(request: EvalRequest) -> Dict[str, Any]:
        result = await eval_service.evaluate_single(
            question=request.question,
            gold_answer=request.gold_answer,
            question_id=request.question_id,
            kb_id=request.kb_id,
        )
        return result.to_dict()
    
    return evaluate


# ============================================================================
# 第三部分：错误处理最佳实践
# ============================================================================

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("openkaas_eval")


class EvalError(Exception):
    """评测错误基类"""
    
    def __init__(
        self,
        message: str,
        error_type: ErrorType = ErrorType.UNKNOWN,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.details = details or {}


class RetrievalError(EvalError):
    """检索错误"""
    
    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(message, ErrorType.RETRIEVAL_EMPTY, details)


class EvaluationError(EvalError):
    """评估错误"""
    
    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(message, ErrorType.SYSTEM_ERROR, details)


class SafeEvalRunner:
    """
    安全的评测执行器
    
    包含完整的错误处理和重试逻辑
    """
    
    def __init__(
        self,
        config: SingleEvalConfig,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        self.config = config
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        self._service = SingleEvalService(config)
    
    async def evaluate_with_retry(
        self,
        question: str,
        gold_answer: str,
        question_id: str = "",
        label: str = "",
        kb_id: Optional[str] = None,
    ) -> EvalResult:
        """
        带重试的评测
        
        Args:
            question: 问题
            gold_answer: 标准答案
            question_id: 问题 ID
            label: 标签
            kb_id: 知识库 ID
        
        Returns:
            评测结果
        
        Raises:
            EvalError: 重试次数用尽后抛出
        """
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                logger.info(
                    f"评测尝试 {attempt + 1}/{self.max_retries}: "
                    f"question_id={question_id}"
                )
                
                result = await self._service.evaluate_single(
                    question=question,
                    gold_answer=gold_answer,
                    question_id=question_id,
                    label=label,
                    kb_id=kb_id,
                )
                
                logger.info(f"评测成功: question_id={question_id}")
                return result
            
            except Exception as e:
                last_error = e
                logger.warning(
                    f"评测失败 (attempt {attempt + 1}): {str(e)}\n"
                    f"{traceback.format_exc()}"
                )
                
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
        
        # 重试次数用尽，返回错误结果
        logger.error(f"评测最终失败: question_id={question_id}")
        
        return EvalResult(
            question_id=question_id,
            question=question,
            gold_answer=gold_answer,
            model_answer="",
            label=label,
            trace_result=TraceResult(
                question=question,
                answer="",
                success=False,
                error=str(last_error),
            ),
            judge_result=JudgeResult(
                is_correct=False,
                confidence=0.0,
                reason=f"评测过程出错: {str(last_error)}",
            ),
            analysis=AnalysisResult(
                error_type=ErrorType.SYSTEM_ERROR,
                reason=str(last_error),
            ),
            metadata={
                "error": str(last_error),
                "traceback": traceback.format_exc(),
            },
        )
    
    async def close(self):
        """关闭资源"""
        await self._service.close()


# 错误处理装饰器
def handle_eval_errors(func):
    """
    错误处理装饰器
    
    自动捕获异常并转换为错误结果
    """
    async def wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            logger.error(f"评测错误: {str(e)}\n{traceback.format_exc()}")
            
            # 返回错误结果而不是抛出异常
            return EvalResult(
                question_id=kwargs.get("question_id", ""),
                question=kwargs.get("question", ""),
                gold_answer=kwargs.get("gold_answer", ""),
                model_answer="",
                label=kwargs.get("label", ""),
                trace_result=TraceResult(
                    question=kwargs.get("question", ""),
                    answer="",
                    success=False,
                    error=str(e),
                ),
                judge_result=JudgeResult(
                    is_correct=False,
                    confidence=0.0,
                    reason=f"评测错误: {str(e)}",
                ),
                analysis=AnalysisResult(
                    error_type=ErrorType.SYSTEM_ERROR,
                    reason=str(e),
                ),
            )
    
    return wrapper


# ============================================================================
# 第四部分：完整集成示例
# ============================================================================

async def main():
    config = SingleEvalConfig(
        default_kb_id="finance-kb",
        judge_api_key=os.environ.get("OPENAI_API_KEY"),
        analyzer_api_key=os.environ.get("OPENAI_API_KEY"),
    )
    
    runner = SafeEvalRunner(config, max_retries=3, retry_delay=1.0)
    
    result = await runner.evaluate_with_retry(
        question="What is the revenue of Apple in 2023?",
        gold_answer="$383.3 billion",
        question_id="test-001",
        label="revenue",
        kb_id="finance-kb",
    )
    
    print("评测结果:")
    print(f"  问题 ID: {result.question_id}")
    print(f"  问题: {result.question}")
    print(f"  标准答案: {result.gold_answer}")
    print(f"  模型答案: {result.model_answer}")
    print(f"  是否正确: {result.judge_result.is_correct if result.judge_result else 'N/A'}")
    
    if result.analysis:
        print(f"  错误类型: {result.analysis.error_type}")
        print(f"  错误原因: {result.analysis.reason}")
    
    await runner.close()


if __name__ == "__main__":
    asyncio.run(main())
