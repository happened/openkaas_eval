"""
评测执行器
协调数据加载、探索追踪、答案评估和错误分析
"""

import asyncio
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from ..config import eval_config
from ..models.schemas import EvalResult, JudgeResult, TraceResult
from .analyzer import ErrorAnalyzer
from .dataset import FinanceBenchLoader
from .evaluator import AnswerEvaluator
from .tracer import RetrievalTracer


class EvalRunner:
    """评测执行器 - 协调完整的评测流程"""
    
    def __init__(
        self,
        data_dir: str = "financebench",
        judge_model: Optional[str] = None,
        analyzer_model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        settings = eval_config.get_eval_settings()
        judge_cfg = eval_config.get_judge_config()
        analyzer_cfg = eval_config.get_analyzer_config()
        
        self.data_loader = FinanceBenchLoader(data_dir)
        self.evaluator = AnswerEvaluator(
            model=judge_model or settings.judge_model,
            api_key=api_key or judge_cfg.api_key,
            base_url=base_url or judge_cfg.base_url,
        )
        self.analyzer = ErrorAnalyzer(
            model=analyzer_model or settings.analyzer_model,
            api_key=api_key or analyzer_cfg.api_key,
            base_url=base_url or analyzer_cfg.base_url,
        )
    
    async def run_single(
        self,
        question_data: Dict[str, Any],
        retrieve_func: Callable[[str, str, Dict], TraceResult],
        kb_id: str = "default",
        openkaas_config: Optional[Dict] = None,
    ) -> EvalResult:
        """
        执行单个问题的评测
        
        Args:
            question_data: 问题数据
            retrieve_func: 检索函数 (question, kb_id, config) -> TraceResult
            kb_id: 知识库ID
            openkaas_config: OpenKAAS 配置
        
        Returns:
            评测结果
        """
        # 标准化问题数据
        normalized = self.data_loader.normalize_question(question_data)
        question_id = normalized["question_id"]
        question = normalized["question"]
        gold_answer = normalized["gold_answer"]
        label = normalized["label"]
        
        # 执行检索
        trace_result = await retrieve_func(question, kb_id, openkaas_config or {})
        
        # 评估答案
        judge_result = await self.evaluator.judge(
            model_answer=trace_result.answer,
            gold_answer=gold_answer,
            question=question,
        )
        
        # 如果答案错误，分析错误原因
        analysis = None
        if not judge_result.is_correct:
            analysis = await self.analyzer.analyze(trace_result, gold_answer)
        
        return EvalResult(
            question_id=question_id,
            question=question,
            gold_answer=gold_answer,
            model_answer=trace_result.answer,
            label=label,
            trace_result=trace_result,
            judge_result=judge_result,
            analysis=analysis,
            metadata={"kb_id": kb_id},
        )
    
    async def run_batch(
        self,
        questions: List[Dict[str, Any]],
        retrieve_func: Callable[[str, str, Dict], TraceResult],
        kb_id: str = "default",
        openkaas_config: Optional[Dict] = None,
        max_concurrent: int = 5,
    ) -> List[EvalResult]:
        """
        批量执行评测
        
        Args:
            questions: 问题列表
            retrieve_func: 检索函数
            kb_id: 知识库ID
            openkaas_config: OpenKAAS 配置
            max_concurrent: 最大并发数
        
        Returns:
            评测结果列表
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def run_with_semaphore(q):
            async with semaphore:
                return await self.run_single(q, retrieve_func, kb_id, openkaas_config)
        
        tasks = [run_with_semaphore(q) for q in questions]
        return await asyncio.gather(*tasks)
    
    async def run_from_dataset(
        self,
        retrieve_func: Callable[[str, str, Dict], TraceResult],
        kb_id: str = "default",
        openkaas_config: Optional[Dict] = None,
        limit: Optional[int] = None,
        labels: Optional[List[str]] = None,
        question_ids: Optional[List[str]] = None,
        max_concurrent: int = 5,
    ) -> List[EvalResult]:
        """
        从数据集执行评测
        
        Args:
            retrieve_func: 检索函数
            kb_id: 知识库ID
            openkaas_config: OpenKAAS 配置
            limit: 限制评测数量
            labels: 按标签过滤
            question_ids: 按问题ID过滤
            max_concurrent: 最大并发数
        
        Returns:
            评测结果列表
        """
        # 加载数据集
        questions = self.data_loader.get_questions(
            limit=limit, labels=labels, question_ids=question_ids
        )
        
        return await self.run_batch(
            questions=questions,
            retrieve_func=retrieve_func,
            kb_id=kb_id,
            openkaas_config=openkaas_config,
            max_concurrent=max_concurrent,
        )
    
    def save_results(
        self,
        results: List[EvalResult],
        output_path: str,
    ) -> None:
        """
        保存评测结果
        
        Args:
            results: 评测结果列表
            output_path: 输出文件路径
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 转换为字典列表
        data = [r.to_dict() for r in results]
        
        # 保存为 JSON
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    @staticmethod
    def calculate_metrics(results: List[EvalResult]) -> Dict[str, Any]:
        """
        计算评测指标
        
        Args:
            results: 评测结果列表
        
        Returns:
            指标字典
        """
        total = len(results)
        if total == 0:
            return {"total": 0, "accuracy": 0.0}
        
        correct = sum(1 for r in results if r.judge_result and r.judge_result.is_correct)
        
        # 按标签分组统计
        by_label = {}
        for r in results:
            label = r.label or "unknown"
            if label not in by_label:
                by_label[label] = {"total": 0, "correct": 0}
            by_label[label]["total"] += 1
            if r.judge_result and r.judge_result.is_correct:
                by_label[label]["correct"] += 1
        
        # 计算各标签准确率
        for label, stats in by_label.items():
            stats["accuracy"] = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        
        # 错误类型统计
        error_types = {}
        for r in results:
            if r.analysis and r.analysis.error_type:
                error_type = r.analysis.error_type.value
                error_types[error_type] = error_types.get(error_type, 0) + 1
        
        return {
            "total": total,
            "correct": correct,
            "accuracy": correct / total,
            "by_label": by_label,
            "error_types": error_types,
        }
    
    async def close(self) -> None:
        """关闭资源"""
        await self.evaluator.close()
        await self.analyzer.close()
