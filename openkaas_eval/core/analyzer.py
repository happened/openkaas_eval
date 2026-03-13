"""
错误分析器
使用 LLM 诊断错误原因
"""

import asyncio
from typing import List, Optional

from openai import AsyncOpenAI

from ..config import eval_config
from ..models.schemas import AnalysisResult, ErrorType, TraceResult


class ErrorAnalyzer:
    """错误分析器 - 使用 LLM 诊断错误原因"""
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        analyzer_cfg = eval_config.get_analyzer_config()
        self.model = model or analyzer_cfg.model
        self.api_key = api_key or analyzer_cfg.api_key
        self.base_url = base_url or analyzer_cfg.base_url
        self._client: Optional[AsyncOpenAI] = None
    
    def _get_client(self) -> AsyncOpenAI:
        """获取 OpenAI 客户端"""
        if self._client is None:
            if self.base_url:
                self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
            else:
                self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client
    
    async def analyze(
        self,
        trace_result: TraceResult,
        gold_answer: str,
    ) -> AnalysisResult:
        """
        分析错误原因
        
        Args:
            trace_result: 探索结果
            gold_answer: 标准答案
        
        Returns:
            分析结果
        """
        if trace_result.success:
            return AnalysisResult(
                error_step=None,
                error_type=None,
                reason="探索成功，无需分析",
                code_modules=[],
                suggestion=None,
            )
        
        prompt = self._build_analyze_prompt(trace_result, gold_answer)
        
        try:
            client = self._get_client()
            
            # 根据模型类型选择参数
            if "o1" in self.model or "o3" in self.model:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                )
            else:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
            
            result_text = response.choices[0].message.content.strip()
            
            # 解析分析结果
            return self._parse_analysis_result(result_text, trace_result)
        
        except Exception as e:
            return AnalysisResult(
                error_step=None,
                error_type=ErrorType.UNKNOWN,
                reason=f"分析失败: {str(e)}",
                code_modules=[],
                suggestion=None,
            )
    
    def _build_analyze_prompt(
        self,
        trace_result: TraceResult,
        gold_answer: str,
    ) -> str:
        """构建分析提示词"""
        trace_str = self._format_trace(trace_result.trace)
        
        return f"""
你是一个错误诊断专家。请分析以下探索路径中的错误原因。

## 原始问题
{trace_result.question}

## 标准答案
{gold_answer}

## 模型答案
{trace_result.answer}

## 探索路径
{trace_str}

## 错误信息
{trace_result.error or "无明确错误信息"}

请分析：
1. 错误发生在第几步？（从0开始计数）
2. 错误类型是什么？（从以下选择：retrieval_empty, retrieval_irrelevant, retrieval_incomplete, explore_wrong_path, explore_depth_limit, explore_cycle, content_parse_failed, content_truncated, reasoning_logic_error, reasoning_calculation_error, reasoning_hallucination, answer_incomplete, answer_wrong_format, answer_wrong_value, system_error, timeout, unknown）
3. 错误原因是什么？
4. 涉及哪些代码模块？（如：retrieval, explorer, content_parser, answer_generator）
5. 改进建议是什么？

请以 JSON 格式输出：
```json
{{
    "error_step": <步骤索引或null>,
    "error_type": "<错误类型>",
    "reason": "<错误原因>",
    "code_modules": ["<模块1>", "<模块2>"],
    "suggestion": "<改进建议>"
}}
```
"""
    
    def _format_trace(self, trace: List) -> str:
        """格式化探索路径"""
        lines = []
        for i, step in enumerate(trace):
            lines.append(f"步骤 {i}: {step.action}")
            lines.append(f"  参数: {step.params}")
            if step.result:
                result_preview = str(step.result)[:200]
                lines.append(f"  结果: {result_preview}...")
            if step.error:
                lines.append(f"  错误: {step.error}")
        return "\n".join(lines)
    
    def _parse_analysis_result(
        self,
        result_text: str,
        trace_result: TraceResult,
    ) -> AnalysisResult:
        """解析分析结果"""
        import json
        import re
        
        # 尝试提取 JSON
        json_match = re.search(r"```json\s*(.*?)\s*```", result_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # 尝试直接解析
            json_str = result_text
        
        try:
            data = json.loads(json_str)
            
            # 解析错误类型
            error_type = ErrorType.UNKNOWN
            if data.get("error_type"):
                try:
                    error_type = ErrorType(data["error_type"])
                except ValueError:
                    error_type = ErrorType.UNKNOWN
            
            return AnalysisResult(
                error_step=data.get("error_step"),
                error_type=error_type,
                reason=data.get("reason"),
                code_modules=data.get("code_modules", []),
                suggestion=data.get("suggestion"),
                trace_analysis=data,
            )
        except json.JSONDecodeError:
            # 无法解析 JSON，使用默认值
            return AnalysisResult(
                error_step=None,
                error_type=ErrorType.UNKNOWN,
                reason=result_text,
                code_modules=[],
                suggestion=None,
            )
    
    async def analyze_batch(
        self,
        trace_results: List[TraceResult],
        gold_answers: List[str],
    ) -> List[AnalysisResult]:
        """
        批量分析错误
        
        Args:
            trace_results: 探索结果列表
            gold_answers: 标准答案列表
        
        Returns:
            分析结果列表
        """
        tasks = [
            self.analyze(trace, gold)
            for trace, gold in zip(trace_results, gold_answers)
        ]
        return await asyncio.gather(*tasks)
    
    async def close(self) -> None:
        """关闭客户端"""
        if self._client:
            await self._client.close()
            self._client = None
