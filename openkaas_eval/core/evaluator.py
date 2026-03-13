"""
答案评估器
使用 LLM 比对模型答案与标准答案
"""

import asyncio
import time
from typing import List, Optional

from openai import AsyncOpenAI

from ..config import eval_config
from ..models.schemas import JudgeResult, TraceResult


class AnswerEvaluator:
    """答案评估器 - 使用 LLM 判断答案正确性"""
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        judge_cfg = eval_config.get_judge_config()
        self.model = model or judge_cfg.model
        self.api_key = api_key or judge_cfg.api_key
        self.base_url = base_url or judge_cfg.base_url
        self._client: Optional[AsyncOpenAI] = None
    
    def _get_client(self) -> AsyncOpenAI:
        """获取 OpenAI 客户端"""
        if self._client is None:
            if self.base_url:
                self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
            else:
                self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client
    
    async def judge(
        self,
        model_answer: str,
        gold_answer: str,
        question: Optional[str] = None,
    ) -> JudgeResult:
        """
        判断答案正确性
        
        Args:
            model_answer: 模型生成的答案
            gold_answer: 标准答案
            question: 原始问题（可选）
        
        Returns:
            判断结果
        """
        prompt = self._build_judge_prompt(model_answer, gold_answer, question)
        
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
            
            # 解析结果
            is_correct = "true" in result_text.lower()
            
            return JudgeResult(
                is_correct=is_correct,
                confidence=1.0,
                reason=result_text,
                model_used=self.model,
            )
        
        except Exception as e:
            return JudgeResult(
                is_correct=False,
                confidence=0.0,
                reason=f"评估失败: {str(e)}",
                model_used=self.model,
            )
    
    def _build_judge_prompt(
        self,
        model_answer: str,
        gold_answer: str,
        question: Optional[str],
    ) -> str:
        """构建判断提示词"""
        query_prompt = f"- Query: {question}" if question else ""
        
        return f"""
You are an expert evaluator for AI-generated responses to queries. Your task is to determine whether the AI-generated answer correctly answers the query based on the golden answer provided by a human expert.

Numerical Accuracy: 
- Rounding differences should be **ignored** if they do not meaningfully change the conclusion.
- You can allow some flexibility in accuracy. For example, 1.2 is considered similar to 1.23. Two numbers are considered similar if one can be rounded to the other.
- Fractions, percentage, and numerics could be considered similar, for example: "11 of 14" is considered equivalent to "79%" and "0.79".

Evaluation Criteria:
- If the golden answer or any of its equivalence can be inferred or generated from the AI-generated answer, then the AI-generated answer is considered correct.
- If any number, percentage, fraction, or figure in the golden answer is not present in the AI-generated answer, but can be inferred or generated from the AI-generated answer or implicitly exist in the AI-generated answer, then the AI-generated answer is considered correct.
- The AI-generated answer is considered correct if it conveys the same or similar meaning, conclusion, or rationale as the golden answer.
- If the AI-generated answer is a superset of the golden answer, it is also considered correct.
- If the AI-generated answer provides a valid answer or reasonable interpretation compared to the golden answer, it is considered correct.
- If the AI-generated answer contains subjective judgments or opinions, it is considered correct as long as they are reasonable and justifiable compared to the golden answer.

- Otherwise, the AI-generated answer is incorrect.

Inputs:
{query_prompt}
- AI-Generated Answer: {model_answer}
- Golden Answer: {gold_answer}

Your output should be ONLY a boolean value: `True` or `False`, nothing else.
"""
    
    async def judge_batch(
        self,
        answers: List[str],
        gold_answers: List[str],
        questions: Optional[List[str]] = None,
    ) -> List[JudgeResult]:
        """
        批量判断答案正确性
        
        Args:
            answers: 模型生成的答案列表
            gold_answers: 标准答案列表
            questions: 原始问题列表（可选）
        
        Returns:
            判断结果列表
        """
        tasks = []
        for i, (answer, gold) in enumerate(zip(answers, gold_answers)):
            question = questions[i] if questions else None
            tasks.append(self.judge(answer, gold, question))
        
        return await asyncio.gather(*tasks)
    
    async def close(self) -> None:
        """关闭客户端"""
        if self._client:
            await self._client.close()
            self._client = None


# 提供便捷函数
async def check_answer_equivalence(
    answer: str,
    gold_answer: str,
    question: Optional[str] = None,
    model: str = "gpt-4o-2024-11-20",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> bool:
    """
    检查答案等价性（便捷函数）
    
    Args:
        answer: 模型生成的答案
        gold_answer: 标准答案
        question: 原始问题
        model: 使用的模型
        api_key: API密钥
        base_url: API基础URL
    
    Returns:
        是否正确
    """
    evaluator = AnswerEvaluator(model=model, api_key=api_key, base_url=base_url)
    result = await evaluator.judge(answer, gold_answer, question)
    await evaluator.close()
    return result.is_correct
