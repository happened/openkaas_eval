"""
OpenKAAS Eval 基础用法示例
"""

import asyncio

from openkaas_eval import (
    EvalRunner,
    FinanceBenchLoader,
    OpenKAASAdapter,
    TraceResult,
)
from openkaas_eval.config import eval_config


async def example_single_question():
    adapter = OpenKAASAdapter()
    question = "What is the revenue of Apple in 2023?"
    result = await adapter.retrieve(question, kb_id="finance-kb")
    
    print(f"问题: {question}")
    print(f"答案: {result.answer}")
    print(f"成功: {result.success}")
    print(f"步骤数: {len(result.trace)}")


async def example_batch_evaluation():
    runner = EvalRunner(data_dir="financebench")
    
    async def retrieve_func(question: str, kb_id: str, config: dict) -> TraceResult:
        adapter = OpenKAASAdapter()
        return await adapter.retrieve(question, kb_id, config)
    
    settings = eval_config.get_eval_settings()
    results = await runner.run_from_dataset(
        retrieve_func=retrieve_func,
        kb_id="finance-kb",
        limit=10,
    )
    
    metrics = runner.calculate_metrics(results)
    print(f"总问题数: {metrics['total']}")
    print(f"正确数: {metrics['correct']}")
    print(f"准确率: {metrics['accuracy']:.2%}")
    
    runner.save_results(results, "output/results.json")


if __name__ == "__main__":
    asyncio.run(example_single_question())
