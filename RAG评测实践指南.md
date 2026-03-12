# FinanceBench RAG评测实践指南

> 本指南详细说明如何使用FinanceBench数据集评测自定义RAG方案

---

## 目录

1. [环境准备](#1-环境准备)
2. [数据集说明](#2-数据集说明)
3. [评测流程总览](#3-评测流程总览)
4. [Step 1: 加载数据集](#4-step-1-加载数据集)
5. [Step 2: 实现你的RAG](#5-step-2-实现你的rag)
6. [Step 3: 运行评测](#6-step-3-运行评测)
7. [Step 4: 评估结果](#7-step-4-评估结果)
8. [完整示例代码](#8-完整示例代码)
9. [常见问题](#9-常见问题)

---

## 1. 环境准备

### 1.1 安装依赖

```bash
# 基础依赖
pip install pandas numpy tqdm python-dotenv

# PDF解析
pip install pymupdf

# LangChain RAG实现（可选，如果使用LangChain）
pip install langchain langchain-openai langchain-community chromadb

# OpenAI API（用于答案评估）
pip install openai
```

### 1.2 配置API密钥

在项目根目录创建 `.env` 文件：

```bash
# OpenAI API（用于答案评估）
OPENAI_API_KEY=sk-your-openai-api-key

# 如果使用其他LLM服务
ANTHROPIC_API_KEY=your-anthropic-key
DEEPSEEK_API_KEY=your-deepseek-key
```

### 1.3 目录结构确认

```
openkaas_eval/
├── financebench/                          # 数据集目录
│   ├── data/
│   │   ├── financebench_open_source.jsonl # 问题数据 (150条)
│   │   └── financebench_document_information.jsonl # 文档元数据
│   ├── pdfs/                              # 财务报告PDF (368个)
│   └── evaluation_playground.ipynb        # 官方评测示例
├── Mafin2.5-FinanceBench/                 # Mafin评测代码
│   ├── eval.py                            # 答案评估脚本
│   ├── result_gpt4o.json                  # 结果示例
│   └── human_evaluations/                 # 人工评估标签
└── RAG评测实践指南.md                      # 本文档
```

---

## 2. 数据集说明

### 2.1 问题数据格式 (`financebench_open_source.jsonl`)

每行一个JSON对象：

```json
{
  "financebench_id": "financebench_id_03029",
  "company": "3M",
  "doc_name": "3M_2018_10K",
  "question": "What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
  "answer": "$1577.00",
  "justification": "The metric capital expenditures was directly extracted...",
  "question_type": "metrics-generated",
  "question_reasoning": "Information extraction",
  "evidence": [
    {
      "evidence_text": "Purchases of property, plant and equipment (PP&E)...",
      "doc_name": "3M_2018_10K",
      "evidence_page_num": 47,
      "evidence_text_full_page": "..."
    }
  ]
}
```

### 2.2 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `financebench_id` | str | 唯一问题标识 |
| `question` | str | 问题文本 |
| `answer` | str | 标准答案（人工标注） |
| `doc_name` | str | 关联的PDF文档名 |
| `question_type` | str | 问题类型：`metrics-generated`/`domain-relevant`/`novel-generated` |
| `evidence` | list | 证据列表（包含原文页面内容） |

### 2.3 问题类型分布

| 类型 | 数量 | 示例 |
|------|------|------|
| `metrics-generated` | 50 | "What is the FY2018 capital expenditure?" |
| `domain-relevant` | 50 | "Is 3M a capital-intensive business?" |
| `novel-generated` | 50 | "Does 3M maintain a stable dividend trend?" |

---

## 3. 评测流程总览

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         RAG评测完整流程                                  │
└─────────────────────────────────────────────────────────────────────────┘

    ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
    │ Step 1   │     │ Step 2   │     │ Step 3   │     │ Step 4   │
    │ 加载数据  │ ──> │ RAG回答   │ ──> │ 保存结果  │ ──> │ 评估正确率│
    └──────────┘     └──────────┘     └──────────┘     └──────────┘
         │                │                │                │
         ▼                ▼                ▼                ▼
    ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
    │ 150个问题 │     │ 你的RAG  │     │ JSON文件  │     │ LLM评估  │
    │ 368个PDF │     │ 检索+生成│     │          │     │ 准确率%  │
    └──────────┘     └──────────┘     └──────────┘     └──────────┘
```

---

## 4. Step 1: 加载数据集

```python
import pandas as pd
import os

# 路径配置
DATA_DIR = "./financebench/data"
PDFS_DIR = "./financebench/pdfs"

# 加载问题数据
df_questions = pd.read_json(
    os.path.join(DATA_DIR, "financebench_open_source.jsonl"), 
    lines=True
)

# 加载文档元数据
df_meta = pd.read_json(
    os.path.join(DATA_DIR, "financebench_document_information.jsonl"), 
    lines=True
)

# 合并数据
df_full = pd.merge(df_questions, df_meta, on="doc_name")

print(f"问题总数: {len(df_questions)}")  # 150
print(f"文档总数: {df_questions['doc_name'].nunique()}")  # 84
print(f"公司数量: {df_questions['company'].nunique()}")

# 查看数据样例
print(df_questions[['question', 'answer', 'company', 'doc_name']].head())
```

---

## 5. Step 2: 实现你的RAG

### 5.1 RAG接口定义

你的RAG需要实现以下接口：

```python
from abc import ABC, abstractmethod
from typing import List, Optional

class BaseRAG(ABC):
    """RAG基类接口"""
    
    @abstractmethod
    def __init__(self, pdfs_dir: str, **kwargs):
        """初始化RAG系统，加载/构建索引"""
        pass
    
    @abstractmethod
    def query(self, question: str, doc_name: Optional[str] = None) -> str:
        """
        核心方法：给定问题，返回答案
        
        参数:
            question: 问题文本
            doc_name: 指定检索的文档（可选，用于singleStore模式）
        
        返回:
            answer: 生成的答案文本
        """
        pass
    
    @abstractmethod
    def retrieve(self, question: str, doc_name: Optional[str] = None, top_k: int = 5) -> List[str]:
        """
        检索相关文档片段（可选实现，用于分析检索质量）
        
        返回:
            chunks: 检索到的文本片段列表
        """
        pass
```

### 5.2 实现示例（基于LangChain）

```python
from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
import os

class LangChainRAG:
    """基于LangChain的RAG实现"""
    
    def __init__(self, pdfs_dir: str, vectorstore_dir: str = "./vectorstores"):
        self.pdfs_dir = pdfs_dir
        self.vectorstore_dir = vectorstore_dir
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(model_name="gpt-4o", temperature=0)
        self.vectorstores = {}
        
        os.makedirs(vectorstore_dir, exist_ok=True)
    
    def _get_or_create_vectorstore(self, doc_name: str):
        """获取或创建向量存储"""
        if doc_name in self.vectorstores:
            return self.vectorstores[doc_name]
        
        persist_dir = os.path.join(self.vectorstore_dir, doc_name)
        
        # 检查是否已有向量存储
        if os.path.exists(persist_dir):
            vectordb = Chroma(
                persist_directory=persist_dir, 
                embedding_function=self.embeddings
            )
        else:
            # 构建新的向量存储
            pdf_path = os.path.join(self.pdfs_dir, f"{doc_name}.pdf")
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF not found: {pdf_path}")
            
            # 加载PDF
            loader = PyMuPDFLoader(pdf_path)
            documents = loader.load()
            
            # 分块
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1024,
                chunk_overlap=30
            )
            texts = text_splitter.split_documents(documents)
            
            # 构建向量存储
            os.makedirs(persist_dir, exist_ok=True)
            vectordb = Chroma.from_documents(
                texts, 
                self.embeddings, 
                persist_directory=persist_dir
            )
            vectordb.persist()
        
        self.vectorstores[doc_name] = vectordb
        return vectordb
    
    def query(self, question: str, doc_name: str = None) -> str:
        """执行问答"""
        vectordb = self._get_or_create_vectorstore(doc_name)
        
        qa = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=vectordb.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=False
        )
        
        result = qa(question)
        return result["result"]
    
    def retrieve(self, question: str, doc_name: str = None, top_k: int = 5) -> List[str]:
        """检索相关片段"""
        vectordb = self._get_or_create_vectorstore(doc_name)
        retriever = vectordb.as_retriever(search_kwargs={"k": top_k})
        docs = retriever.get_relevant_documents(question)
        return [doc.page_content for doc in docs]
```

### 5.3 实现示例（自定义RAG）

```python
class CustomRAG:
    """你的自定义RAG实现"""
    
    def __init__(self, pdfs_dir: str, **kwargs):
        """
        初始化你的RAG系统
        
        TODO:
        1. 加载你的向量模型/索引
        2. 加载你的LLM
        3. 准备其他必要组件
        """
        self.pdfs_dir = pdfs_dir
        # TODO: 你的初始化代码
        pass
    
    def query(self, question: str, doc_name: str = None) -> str:
        """
        执行问答
        
        流程:
        1. 根据question检索相关文档片段
        2. 使用LLM基于检索结果生成答案
        3. 返回答案文本
        """
        # TODO: 实现你的检索逻辑
        retrieved_chunks = self.retrieve(question, doc_name)
        
        # TODO: 实现你的生成逻辑
        # context = "\n".join(retrieved_chunks)
        # prompt = f"基于以下内容回答问题：\n{context}\n\n问题：{question}"
        # answer = self.llm.generate(prompt)
        
        return "your_answer"
    
    def retrieve(self, question: str, doc_name: str = None, top_k: int = 5) -> List[str]:
        """检索相关文档片段"""
        # TODO: 实现你的检索逻辑
        return []
```

---

## 6. Step 3: 运行评测

### 6.1 评测脚本

```python
import json
from tqdm import tqdm
from datetime import datetime

def run_evaluation(rag, df_questions, output_file: str):
    """
    运行完整评测
    
    参数:
        rag: RAG实例
        df_questions: 问题DataFrame
        output_file: 结果输出文件路径
    """
    results = []
    
    print(f"开始评测，共 {len(df_questions)} 个问题...")
    
    for idx, row in tqdm(df_questions.iterrows(), total=len(df_questions)):
        try:
            # 调用RAG生成答案
            answer = rag.query(
                question=row["question"],
                doc_name=row["doc_name"]
            )
            
            results.append({
                "id": idx,
                "financebench_id": row["financebench_id"],
                "question": row["question"],
                "label": "AL",  # 初始标签，后续评估会更新
                "benchmark_answer": row["answer"],
                "your_answer": answer,
                "doc_name": row["doc_name"],
                "company": row["company"]
            })
            
        except Exception as e:
            print(f"Error on question {idx}: {e}")
            results.append({
                "id": idx,
                "financebench_id": row["financebench_id"],
                "question": row["question"],
                "label": "ERROR",
                "benchmark_answer": row["answer"],
                "your_answer": f"ERROR: {str(e)}",
                "doc_name": row["doc_name"],
                "company": row["company"]
            })
    
    # 保存结果
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"评测完成，结果已保存到: {output_file}")
    return results

# 运行评测
if __name__ == "__main__":
    # 初始化你的RAG
    rag = CustomRAG(pdfs_dir="./financebench/pdfs")
    # 或
    # rag = LangChainRAG(pdfs_dir="./financebench/pdfs")
    
    # 运行评测
    results = run_evaluation(
        rag=rag,
        df_questions=df_questions,
        output_file="./your_rag_results.json"
    )
```

### 6.2 结果文件格式

```json
[
  {
    "id": 0,
    "financebench_id": "financebench_id_03029",
    "question": "What is the FY2018 capital expenditure amount for 3M?",
    "label": "AL",
    "benchmark_answer": "$1577.00",
    "your_answer": "The FY2018 capital expenditure for 3M is $1,577 million.",
    "doc_name": "3M_2018_10K",
    "company": "3M"
  }
]
```

---

## 7. Step 4: 评估结果

### 7.1 使用Mafin的eval.py评估

```python
# 修改 Mafin2.5-FinanceBench/eval.py

# 1. 配置API密钥
OPENAI_API_KEY = "your-openai-api-key"

# 2. 修改文件路径
file_path = "your_rag_results.json"

# 3. 修改字段名（如果需要）
# 将 "mafin_answer" 改为 "your_answer"
```

### 7.2 评估脚本

```python
import asyncio
import json
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

OPENAI_API_KEY = "your-api-key"

async def check_answer_equivalence(answer, gold_answer, question, model="gpt-4o"):
    """使用LLM判断答案等价性"""
    
    prompt = f"""
You are an expert evaluator for AI-generated responses.

Numerical Accuracy: 
- Rounding differences should be ignored if they do not change the conclusion.
- 1.2 is considered similar to 1.23.
- "11 of 14" is equivalent to "79%" and "0.79".

Evaluation Criteria:
- If the golden answer can be inferred from the AI answer → correct
- Same meaning/conclusion/rationale → correct
- Superset of golden answer → correct
- Otherwise → incorrect

Question: {question}
AI-Generated Answer: {answer}
Golden Answer: {gold_answer}

Output ONLY: True or False
"""
    
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    
    for _ in range(3):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            result = response.choices[0].message.content.lower()
            await client.close()
            return "true" in result
        except Exception as e:
            print(f"Error: {e}")
    
    await client.close()
    return False

async def evaluate_results(results_file: str, model="gpt-4o"):
    """评估结果文件"""
    with open(results_file, "r", encoding="utf-8") as f:
        results = json.load(f)
    
    tasks = []
    for r in results:
        tasks.append(check_answer_equivalence(
            answer=r["your_answer"],
            gold_answer=r["benchmark_answer"],
            question=r["question"],
            model=model
        ))
    
    evaluations = await tqdm.gather(*tasks, desc="Evaluating")
    
    # 计算准确率
    correct = sum(evaluations)
    total = len(evaluations)
    accuracy = correct / total * 100
    
    print(f"\n=== 评估结果 ===")
    print(f"总问题数: {total}")
    print(f"正确数: {correct}")
    print(f"准确率: {accuracy:.2f}%")
    
    # 更新结果标签
    for i, is_correct in enumerate(evaluations):
        results[i]["label"] = "AL" if is_correct else "NAL"
    
    # 保存更新后的结果
    output_file = results_file.replace(".json", "_evaluated.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"详细结果已保存到: {output_file}")
    return accuracy

# 运行评估
if __name__ == "__main__":
    asyncio.run(evaluate_results("./your_rag_results.json"))
```

### 7.3 评估标签说明

| 标签 | 含义 | 说明 |
|------|------|------|
| **AL** | Answers Aligned | 答案正确，与标准答案对齐 |
| **NAL** | Not Aligned | 答案错误，未对齐 |

更详细的人工评估标签（可选）：

| 标签 | 含义 |
|------|------|
| **BE** | Benchmark Error - 标准答案有误 |
| **MVA** | Multiple Valid Approaches - 多种有效方法 |
| **SEDC** | Same Evidence Different Conclusion - 同证据不同结论 |

---

## 8. 完整示例代码

创建 `run_benchmark.py`：

```python
#!/usr/bin/env python3
"""
FinanceBench RAG评测脚本

使用方法:
    python run_benchmark.py --rag your_rag_module --output results.json
"""

import argparse
import json
import os
import asyncio
from datetime import datetime
from typing import List, Optional

import pandas as pd
from tqdm import tqdm
from openai import AsyncOpenAI


# ============================================================================
# 配置
# ============================================================================

DATA_DIR = "./financebench/data"
PDFS_DIR = "./financebench/pdfs"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")


# ============================================================================
# 数据加载
# ============================================================================

def load_dataset():
    """加载FinanceBench数据集"""
    df_questions = pd.read_json(
        os.path.join(DATA_DIR, "financebench_open_source.jsonl"), 
        lines=True
    )
    df_meta = pd.read_json(
        os.path.join(DATA_DIR, "financebench_document_information.jsonl"), 
        lines=True
    )
    df_full = pd.merge(df_questions, df_meta, on="doc_name")
    return df_questions, df_full


# ============================================================================
# RAG接口
# ============================================================================

class BaseRAG:
    """RAG基类，继承此类实现你的RAG"""
    
    def __init__(self, pdfs_dir: str, **kwargs):
        raise NotImplementedError
    
    def query(self, question: str, doc_name: Optional[str] = None) -> str:
        raise NotImplementedError


class MockRAG(BaseRAG):
    """Mock RAG，用于测试流程"""
    
    def __init__(self, pdfs_dir: str, **kwargs):
        self.pdfs_dir = pdfs_dir
    
    def query(self, question: str, doc_name: Optional[str] = None) -> str:
        return "[Mock Answer] This is a placeholder response."


# ============================================================================
# 评测逻辑
# ============================================================================

async def evaluate_answer(answer: str, gold_answer: str, question: str) -> bool:
    """评估单个答案"""
    prompt = f"""
Evaluate if the AI answer is equivalent to the golden answer.

Rules:
- Numerical differences within rounding tolerance are acceptable
- Percentages, fractions, and decimals are equivalent (e.g., 79% = 0.79)
- Same meaning/conclusion = correct

Question: {question}
AI Answer: {answer}
Golden Answer: {gold_answer}

Output ONLY: True or False
"""
    
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    try:
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        result = response.choices[0].message.content.lower()
        return "true" in result
    finally:
        await client.close()


async def run_evaluation(rag: BaseRAG, df_questions: pd.DataFrame, output_file: str):
    """运行完整评测"""
    results = []
    
    print(f"Running evaluation on {len(df_questions)} questions...")
    
    # Step 1: 生成答案
    for idx, row in tqdm(df_questions.iterrows(), total=len(df_questions)):
        try:
            answer = rag.query(row["question"], row["doc_name"])
        except Exception as e:
            answer = f"ERROR: {str(e)}"
        
        results.append({
            "id": idx,
            "financebench_id": row["financebench_id"],
            "question": row["question"],
            "benchmark_answer": row["answer"],
            "your_answer": answer,
            "doc_name": row["doc_name"],
            "company": row["company"]
        })
    
    # Step 2: 评估答案
    print("\nEvaluating answers...")
    tasks = [
        evaluate_answer(r["your_answer"], r["benchmark_answer"], r["question"])
        for r in results
    ]
    evaluations = await tqdm.gather(*tasks)
    
    # Step 3: 计算结果
    correct = sum(evaluations)
    total = len(evaluations)
    accuracy = correct / total * 100
    
    for i, is_correct in enumerate(evaluations):
        results[i]["label"] = "AL" if is_correct else "NAL"
    
    # Step 4: 保存结果
    output = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "total_questions": total,
            "correct": correct,
            "accuracy": f"{accuracy:.2f}%"
        },
        "results": results
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*50}")
    print(f"Evaluation Complete")
    print(f"{'='*50}")
    print(f"Total Questions: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Results saved to: {output_file}")
    
    return accuracy


# ============================================================================
# 主程序
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="FinanceBench RAG Evaluation")
    parser.add_argument("--output", "-o", default="benchmark_results.json", 
                        help="Output file path")
    parser.add_argument("--rag", default="mock", 
                        help="RAG implementation (mock, langchain, custom)")
    args = parser.parse_args()
    
    # 加载数据
    df_questions, df_full = load_dataset()
    
    # 初始化RAG
    if args.rag == "mock":
        rag = MockRAG(PDFS_DIR)
    else:
        # 动态加载自定义RAG
        # from your_module import YourRAG
        # rag = YourRAG(PDFS_DIR)
        raise ValueError(f"Unknown RAG: {args.rag}")
    
    # 运行评测
    asyncio.run(run_evaluation(rag, df_questions, args.output))


if __name__ == "__main__":
    main()
```

### 运行方式

```bash
# 使用Mock RAG测试流程
python run_benchmark.py --rag mock --output test_results.json

# 使用你的RAG
python run_benchmark.py --rag custom --output my_rag_results.json
```

---

## 9. 常见问题

### Q1: 如何获取完整的10,231条问题数据？

联系 FinanceBench 团队：contact@patronus.ai

### Q2: 评测模式如何选择？

| 模式 | 适用场景 |
|------|----------|
| `singleStore` | 测试单文档检索精度 |
| `sharedStore` | 真实场景模拟（推荐） |

### Q3: 准确率多少算好？

| 方案 | 准确率 |
|------|--------|
| GPT-4 + Vector Store | ~19% |
| Mafin 2.5 | 98.7% |
| Quantly | 94% |

### Q4: PDF文档加载失败？

检查文件路径和命名：
```
financebench/pdfs/3M_2018_10K.pdf
financebench/pdfs/AMAZON_2021_10K.pdf
```

### Q5: 评估API调用超限？

- 使用混合评估（减少调用）
- 添加延迟和重试
- 考虑使用本地LLM评估

---

## 附录

### A. 相关链接

- FinanceBench论文: https://arxiv.org/abs/2311.11944
- FinanceBench GitHub: https://github.com/patronus-ai/financebench
- Mafin2.5: http://pageindex.ai/

### B. 参考实现

- `financebench/evaluation_playground.ipynb` - 官方评测代码
- `Mafin2.5-FinanceBench/eval.py` - 答案评估代码

---

*最后更新: 2024年*
