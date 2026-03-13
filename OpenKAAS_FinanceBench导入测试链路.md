# OpenKAAS FinanceBench 导入与测试链路

## 目标

在当前仓库基于 OpenKAAS（参考 `README_zh.md`）完成：

1. 导入 FinanceBench PDF 到 OpenKAAS。
2. 对应问题执行 `search` 检索。
3. 用检索证据生成回答并输出结果报告。

## 关键文件

- 脚本：`/Users/a1234/project/openkaas_framework/openkaas_eval/scripts/run_openkaas_financebench_chain.py`
- 配置：`/Users/a1234/project/openkaas_framework/openkaas_eval/configs/openkaas_eval.toml`
- 输出目录：`/Users/a1234/project/openkaas_framework/openkaas_eval/tmp/financebench_chain/<timestamp>/`

## 运行环境

```bash
source /Users/a1234/software/anaconda3/bin/activate openkaas
export OPENKAAS_API_KEY=你的KEY
export OPENKAAS_BASE_URL=https://api.tokenpony.cn/v1
```

说明：

- 检索阶段：使用 OpenKAAS `search`（与导入同链路）。
- 回答与评测阶段：单独调用 LLM（与检索分离），使用 `OPENKAAS_API_KEY` 和 `OPENKAAS_BASE_URL`。

## 冒烟（正常 manual 流程，优先小 PDF，2 个样本）

```bash
python scripts/run_openkaas_financebench_chain.py \
  --max-docs 2 \
  --selection-mode smallest \
  --top-k 3
```

## 扩展到 5 个 PDF

```bash
python scripts/run_openkaas_financebench_chain.py \
  --max-docs 5 \
  --selection-mode smallest \
  --top-k 5
```

可选模型参数（回答模型与评测模型）：

```bash
python scripts/run_openkaas_financebench_chain.py \
  --answer-model glm-5 \
  --judge-model glm-5
```

如需加速可关闭 manual 摘要 LLM：

```bash
python scripts/run_openkaas_financebench_chain.py --disable-manual-summary-llm
```

## 结果说明

每次运行会产出：

- `report.json`：完整导入/检索/回答数据。
- `report.md`：摘要表格（问题、文档、预测、简单重叠分数）。

其中 `report.json` 会单独保存三阶段数据：

- `retrieval_results`：仅检索证据
- `answer_results`：仅 LLM 回答
- `eval_results`：仅 LLM 等价评测
