# OpenKAAS Eval

评测内核，纯 Python 库，无 UI 依赖。

## 配置系统

openkaas_eval 复用 openkaas SDK 的配置系统，仅添加评测专属配置。

### 配置文件

创建 `openkaas_eval.toml`（仅需 `[eval]` 部分）：

```toml
[eval]
# Judge/Analyzer 模型（api_key/base_url 自动继承 openkaas SDK 配置）
judge_model = "glm-5"
analyzer_model = "glm-5"

# 可选：覆盖 LLM 连接（如与 openkaas SDK 不同）
# llm_api_key = "OPENKAAS_API_KEY"
# llm_base_url = "http://101.126.10.30:53000/v1"

# 评测运行时设置
default_kb_id = "default"
max_concurrent = 5
explore_depth = 2
```

### 配置加载优先级

1. 显式指定路径 → `eval_config.reload(config_path="...")`
2. 当前目录 `./openkaas_eval.toml`
3. 包默认配置

### API 密钥解析

配置文件中使用占位符（如 `"OPENKAAS_API_KEY"`），运行时从环境变量解析：

```toml
[eval]
llm_api_key = "OPENKAAS_API_KEY"  # → os.environ.get("OPENKAAS_API_KEY")
```

### 使用方式

```python
from openkaas_eval import AnswerEvaluator, ErrorAnalyzer, EvalRunner, eval_config

# 自动使用配置默认值
evaluator = AnswerEvaluator()
analyzer = ErrorAnalyzer()
runner = EvalRunner()

# 显式覆盖
evaluator = AnswerEvaluator(model="gpt-4o", api_key="...", base_url="...")

# 直接访问配置
settings = eval_config.get_eval_settings()
print(settings.judge_model)  # "glm-5"

judge_cfg = eval_config.get_judge_config()
print(judge_cfg.api_key)  # 从 openkaas SDK 配置继承
print(judge_cfg.base_url)  # 从 openkaas SDK 配置继承
```

### 配置继承

```
openkaas SDK: openkaas.toml → Config → get_llm_config()
                                    ↓
openkaas_eval: openkaas_eval.toml → eval_config → get_judge_config()
                                    ↑
                                    └── api_key/base_url 回退到 SDK 配置
```

## 安装

```bash
pip install openkaas-eval
```

依赖：`openkaas` SDK

## 核心组件

| 组件 | 说明 |
|------|------|
| `AnswerEvaluator` | 答案评估器，使用 LLM 判断正确性 |
| `ErrorAnalyzer` | 错误分析器，诊断失败原因 |
| `EvalRunner` | 评测执行器，协调完整流程 |
| `OpenKAASAdapter` | OpenKAAS SDK 适配器 |
| `FinanceBenchLoader` | FinanceBench 数据集加载器 |

## 示例

```python
import asyncio
from openkaas_eval import EvalRunner, OpenKAASAdapter

async def main():
    runner = EvalRunner(data_dir="financebench")
    
    async def retrieve_func(question, kb_id, config):
        adapter = OpenKAASAdapter()
        return await adapter.retrieve(question, kb_id, config)
    
    results = await runner.run_from_dataset(
        retrieve_func=retrieve_func,
        kb_id="finance-kb",
        limit=10,
    )
    
    metrics = runner.calculate_metrics(results)
    print(f"准确率: {metrics['accuracy']:.2%}")

asyncio.run(main())
```

## 测试

```bash
OPENKAAS_API_KEY=sk-xxx python -c "
from openkaas_eval import AnswerEvaluator, eval_config

# 验证配置加载
settings = eval_config.get_eval_settings()
print(f'judge_model: {settings.judge_model}')

# 验证组件实例化
e = AnswerEvaluator()
print(f'evaluator model: {e.model}')
"
```
