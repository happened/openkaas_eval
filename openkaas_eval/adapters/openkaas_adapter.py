"""
OpenKAAS 适配器
包装 openkaas SDK 的 search/explore/get_content 方法，拦截调用并记录到 trace
"""

import asyncio
import time
from typing import Any, Dict, List, Optional

from ..core.tracer import RetrievalTracer
from ..models.schemas import TraceResult


class OpenKAASAdapter:
    """OpenKAAS 适配器 - 包装 SDK 调用并记录追踪"""
    
    def __init__(self):
        self._client = None
        self._tracer = RetrievalTracer()
    
    def _get_client(self):
        """获取 OpenKAAS 客户端"""
        if self._client is None:
            try:
                from openkaas import create_engine
                
                # Create engine instance
                self._client = create_engine()
            except ImportError:
                raise ImportError(
                    "未安装 openkaas SDK，请运行: pip install openkaas"
                )
        return self._client
    
    async def retrieve(
        self,
        question: str,
        kb_id: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> TraceResult:
        """
        执行检索并返回追踪结果
        
        Args:
            question: 问题
            kb_id: 知识库ID
            config: 配置参数
        
        Returns:
            追踪结果
        """
        self._tracer.start(question)
        config = config or {}
        
        try:
            # Step 1: 搜索
            search_result = await self._search_with_trace(
                query=question, kb_id=kb_id, config=config
            )
            
            if not search_result or not search_result.get("chunks"):
                return self._tracer.finalize(
                    answer="",
                    success=False,
                    error="搜索结果为空",
                    kb_id=kb_id,
                )
            
            # Step 2: 探索相关内容
            chunks = search_result.get("chunks", [])
            explored_content = []
            
            # 获取第一个块的内容
            if chunks:
                chunk_id = chunks[0].get("id") or chunks[0].get("chunk_id")
                if chunk_id:
                    content = await self._get_content_with_trace(chunk_id)
                    if content:
                        explored_content.append(content)
                    
                    # 探索相关块（可配置）
                    explore_depth = config.get("explore_depth", 2)
                    for _ in range(explore_depth):
                        next_chunks = await self._explore_with_trace(
                            chunk_id=chunk_id, direction="next"
                        )
                        if next_chunks:
                            for chunk in next_chunks:
                                next_id = chunk.get("id") or chunk.get("chunk_id")
                                if next_id:
                                    next_content = await self._get_content_with_trace(next_id)
                                    if next_content:
                                        explored_content.append(next_content)
                            break
            
            # Step 3: 生成答案
            answer = await self._generate_answer(question, explored_content, config)
            
            return self._tracer.finalize(
                answer=answer,
                success=True,
                kb_id=kb_id,
            )
        
        except Exception as e:
            return self._tracer.finalize(
                answer="",
                success=False,
                error=str(e),
                kb_id=kb_id,
            )
    
    async def _search_with_trace(
        self,
        query: str,
        kb_id: str,
        config: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """执行搜索并记录追踪"""
        client = self._get_client()
        start = time.time()
        
        try:
            # 调用 SDK - 使用 await 因为 tools.search 是异步的
            response = await client.tools.search(query=query, kb_id=kb_id)
            
            # 将 SearchResponse 转换为字典格式
            result = {"chunks": []}
            if hasattr(response, 'items'):
                for item in response.items:
                    chunk = {
                        "id": getattr(item, 'unit_id', ''),
                        "chunk_id": getattr(item, 'unit_id', ''),
                        "artifact_id": getattr(item, 'artifact_id', ''),
                        "score": getattr(item, 'score', 0.0),
                        "summary": getattr(item, 'summary', ''),
                        "content": getattr(item, 'content', ''),
                    }
                    result["chunks"].append(chunk)
            
            duration_ms = (time.time() - start) * 1000
            
            # 记录追踪
            self._tracer.trace_search(
                query=query,
                kb_id=kb_id,
                result=result,
                duration_ms=duration_ms,
            )
            
            return result
        
        except Exception as e:
            duration_ms = (time.time() - start) * 1000
            self._tracer.trace_search(
                query=query,
                kb_id=kb_id,
                duration_ms=duration_ms,
                error=str(e),
            )
            raise
    
    async def _explore_with_trace(
        self,
        chunk_id: str,
        direction: str = "next",
    ) -> Optional[List[Dict[str, Any]]]:
        """执行探索并记录追踪"""
        client = self._get_client()
        start = time.time()
        
        try:
            # 调用 SDK - 使用 await 因为 tools.explore 是异步的
            response = await client.tools.explore(chunk_id=chunk_id, direction=direction)
            
            # 将 ExploreResponse 转换为列表格式
            result = []
            if hasattr(response, 'children'):
                for item in response.children:
                    chunk = {
                        "id": getattr(item, 'unit_id', ''),
                        "chunk_id": getattr(item, 'unit_id', ''),
                        "artifact_id": getattr(item, 'artifact_id', ''),
                        "score": getattr(item, 'score', 0.0),
                        "summary": getattr(item, 'summary', ''),
                    }
                    result.append(chunk)
            
            duration_ms = (time.time() - start) * 1000
            
            # 记录追踪
            self._tracer.trace_explore(
                chunk_id=chunk_id,
                direction=direction,
                result=result,
                duration_ms=duration_ms,
            )
            
            return result
        
        except Exception as e:
            duration_ms = (time.time() - start) * 1000
            self._tracer.trace_explore(
                chunk_id=chunk_id,
                direction=direction,
                duration_ms=duration_ms,
                error=str(e),
            )
            return None
    
    async def _get_content_with_trace(
        self,
        chunk_id: str,
    ) -> Optional[str]:
        """获取内容并记录追踪"""
        client = self._get_client()
        start = time.time()
        
        try:
            # 调用 SDK - 使用 await 因为 tools.get_content 是异步的
            response = await client.tools.get_content(chunk_id=chunk_id)
            
            # 从 ContentResponse 中提取内容
            if hasattr(response, 'content'):
                result = response.content or ""
            else:
                result = str(response)
            
            duration_ms = (time.time() - start) * 1000
            
            # 记录追踪
            self._tracer.trace_get_content(
                chunk_id=chunk_id,
                result={"content": result[:200] + "..." if len(str(result)) > 200 else result},
                duration_ms=duration_ms,
            )
            
            return result
        
        except Exception as e:
            duration_ms = (time.time() - start) * 1000
            self._tracer.trace_get_content(
                chunk_id=chunk_id,
                duration_ms=duration_ms,
                error=str(e),
            )
            return None
    
    async def _generate_answer(
        self,
        question: str,
        content_list: List[str],
        config: Dict[str, Any],
    ) -> str:
        """生成答案（使用 LLM）"""
        # 如果配置了答案生成模型，使用它
        answer_model = config.get("answer_model")
        if answer_model:
            try:
                from openai import AsyncOpenAI
                
                client = AsyncOpenAI(
                    api_key=config.get("llm_api_key"),
                    base_url=config.get("llm_base_url"),
                )
                
                context = "\n\n".join(content_list)
                prompt = f"""根据以下上下文回答问题。

上下文：
{context}

问题：{question}

请给出简洁准确的答案："""
                
                response = await client.chat.completions.create(
                    model=answer_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                
                return response.choices[0].message.content.strip()
            
            except Exception as e:
                return f"答案生成失败: {str(e)}"
        
        # 否则返回简单的拼接结果
        if content_list:
            return f"找到 {len(content_list)} 个相关内容块，但未配置答案生成模型"
        else:
            return "未找到相关内容"
    
    def get_tracer(self) -> RetrievalTracer:
        """获取追踪器"""
        return self._tracer


# 提供便捷的检索函数
async def retrieve_with_openkaas(
    question: str,
    kb_id: str,
    openkaas_config: Dict[str, Any],
) -> TraceResult:
    adapter = OpenKAASAdapter()
    return await adapter.retrieve(question, kb_id, openkaas_config)
