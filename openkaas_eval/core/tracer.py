"""
探索路径追踪器
"""

import time
from typing import Any, Callable, Dict, List, Optional

from ..models.schemas import TraceResult, TraceStep


class RetrievalTracer:
    """探索路径追踪器 - 记录探索路径中的每一步"""
    
    def __init__(self):
        """初始化追踪器"""
        self._steps: List[TraceStep] = []
        self._start_time: Optional[float] = None
        self._question: str = ""
    
    def start(self, question: str) -> None:
        """
        开始追踪
        
        Args:
            question: 问题内容
        """
        self._steps = []
        self._start_time = time.time()
        self._question = question
    
    def trace_search(
        self,
        query: str,
        kb_id: str,
        result: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None,
        error: Optional[str] = None,
    ) -> TraceStep:
        """
        记录搜索动作
        
        Args:
            query: 搜索查询
            kb_id: 知识库ID
            result: 搜索结果
            duration_ms: 执行耗时
            error: 错误信息
        
        Returns:
            追踪步骤
        """
        step = TraceStep(
            action="search",
            params={"query": query, "kb_id": kb_id},
            result=result,
            duration_ms=duration_ms,
            error=error,
        )
        self._steps.append(step)
        return step
    
    def trace_explore(
        self,
        chunk_id: str,
        direction: str,
        result: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None,
        error: Optional[str] = None,
    ) -> TraceStep:
        """
        记录探索动作
        
        Args:
            chunk_id: 文档块ID
            direction: 探索方向 (prev/next/parent/children)
            result: 探索结果
            duration_ms: 执行耗时
            error: 错误信息
        
        Returns:
            追踪步骤
        """
        step = TraceStep(
            action="explore",
            params={"chunk_id": chunk_id, "direction": direction},
            result=result,
            duration_ms=duration_ms,
            error=error,
        )
        self._steps.append(step)
        return step
    
    def trace_get_content(
        self,
        chunk_id: str,
        result: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None,
        error: Optional[str] = None,
    ) -> TraceStep:
        """
        记录获取内容动作
        
        Args:
            chunk_id: 文档块ID
            result: 内容结果
            duration_ms: 执行耗时
            error: 错误信息
        
        Returns:
            追踪步骤
        """
        step = TraceStep(
            action="get_content",
            params={"chunk_id": chunk_id},
            result=result,
            duration_ms=duration_ms,
            error=error,
        )
        self._steps.append(step)
        return step
    
    def trace_custom(
        self,
        action: str,
        params: Dict[str, Any],
        result: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None,
        error: Optional[str] = None,
    ) -> TraceStep:
        """
        记录自定义动作
        
        Args:
            action: 动作名称
            params: 动作参数
            result: 动作结果
            duration_ms: 执行耗时
            error: 错误信息
        
        Returns:
            追踪步骤
        """
        step = TraceStep(
            action=action,
            params=params,
            result=result,
            duration_ms=duration_ms,
            error=error,
        )
        self._steps.append(step)
        return step
    
    def wrap_action(
        self,
        action: str,
        params: Dict[str, Any],
        action_func: Callable[[], Dict[str, Any]],
    ) -> TraceStep:
        """
        包装动作执行并自动记录
        
        Args:
            action: 动作名称
            params: 动作参数
            action_func: 动作执行函数
        
        Returns:
            追踪步骤
        """
        start = time.time()
        try:
            result = action_func()
            duration_ms = (time.time() - start) * 1000
            
            # 根据动作类型调用对应的 trace 方法
            if action == "search":
                return self.trace_search(
                    query=params.get("query", ""),
                    kb_id=params.get("kb_id", ""),
                    result=result,
                    duration_ms=duration_ms,
                )
            elif action == "explore":
                return self.trace_explore(
                    chunk_id=params.get("chunk_id", ""),
                    direction=params.get("direction", ""),
                    result=result,
                    duration_ms=duration_ms,
                )
            elif action == "get_content":
                return self.trace_get_content(
                    chunk_id=params.get("chunk_id", ""),
                    result=result,
                    duration_ms=duration_ms,
                )
            else:
                return self.trace_custom(
                    action=action,
                    params=params,
                    result=result,
                    duration_ms=duration_ms,
                )
        except Exception as e:
            duration_ms = (time.time() - start) * 1000
            error_msg = str(e)
            
            # 记录错误
            if action == "search":
                return self.trace_search(
                    query=params.get("query", ""),
                    kb_id=params.get("kb_id", ""),
                    duration_ms=duration_ms,
                    error=error_msg,
                )
            elif action == "explore":
                return self.trace_explore(
                    chunk_id=params.get("chunk_id", ""),
                    direction=params.get("direction", ""),
                    duration_ms=duration_ms,
                    error=error_msg,
                )
            elif action == "get_content":
                return self.trace_get_content(
                    chunk_id=params.get("chunk_id", ""),
                    duration_ms=duration_ms,
                    error=error_msg,
                )
            else:
                return self.trace_custom(
                    action=action,
                    params=params,
                    duration_ms=duration_ms,
                    error=error_msg,
                )
    
    def finalize(
        self,
        answer: str,
        success: bool = True,
        error: Optional[str] = None,
        kb_id: Optional[str] = None,
    ) -> TraceResult:
        """
        完成追踪并生成结果
        
        Args:
            answer: 生成的答案
            success: 是否成功
            error: 错误信息
            kb_id: 知识库ID
        
        Returns:
            追踪结果
        """
        total_duration_ms = None
        if self._start_time:
            total_duration_ms = (time.time() - self._start_time) * 1000
        
        return TraceResult(
            question=self._question,
            answer=answer,
            trace=self._steps,
            success=success,
            error=error,
            total_duration_ms=total_duration_ms,
            kb_id=kb_id,
        )
    
    def get_steps(self) -> List[TraceStep]:
        """获取所有追踪步骤"""
        return self._steps.copy()
    
    def get_step_count(self) -> int:
        """获取追踪步骤数量"""
        return len(self._steps)
    
    def get_last_step(self) -> Optional[TraceStep]:
        """获取最后一个追踪步骤"""
        return self._steps[-1] if self._steps else None
