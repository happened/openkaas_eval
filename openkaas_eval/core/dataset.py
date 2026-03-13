"""
FinanceBench 数据集加载器
"""

import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd


class FinanceBenchLoader:
    """FinanceBench 数据集加载器"""
    
    def __init__(self, data_dir: str = "financebench"):
        """
        初始化数据加载器
        
        Args:
            data_dir: 数据集目录路径
        """
        self.data_dir = data_dir
        self._data: List[Dict[str, Any]] = []
        self._loaded = False
    
    def load(self, file_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        加载数据集
        
        Args:
            file_path: 数据文件路径，默认使用 data_dir 下的数据
        
        Returns:
            数据列表
        """
        if file_path:
            return self._load_from_file(file_path)
        
        # 尝试加载 financebench/data 目录下的数据
        data_path = os.path.join(self.data_dir, "data")
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据目录不存在: {data_path}")
        
        # 尝试加载 JSON 或 CSV 或 JSONL 文件
        # 优先加载 open_source 文件 (包含问答数据)
        files = sorted(os.listdir(data_path))
        for filename in files:
            if "open_source" in filename and filename.endswith(".jsonl"):
                self._data = self._load_from_jsonl(os.path.join(data_path, filename))
                self._loaded = True
                break
        
        # 如果没找到 open_source 文件，尝试其他文件
        if not self._loaded:
            for filename in files:
                if filename.endswith(".json"):
                    self._data = self._load_from_file(os.path.join(data_path, filename))
                    self._loaded = True
                    break
                elif filename.endswith(".jsonl"):
                    self._data = self._load_from_jsonl(os.path.join(data_path, filename))
                    self._loaded = True
                    break
                elif filename.endswith(".csv"):
                    self._data = self._load_from_csv(os.path.join(data_path, filename))
                    self._loaded = True
                    break
            raise FileNotFoundError(f"未找到数据文件: {data_path}")
        
        return self._data
    
    def _load_from_file(self, file_path: str) -> List[Dict[str, Any]]:
        """从 JSON 文件加载数据"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 支持多种格式
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "data" in data:
            return data["data"]
        else:
            return [data]
    
    def _load_from_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        """从 JSONL 文件加载数据"""
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
    
    def _load_from_csv(self, file_path: str) -> List[Dict[str, Any]]:
        """从 CSV 文件加载数据"""
        df = pd.read_csv(file_path)
        return df.to_dict("records")
    def get_questions(
        self,
        limit: Optional[int] = None,
        labels: Optional[List[str]] = None,
        question_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        获取问题列表
        
        Args:
            limit: 限制返回数量
            labels: 按标签过滤
            question_ids: 按问题ID过滤
        
        Returns:
            问题列表
        """
        if not self._loaded:
            self.load()
        
        questions = self._data
        
        # 按标签过滤
        if labels:
            questions = [q for q in questions if q.get("label") in labels]
        
        # 按问题ID过滤
        if question_ids:
            questions = [q for q in questions if q.get("id") in question_ids or q.get("question_id") in question_ids]
        
        # 限制数量
        if limit:
            questions = questions[:limit]
        
        return questions
    
    def get_question_by_id(self, question_id: str) -> Optional[Dict[str, Any]]:
        """
        根据ID获取单个问题
        
        Args:
            question_id: 问题ID
        
        Returns:
            问题数据或 None
        """
        if not self._loaded:
            self.load()
        
        for q in self._data:
            if q.get("id") == question_id or q.get("question_id") == question_id:
                return q
        
        return None
    
    def normalize_question(self, question_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        标准化问题数据格式
        
        Args:
            question_data: 原始问题数据
        
        Returns:
            标准化后的问题数据
        """
        # 确保有必要的字段
        normalized = {
            "question_id": question_data.get("financebench_id") or question_data.get("id") or question_data.get("question_id") or question_data.get("fb_id", ""),
            "question": question_data.get("question", ""),
            "gold_answer": question_data.get("answer") or question_data.get("gold_answer") or question_data.get("benchmark_answer", ""),
            "label": question_data.get("label", ""),
            "doc_name": question_data.get("doc_name") or question_data.get("document", ""),
            "page_num": question_data.get("page_num") or question_data.get("page", ""),
        }
        
        # 保留其他字段
        for key, value in question_data.items():
            if key not in normalized:
                normalized[key] = value
        
        return normalized
    
    def __len__(self) -> int:
        """返回数据集大小"""
        if not self._loaded:
            self.load()
        return len(self._data)
    
    def __iter__(self):
        """迭代数据集"""
        if not self._loaded:
            self.load()
        return iter(self._data)
