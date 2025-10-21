from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, List

import pandas as pd
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class _DataRepo:
    by_name: Dict[str, pd.DataFrame]


class DataLoadService:
    """
    数据加载服务（单例）。
    - 内存中维护 {name: DataFrame}
    - 约定存在列 'timestamp'（单位秒或可比较）
    """

    def __init__(self) -> None:
        self._repo = _DataRepo(by_name={})
        logger.info("数据加载服务已初始化 ⚙️")

    # 方法1：读取 csv 到内存
    def load_csv(self, path: str, name: Optional[str] = None) -> str:
        df = pd.read_csv(path)
        cols = {c.lower(): c for c in df.columns}
        if "timestamp" not in cols:
            # 对 LLM 的错误提示必须是英文
            raise ValueError("CSV must contain a 'timestamp' column")
        # 规范化列名为小写 timestamp，避免大小写差异
        real_ts_col = cols["timestamp"]
        if real_ts_col != "timestamp":
            df = df.rename(columns={real_ts_col: "timestamp"})
        use_name = name or path.split("/")[-1]
        self._repo.by_name[use_name] = df
        logger.info("加载CSV ✅", name=use_name, rows=len(df), columns=list(df.columns))
        return use_name

    # 方法2：显示当前加载的文件名
    def list_files(self) -> List[str]:
        logger.debug("list loaded files", total=len(self._repo.by_name))
        return sorted(self._repo.by_name.keys())

    # 方法3：获取指定文件名内容的 desc
    def describe(self, name: str) -> dict:
        if name not in self._repo.by_name:
            raise KeyError(f"file not loaded: {name}")
        desc = self._repo.by_name[name].describe(include="all").to_dict()
        logger.debug("describe df", name=name)
        return desc

    # 方法4：按 timestamp 范围获取行，支持 limit
    def query(self, name: str, start_ts: float, end_ts: float, limit: int = 1000) -> pd.DataFrame:
        if name not in self._repo.by_name:
            raise KeyError(f"file not loaded: {name}")
        if limit <= 0:
            raise ValueError("limit must be positive")
        df = self._repo.by_name[name]
        s, e = (start_ts, end_ts) if start_ts <= end_ts else (end_ts, start_ts)
        mask = (df["timestamp"] >= s) & (df["timestamp"] <= e)
        out = df.loc[mask].head(limit)
        logger.debug("query result", name=name, start=s, end=e, rows=len(out))
        return out


# 单例管理
_service_singleton: Optional[DataLoadService] = None


def get_data_load_service() -> DataLoadService:
    global _service_singleton
    if _service_singleton is None:
        _service_singleton = DataLoadService()
    return _service_singleton
