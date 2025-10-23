from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, List
from pathlib import Path

import pandas as pd
import structlog

from agent.common.pandas_cache import load_csv_with_cache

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

    def __init__(self, cache_dir : str | None = None) -> None:
        self._repo = _DataRepo(by_name={})
        # cache 目录，用于存放 pandas 快速读取的中间文件（pickle）
        self.cache_dir = Path(".cache/data_load" if cache_dir is None else cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("数据加载服务已初始化 ⚙️", cache_dir=str(self.cache_dir))

    # 方法1：读取 csv 到内存（如文件名已存在则合并；列不匹配则报错）
    def load_csv(self, path: str, name: Optional[str] = None) -> str:
        # 使用带缓存的读取，加速重复加载
        df = load_csv_with_cache(path, self.cache_dir)
        use_name = name or Path(path).name

        # 如果已有同名数据，则先检查列完全一致，否则报错，然后进行合并
        if use_name in self._repo.by_name:
            existing = self._repo.by_name[use_name]
            # 列名顺序不要求一致，但集合需要一致
            if set(existing.columns) != set(df.columns):
                raise ValueError(
                    f"Columns mismatch for '{use_name}': existing={list(existing.columns)}, incoming={list(df.columns)}"
                )
            merged = pd.concat([existing, df], ignore_index=True)
            # 可选：按 timestamp 排序，保持时序一致；不去重以避免误删，留给上游处理
            if "timestamp" in merged.columns:
                merged = merged.sort_values(by=["timestamp"]).reset_index(drop=True)
            self._repo.by_name[use_name] = merged
            logger.info(
                "合并CSV ✅",
                name=use_name,
                added_rows=len(df),
                total_rows=len(merged),
                columns=list(merged.columns),
            )
            return use_name

        # 不存在则直接放入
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

    # 辅助方法：导入指定文件夹下所有 CSV（非递归）。文件重名时会触发 load_csv 的合并/校验逻辑。
    def load_dir(self, dir_path: str) -> List[str]:
        p = Path(dir_path)
        if not p.exists() or not p.is_dir():
            raise ValueError(f"dir not found: {dir_path}")
        loaded: List[str] = []
        csv_files = sorted(p.glob("**/*.csv"))  # 修改为深度搜索
        logger.info(f"There are {len(csv_files)} CSV files in the directory")
        if not csv_files:
            logger.warning("目录下没有 CSV 文件", dir=dir_path)
        for idx, f in enumerate(csv_files):
            logger.debug(f"loading CSV {idx + 1}/{len(csv_files)}: {f}")
            name = self.load_csv(str(f))
            loaded.append(name)
        logger.info("目录导入完成 ✅", dir=dir_path, files=len(csv_files), unique_names=len(set(loaded)))
        return loaded


# 单例管理
_service_singleton: Optional[DataLoadService] = None


def get_data_load_service(*, lazy_load: bool = False, root_dir: str | None = None, cache_dir: str | None = None) -> DataLoadService:
    """获取数据加载单例。
    - 当 lazy_load=True 时，首次调用将创建 LazyAwareDataLoadService，并记录 root_dir 以建立索引。
    - 后续调用将返回已创建的实例（不会重复切换实现）。
    """
    global _service_singleton
    if _service_singleton is None:
        if lazy_load:
            # 延迟导入以避免循环依赖
            from agent.services.data_load_service_v2 import LazyAwareDataLoadService  # noqa: WPS433
            _service_singleton = LazyAwareDataLoadService(root_dir=root_dir, cache_dir=cache_dir, lazy_load=True)
        else:
            _service_singleton = DataLoadService(cache_dir=cache_dir)
    return _service_singleton
