from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import os
from datetime import datetime

import pandas as pd
import structlog
import pytz

from agent.services.data_load_service import DataLoadService
from agent.common.pandas_cache import load_csv_with_cache
from agent.common.path_utils import build_csv_index, CsvEntry
from agent.common.schema_models import TableDesc, ColumnDesc

logger = structlog.get_logger(__name__)


@dataclass
class _IndexRepo:
    by_name: Dict[str, List[CsvEntry]]


class LazyAwareDataLoadService(DataLoadService):
    """
    扩展型数据加载服务：
    - 支持 lazy_load 模式（延迟加载）：仅建立索引，不立即把 CSV 文件读入内存
    - 记录同名 csv 的所有路径，以及从路径解析到的 YYYY_MM_DD 日期
    - query 时，依据日期序列，读取相邻的前后 3 个文件合并后再过滤时间窗口
    - lazy 模式下的 describe 仅返回第一个文件的列名与该 csv_name 的文件数量

    时区说明：
    - 通过环境变量 ORCA_TZ 配置，默认使用 UTC+8（Asia/Shanghai）。
    - 日期目录（YYYY_MM_DD）会被视为该时区的本地 00:00，然后转换为 Unix 秒用于邻居文件选择。
    """

    def __init__(self, root_dir: str | None = None, cache_dir: str | None = None, lazy_load: bool = True) -> None:
        super().__init__(cache_dir=cache_dir)
        self.lazy_load = bool(lazy_load)
        self.root_dir = Path(root_dir or ".")
        # 时区配置，默认 UTC+8
        tz_name = os.environ.get("ORCA_TZ", "Asia/Shanghai").strip() or "Asia/Shanghai"
        try:
            self.tz = pytz.timezone(tz_name)
        except Exception:
            logger.warn("无效时区，回退到 Asia/Shanghai", tz=tz_name)
            self.tz = pytz.timezone("Asia/Shanghai")
        self._index = _IndexRepo(by_name={})
        logger.info("初始化 LazyAwareDataLoadService ⚙️", lazy=self.lazy_load, root=str(self.root_dir), tz=str(self.tz))
        if self.lazy_load:
            self._build_index()

    # 构建索引：扫描目录，记录所有同名 CSV 及其日期
    def _build_index(self) -> None:
        self._index.by_name = build_csv_index(self.root_dir)
        # 使用配置的时区修正日期到 epoch（目录日期视为该时区本地 00:00）
        fixed = 0
        for name, entries in self._index.by_name.items():
            for ent in entries:
                if ent.date is not None:
                    # 将 naive 日期视为本地时区 00:00
                    try:
                        local_dt = self.tz.localize(datetime(ent.date.year, ent.date.month, ent.date.day, 0, 0, 0))
                        ent.ts = int(local_dt.timestamp())
                        fixed += 1
                    except Exception:
                        # 保持原值
                        pass
        # 重新排序，确保时间升序（None 在后）
        for name, lst in self._index.by_name.items():
            lst.sort(key=lambda e: (e.ts is None, e.ts if e.ts is not None else 0))
        logger.info("索引构建完成 🗂️", unique_names=len(self._index.by_name), tz=str(self.tz), fixed=fixed)

    # 覆盖：加载 CSV
    def load_csv(self, path: str, name: Optional[str] = None) -> str:
        if not self.lazy_load:
            return super().load_csv(path, name)
        use_name = name or Path(path).name
        entry = CsvEntry(path=path, name=use_name, date=None, ts=None)
        self._index.by_name.setdefault(use_name, []).append(entry)
        logger.info("登记CSV(延迟) ✅", name=use_name, path=path)
        return use_name

    # 列出文件名：沿用父类行为
    def list_files(self) -> List[str]:
        if self.lazy_load:
            names = sorted(self._index.by_name.keys())
            logger.debug("list loaded files (lazy)", total=len(names))
            return names
        return super().list_files()

    # lazy 模式下的 describe：返回 BaseModel，包含列名与类型以及文件数量
    def describe(self, name: str) -> TableDesc:
        if not self.lazy_load:
            # 非 lazy 仍然复用父类，但为统一可在上层工具层处理；此处保持原样返回 dict
            return super().describe(name)
        if name not in self._index.by_name:
            raise KeyError(f"file not loaded: {name}")
        entries = self._index.by_name[name]
        if not entries:
            raise KeyError(f"no entries for: {name}")
        # 读取第一个文件，拿列和类型
        first = entries[0]
        df = load_csv_with_cache(first.path, self.cache_dir)
        cols = [ColumnDesc(name=str(c), dtype=str(df.dtypes.get(c))) for c in df.columns]
        model = TableDesc(columns=cols, file_count=len(entries))
        logger.info("describe(lazy) 📑", name=name, file_count=len(entries))
        return model

    # 选择邻近窗口 [i-3, i+3]
    @staticmethod
    def _neighbor_indices(center_idx: int, size: int, window: int = 3) -> List[int]:
        s = max(0, center_idx - window)
        e = min(size, center_idx + window + 1)
        return list(range(s, e))

    def _pick_neighbor_files(self, name: str, target_ts: Optional[float]) -> List[CsvEntry]:
        entries = self._index.by_name.get(name, []) if self.lazy_load else []
        if not entries:
            # fallback 到父类已加载的数据（非 lazy）
            return []
        # 如果没有目标时间，取最中间点
        if target_ts is None:
            center = len(entries) // 2
            idxs = self._neighbor_indices(center, len(entries))
            return [entries[i] for i in idxs]
        # 二分寻找最接近的 ts
        ts_list = [e.ts if e.ts is not None else float("inf") for e in entries]
        # 简易线性找最近（数量通常不大），避免引入 bisect 逻辑
        nearest_i = 0
        best = float("inf")
        for i, ts in enumerate(ts_list):
            d = abs((ts if ts != float("inf") else 10**18) - target_ts)
            if d < best:
                best = d
                nearest_i = i
        idxs = self._neighbor_indices(nearest_i, len(entries))
        return [entries[i] for i in idxs]

    # 覆盖：query，按相邻 3 个文件读取再过滤
    def query(self, name: str, start_ts: float, end_ts: float, limit: int = 1000) -> pd.DataFrame:
        if limit <= 0:
            raise ValueError("limit must be positive")
        s, e = (start_ts, end_ts) if start_ts <= end_ts else (end_ts, start_ts)

        if not self.lazy_load:
            return super().query(name=name, start_ts=s, end_ts=e, limit=limit)

        if name not in self._index.by_name:
            raise KeyError(f"file not loaded: {name}")

        # 选择邻近的文件集合
        center_ts = (s + e) / 2.0
        picks = self._pick_neighbor_files(name, center_ts)
        if not picks:
            # 没有索引项，返回空
            logger.warn("no neighbor files found", name=name)
            return pd.DataFrame()

        dfs: List[pd.DataFrame] = []
        for i, ent in enumerate(picks):
            logger.debug("读取邻近CSV", idx=i, path=ent.path)
            df = load_csv_with_cache(ent.path, self.cache_dir)
            dfs.append(df)
        merged = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        if "timestamp" in merged.columns:
            mask = (merged["timestamp"] >= s) & (merged["timestamp"] <= e)
            merged = merged.loc[mask]
        out = merged.head(limit)
        logger.info("lazy query 完成 🔎", name=name, start=s, end=e, rows=len(out), files=len(picks))
        return out
