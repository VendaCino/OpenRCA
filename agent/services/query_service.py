from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
import pandas as pd
import structlog

from agent.services.data_load_service import get_data_load_service
from agent.models.query_models import (
    NumericStatsResult,
    NumericStatItem,
    TextTopResult,
    UniqueValuesResult,
    SchemaResult,
    SchemaCol,
    MatchDistResult,
    MatchDistItem,
)

logger = structlog.get_logger(__name__)


def _ensure_time_order(start: float, end: float) -> tuple[float, float]:
    return (start, end) if start <= end else (end, start)


def _is_numeric_dtype(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _value_to_str(v) -> str:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return "" if v is None else str(v)
    return str(v)


class QueryService:
    """高层次 Query 服务：依赖 DataLoadService 进行列与过滤统计。"""

    def __init__(self) -> None:
        self.loader = get_data_load_service()
        logger.info("QueryService 初始化 ✅")

    # 1. 输入 name + 时间范围 + colname
    #    - 数值类型：返回 min/mean/max/p99 以及 max/min 的时间戳
    #    - 非数值类型：返回总量与前3条文本
    def stats_or_text(self, name: str, start: float, end: float, col: str, limit: int = 100000) -> Union[NumericStatsResult, TextTopResult]:
        s, e = _ensure_time_order(start, end)
        df = self.loader.query(name=name, start_ts=s, end_ts=e, limit=limit)
        if col not in df.columns:
            raise ValueError(f"column not found: {col}")
        series = df[col]
        if _is_numeric_dtype(series):
            # 丢弃 NaN 后计算
            vals = series.astype(float)
            vmin = float(np.nanmin(vals)) if len(vals) > 0 else float("nan")
            vmax = float(np.nanmax(vals)) if len(vals) > 0 else float("nan")
            vmean = float(np.nanmean(vals)) if len(vals) > 0 else float("nan")
            vp99 = float(np.nanpercentile(vals.astype(float), 99)) if len(vals) > 0 else float("nan")
            min_idx = int(vals.idxmin()) if len(vals) > 0 else None
            max_idx = int(vals.idxmax()) if len(vals) > 0 else None
            min_ts = float(df.loc[min_idx, "timestamp"]) if min_idx is not None and "timestamp" in df.columns else None
            max_ts = float(df.loc[max_idx, "timestamp"]) if max_idx is not None and "timestamp" in df.columns else None
            stat = NumericStatItem(col=col, min=vmin, mean=vmean, max=vmax, p99=vp99, min_ts=min_ts, max_ts=max_ts)
            logger.info("数值统计完成 📊", name=name, col=col)
            return NumericStatsResult(name=name, time_start=s, time_end=e, stat=stat)
        # 非数值：总量与前3条文本
        non_nan = series.dropna().astype(str).head(3).tolist()
        total = int(series.dropna().shape[0])
        logger.info("文本列统计完成 📝", name=name, col=col, total=total)
        return TextTopResult(name=name, time_start=s, time_end=e, col=col, total=total, top_values=non_nan)
    def exact_match_dist(
        self,
        name: str,
        start: float,
        end: float,
        col: str,
        search_value: Union[str, int, float, bool],
        num_tolerance: Optional[float] = None,
        limit: int = 100000,
    ) -> MatchDistResult:
        s, e = _ensure_time_order(start, end)
        df = self.loader.query(name=name, start_ts=s, end_ts=e, limit=limit)
        if col not in df.columns:
            raise ValueError(f"column not found: {col}")
        ser = df[col]
        if _is_numeric_dtype(ser) and isinstance(search_value, (int, float)) and num_tolerance is not None:
            mask = (ser - float(search_value)).abs() <= float(num_tolerance)
        else:
            mask = ser == search_value
        sub = df.loc[mask]
        if sub.empty:
            logger.info("未找到匹配项", name=name, col=col)
            return MatchDistResult(name=name, time_start=s, time_end=e, col=col, matches=[], total_matched=0)
        # 我们的“类目”在此语境下理解为被匹配的值本身各组
        groups = sub.groupby(col, dropna=False)
        items: List[MatchDistItem] = []
        for v, g in groups:
            tss = g["timestamp"].astype(float) if "timestamp" in g.columns else pd.Series([], dtype=float)
            if tss.empty:
                items.append(MatchDistItem(value=_value_to_str(v), count=len(g)))
            else:
                items.append(
                    MatchDistItem(
                        value=_value_to_str(v),
                        count=len(g),
                        ts_min=float(np.min(tss)),
                        ts_mean=float(np.mean(tss)),
                        ts_max=float(np.max(tss)),
                        ts_p99=float(np.percentile(tss, 99)),
                    )
                )
        total = int(len(sub))
        logger.info("精确匹配统计完成 🎯", name=name, col=col, total=total)
        return MatchDistResult(name=name, time_start=s, time_end=e, col=col, matches=items, total_matched=total)

    # 3. unique 值统计
    def uniques(self, name: str, start: float, end: float, col: str, limit: int = 10, fetch_limit: int = 100000) -> UniqueValuesResult:
        s, e = _ensure_time_order(start, end)
        df = self.loader.query(name=name, start_ts=s, end_ts=e, limit=fetch_limit)
        if col not in df.columns:
            raise ValueError(f"column not found: {col}")
        uniq_vals = df[col].dropna().unique()
        uniq_count = int(len(uniq_vals))
        # 只展示不超过 limit 的字符串形式
        shown = [_value_to_str(v) for v in uniq_vals[: max(0, int(limit))]]
        logger.info("唯一值统计完成 🔢", name=name, col=col, unique_count=uniq_count, show=len(shown))
        return UniqueValuesResult(name=name, time_start=s, time_end=e, col=col, unique_count=uniq_count, values=shown)

    # 4. schema 列与类型
    def schema(self, name: str) -> SchemaResult:
        desc = self.loader.describe(name)
        # DataLoadService.describe(lazy=false) 返回 dict；LazyAware 返回 TableDesc(BaseModel)
        cols: List[SchemaCol] = []
        if isinstance(desc, dict):
            # 从 DataFrame.describe 的结果里无法直接拿到列类型，这里回退：从当前数据获取
            # 为简洁，我们通过 loader._repo 不是很合适；更好的方式是增强 describe。但此处做最小侵入：
            # 用 list(df.columns) 和 df.dtypes
            # 为避免强耦合，尝试通过一次 query 拿到一点数据
            files = self.loader.list_files()
            if name not in files:
                raise KeyError(f"file not loaded: {name}")
            # 取一个很小的窗口尝试获取一些列
            sample = self.loader.query(name=name, start_ts=0, end_ts=9_999_999_999, limit=5)
            for c in sample.columns:
                cols.append(SchemaCol(name=str(c), dtype=str(sample.dtypes.get(c))))
        else:
            # TableDesc
            for c in desc.columns:  # type: ignore[attr-defined]
                cols.append(SchemaCol(name=c.name, dtype=c.dtype))
        logger.info("schema 获取完成 🧱", name=name, columns=len(cols))
        return SchemaResult(name=name, columns=cols)

    # 5. 包含匹配（字符串包含）
    def contains_match_dist(
        self, name: str, start: float, end: float, col: str, search_value: str, fetch_limit: int = 100000
    ) -> MatchDistResult:
        s, e = _ensure_time_order(start, end)
        df = self.loader.query(name=name, start_ts=s, end_ts=e, limit=fetch_limit)
        if col not in df.columns:
            raise ValueError(f"column not found: {col}")
        ser = df[col].astype(str)
        mask = ser.str.contains(str(search_value), na=False)
        sub = df.loc[mask]
        if sub.empty:
            logger.info("未找到包含匹配项", name=name, col=col)
            return MatchDistResult(name=name, time_start=s, time_end=e, col=col, matches=[], total_matched=0)
        groups = sub.groupby(col, dropna=False)
        items: List[MatchDistItem] = []
        for v, g in groups:
            tss = g["timestamp"].astype(float) if "timestamp" in g.columns else pd.Series([], dtype=float)
            if tss.empty:
                items.append(MatchDistItem(value=_value_to_str(v), count=len(g)))
            else:
                items.append(
                    MatchDistItem(
                        value=_value_to_str(v),
                        count=len(g),
                        ts_min=float(np.min(tss)),
                        ts_mean=float(np.mean(tss)),
                        ts_max=float(np.max(tss)),
                        ts_p99=float(np.percentile(tss, 99)),
                    )
                )
        total = int(len(sub))
        logger.info("包含匹配统计完成 🔍", name=name, col=col, total=total)
        return MatchDistResult(name=name, time_start=s, time_end=e, col=col, matches=items, total_matched=total)

# 单例
_query_singleton: Optional[QueryService] = None

def get_query_service() -> QueryService:
    global _query_singleton
    if _query_singleton is None:
        _query_singleton = QueryService()
    return _query_singleton
