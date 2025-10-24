from __future__ import annotations

from typing import List, Optional
from pydantic import Field
import structlog

from .rca_base_model import RCABaseModel

logger = structlog.get_logger(__name__)


class NumericStatItem(RCABaseModel):
    col: str
    min: float
    mean: float
    max: float
    p99: float
    min_ts: Optional[float] = Field(default=None, description="最小值所在的时间戳")
    max_ts: Optional[float] = Field(default=None, description="最大值所在的时间戳")


class NumericStatsResult(RCABaseModel):
    name: str
    time_start: float
    time_end: float
    stat: NumericStatItem


class TextTopResult(RCABaseModel):
    name: str
    time_start: float
    time_end: float
    col: str
    total: int
    top_values: List[str] = Field(default_factory=list, description="前3条文本")


class MatchDistItem(RCABaseModel):
    value: str
    count: int
    ts_min: Optional[float] = None
    ts_mean: Optional[float] = None
    ts_max: Optional[float] = None
    ts_p99: Optional[float] = None


class MatchDistResult(RCABaseModel):
    name: str
    time_start: float
    time_end: float
    col: str
    matches: List[MatchDistItem] = Field(default_factory=list)
    total_matched: int


class UniqueValuesResult(RCABaseModel):
    name: str
    time_start: float
    time_end: float
    col: str
    unique_count: int
    values: List[str] = Field(default_factory=list)


class SchemaCol(RCABaseModel):
    name: str
    dtype: str


class SchemaResult(RCABaseModel):
    name: str
    columns: List[SchemaCol] = Field(default_factory=list)
