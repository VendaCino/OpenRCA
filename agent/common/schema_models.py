from __future__ import annotations

from typing import List
from pydantic import Field
import structlog

from agent.models.rca_base_model import RCABaseModel

logger = structlog.get_logger(__name__)


class ColumnDesc(RCABaseModel):
    """列描述：包含列名与推断的数据类型字符串。"""
    name: str = Field(description="列名")
    dtype: str = Field(description="数据类型（pandas 的 dtype 名称，如 int64/float64/object/bool/datetime64[ns] 等）")


class TableDesc(RCABaseModel):
    """表描述：包含列信息与同名文件数量。"""
    columns: List[ColumnDesc] = Field(default_factory=list, description="列信息列表")
    file_count: int = Field(ge=0, description="同名 CSV 文件数量")

    def to_markdown(self) -> str:
        # 便于打印调试
        return "\n".join([f"- {c.name}: {c.dtype}" for c in self.columns]) + f"\n(count={self.file_count})"
