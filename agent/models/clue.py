from __future__ import annotations

from typing import Annotated
from pydantic import Field
import structlog

from .rca_base_model import RCABaseModel

logger = structlog.get_logger(__name__)


class Clue(RCABaseModel):
    """问题排查线索。time 单位：秒。"""

    time: Annotated[float, Field(ge=0.0, description="timestamp seconds")]
    info: Annotated[str, Field(min_length=1, description="clue info")]

    def __str__(self) -> str:  # 简单方法无需注释
        return f"Clue(time={self.time}, info={self.info})"
