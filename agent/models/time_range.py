from __future__ import annotations

from typing import Annotated
from pydantic import Field

from .rca_base_model import RCABaseModel


class TimeRange(RCABaseModel):
    """时间范围，单位：秒。"""

    start: Annotated[float, Field(ge=0.0)]
    end: Annotated[float, Field(ge=0.0)]

    def normalized(self) -> "TimeRange":
        if self.start <= self.end:
            return self
        return TimeRange(start=self.end, end=self.start)

    def contains(self, t: float) -> bool:
        return self.start <= t <= self.end
