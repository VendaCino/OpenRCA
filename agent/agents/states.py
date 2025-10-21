from __future__ import annotations

from typing import List, Optional, Annotated
from pydantic import BaseModel, Field, ConfigDict
import structlog

from agent.models.clue import Clue

logger = structlog.get_logger(__name__)


class TimeRange(BaseModel):
    """时间范围，单位：秒。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    start: Annotated[float, Field(ge=0.0)]
    end: Annotated[float, Field(ge=0.0)]

    def normalized(self) -> "TimeRange":
        if self.start <= self.end:
            return self
        return TimeRange(start=self.end, end=self.start)

    def contains(self, t: float) -> bool:
        return self.start <= t <= self.end


class RCAState(BaseModel):
    """LangGraph 状态（基于 Pydantic v2）。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    clues: List[Clue] = Field(default_factory=list, description="收集到的线索")
    max_interest: Optional[TimeRange] = Field(default=None, description="最大感兴趣范围")
    current_interest: Optional[TimeRange] = Field(default=None, description="当下感兴趣范围")

    def add_clue(self, clue: Clue) -> None:
        self.clues.append(clue)
        logger.debug("added clue", clue=str(clue), total=len(self.clues))
        if self.max_interest is None:
            tr = TimeRange(start=clue.time, end=clue.time)
            self.max_interest = tr
            self.current_interest = tr
            logger.info("初始化时间范围 ⏱️", start=tr.start, end=tr.end)
        else:
            assert self.max_interest is not None
            s = min(self.max_interest.start, clue.time)
            e = max(self.max_interest.end, clue.time)
            if s != self.max_interest.start or e != self.max_interest.end:
                self.max_interest = TimeRange(start=s, end=e)
                logger.info("扩展最大时间范围 ⏱️", start=s, end=e)

    def set_current_interest(self, start: float, end: float) -> None:
        tr = TimeRange(start=start, end=end).normalized()
        self.current_interest = tr
        logger.debug("set current interest", start=tr.start, end=tr.end)
