from __future__ import annotations

from typing import List, Optional

import structlog
from pydantic import BaseModel, Field, ConfigDict

from agent.models.clue import Clue
from agent.models.time_range import TimeRange

logger = structlog.get_logger(__name__)


class RCAState(BaseModel):
    """LangGraph 状态（基于 Pydantic v2）。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    clues: List[Clue] = Field(default_factory=list, description="收集到的线索")
    query_range: Optional[TimeRange] = Field(default=None, description="搜索范围")
    query_target: Optional[str] = Field(default=None, description="搜索目标")

