from __future__ import annotations

import operator
from typing import List, Optional, Annotated

from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field, ConfigDict
import structlog

from agent.models.clue import Clue
from agent.models.time_range import TimeRange

logger = structlog.get_logger(__name__)


class RCAState(BaseModel):
    """LangGraph 状态（基于 Pydantic v2）。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    clues: List[Clue] = Field(default_factory=list, description="收集到的线索")
    max_interest: Optional[TimeRange] = Field(default=None, description="最大感兴趣范围")
    current_interest: Optional[TimeRange] = Field(default=None, description="当下感兴趣范围")
    query_target: str = Field(default="", description="搜索目标")
    new_clue_index: int = 0

