from __future__ import annotations

import structlog
from typing import Optional
from pydantic import Field

from langgraph.graph import StateGraph

from agent.agents.states import RCAState

logger = structlog.get_logger(__name__)


class QueryState(RCAState):
    """Query 子 Agent 的状态，继承自 RCAState。
    可在此扩展与查询相关的字段。
    """

    last_query: Optional[str] = Field(default=None, description="最近一次查询语句")


def create_rca_query_agent() -> StateGraph:
    """构建 Query 子 Agent 的图（占位，不实现具体逻辑）。

    按需求：方法存在但无需实现，这里返回一个空壳 StateGraph，便于被顶层编排调用。
    如需后续实现，可在此补充节点与边。
    """
    logger.info("构建 Query 子Agent 图 🔍 (stub)")
    # 返回一个空的 StateGraph 壳
    return StateGraph(QueryState)
