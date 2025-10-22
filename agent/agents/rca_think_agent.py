from __future__ import annotations

import structlog
from pydantic import Field
from typing import Optional

from langgraph.graph import StateGraph

from agent.agents.states import RCAState

logger = structlog.get_logger(__name__)


class ThinkState(RCAState):
    """Thinking 子 Agent 的状态，继承自 RCAState。
    可在此扩展与思考相关的字段。
    """

    think_note: Optional[str] = Field(default=None, description="本次思考的备注")


def create_rca_think_agent() -> StateGraph:
    """构建 Thinking 子 Agent 的图（占位，不实现具体逻辑）。

    按需求：方法存在但无需实现，这里返回一个空壳 StateGraph，便于被顶层编排调用。
    如需后续实现，可在此补充节点与边。
    """
    logger.info("构建 Thinking 子Agent 图 🧠 (stub)")
    # 返回一个空的 StateGraph 壳，顶层会以 call 方法形式统一调用
    return StateGraph(ThinkState)
