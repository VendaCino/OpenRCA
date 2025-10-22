from __future__ import annotations

import operator

import structlog
from typing import Callable, TypedDict, Annotated, List

from langgraph.graph import StateGraph, END
from pydantic import Field

from agent.agents.states import RCAState
from agent.agents.rca_think_agent import create_rca_think_agent
from agent.agents.rca_query_agent import create_rca_query_agent
from agent.models.clue import Clue

logger = structlog.get_logger(__name__)


class MainState(RCAState):
    """Thinking 子 Agent 的状态，继承自 MainState。
    可在此扩展与思考相关的字段。
    """
    history_clues: Annotated[List[Clue], operator.add] = Field(
        default_factory=list, description="收集到的线索"
    )
    think_count: int = 0
    pass


def _call_subgraph(subgraph_builder: Callable[[], StateGraph]):
    """返回一个节点函数：调用子图。"""

    subgraph = subgraph_builder().compile()

    def node(state: MainState) -> MainState:
        logger.debug("进入子图调用", subgraph=subgraph_builder.__name__, think_count=state.think_count,
                     query_target=state.query_target)
        # 子图目前为占位壳，直接 passthrough
        # 如后续子图实现为可执行 graph，可调用 subgraph.invoke(state)
        return state

    return node


def _end_check_factory(max_think_count: int):
    def node(state: MainState) -> MainState:
        logger.debug("end_check", think_count=state.think_count, max_think_count=max_think_count,
                     query_target=state.query_target)
        return state

    return node


def _should_end(max_think_count: int):
    def cond(state: MainState) -> str:
        if state.think_count > max_think_count:
            logger.info("达到最大思考次数，结束 ✅", think_count=state.think_count, max=max_think_count)
            return "end"
        if state.query_target == "no_need_to_search":
            logger.info("无需查询，结束 ✅", target=state.query_target)
            return "end"
        return "continue"

    return cond


def create_rca_agent(max_think_count: int = 3) -> StateGraph:
    """创建顶层 RCA Agent 图。

    核心节点：
    - Thinking: 调用思考子Agent
    - Query: 调用查询子Agent
    结束条件：think_count > max_think_count 或 query_target == 'no_need_to_search'，进入 end_check 后结束。
    """
    logger.info("构建顶层 RCA 图 🧩", max_think_count=max_think_count)

    graph = StateGraph(MainState)

    # 节点
    graph.add_node("thinking", _call_subgraph(create_rca_think_agent))
    graph.add_node("query", _call_subgraph(create_rca_query_agent))
    graph.add_node("end_check", _end_check_factory(max_think_count))

    # 流程：Thinking -> Query -> Thinking ...
    graph.add_edge("thinking", "query")

    # 条件跳转：在 Thinking 后检查是否结束；在 Query 后也检查是否结束
    should_end = _should_end(max_think_count)
    graph.add_conditional_edges(
        "query",
        should_end,
        {
            "end": "end_check",
            "continue": "thinking",
        },
    )
    graph.add_conditional_edges(
        "thinking",
        should_end,
        {
            "end": "end_check",
            "continue": "query",
        },
    )

    # 终结
    graph.add_edge("end_check", END)

    return graph
