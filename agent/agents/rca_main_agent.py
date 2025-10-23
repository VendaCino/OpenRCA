from __future__ import annotations

import operator

import structlog
from typing import Callable, TypedDict, Annotated, List

from langgraph.graph import StateGraph, END
from pydantic import Field
from langchain_core.messages import AnyMessage, HumanMessage

from agent.agents.states import RCAState
from agent.agents.rca_think_agent import create_rca_think_agent, ThinkState
from agent.agents.rca_query_agent import create_rca_query_agent, QueryState
from agent.models.clue import Clue

logger = structlog.get_logger(__name__)


class MainState(RCAState):
    """主 Agent 的状态，继承自 RCAState。
    记录子 Agent 的消息历史与思考/查询结果。
    """
    # 历史消息（累计）
    think_messages: Annotated[List[AnyMessage], operator.add] = Field(default_factory=list)
    query_messages: Annotated[List[AnyMessage], operator.add] = Field(default_factory=list)

    # 任务描述（首次无线索时用于引导思考）
    task: str = ""

    # 最近一次思考产物
    think_note: str | None = None
    next_query_start_time: float | None = None
    next_query_end_time: float | None = None
    next_query_content: str | None = None

    # 计数
    think_count: int = 0


def _thinking_node_factory(model=None, system_prompt: str | None = None):
    """构建 Thinking 调用节点：
    - 使用 MainState 的 think_messages 与最新的 clues 作为上下文
    - 调用 Thinking 子图
    - 回写思考结果与消息历史
    """
    sub = create_rca_think_agent(model=model).compile()

    def node(state: MainState) -> MainState:
        logger.debug("Thinking: 调用子图", think_count=state.think_count)
        # 将最新线索作为提示，帮助思考。避免过长，这里仅取最近 10 条。
        latest = state.clues[-10:]
        if latest:
            tips = "\n".join([f"- {c.time}: {c.info}" for c in latest])
            hm = HumanMessage(content=(
                "基于以下最新线索进行思考，并给出下一步查询计划：\n" + tips
            ))
            think_msgs = list(state.think_messages) + [hm]
        else:
            # 首次思考且没有任何线索时，注入 task 作为思考上下文
            if (state.think_count or 0) == 0:
                assert state.task, "task must have a value"
                task_msg = HumanMessage(content=(
                    "当前任务如下，请基于任务给出首次查询的时间范围与意图（按要求输出）：\n" + state.task
                ))
                think_msgs = list(state.think_messages) + [task_msg]
            else:
                think_msgs = list(state.think_messages)

        tstate = ThinkState(
            clues=list(state.clues),
            max_interest=state.max_interest,
            current_interest=state.current_interest,
            query_target=state.query_target,
            messages=think_msgs,
            think_note=state.think_note,
            next_query_start_time=state.next_query_start_time,
            next_query_end_time=state.next_query_end_time,
            next_query_content=state.next_query_content,
        )

        out: ThinkState = sub.invoke(tstate)
        out = ThinkState.model_validate(out)

        # 回写
        state.think_messages = list(out.messages)
        state.think_note = out.think_note
        state.next_query_start_time = out.next_query_start_time
        state.next_query_end_time = out.next_query_end_time
        state.next_query_content = out.next_query_content
        state.current_interest = out.current_interest

        # 若无需搜索，设置 query_target 以便结束
        if (out.next_query_content or "").strip() == "no_need_to_search":
            state.query_target = "no_need_to_search"
        # 增加思考次数
        state.think_count = (state.think_count or 0) + 1

        logger.info("Thinking: 完成 ✅", next_query=state.next_query_content,
                    start=state.next_query_start_time, end=state.next_query_end_time)
        return state

    return node


def _query_node_factory(model=None, system_prompt: str | None = None):
    """构建 Query 调用节点：
    - 使用上一轮思考输出的 next_query_* 字段
    - 调用 Query 子图
    - 收集线索并回写消息历史
    """
    sub = create_rca_query_agent(model=model).compile()

    def node(state: MainState) -> MainState:
        logger.debug("Query: 调用子图", query=state.next_query_content)
        qstate = QueryState(
            start_time=state.next_query_start_time,
            end_time=state.next_query_end_time,
            query=state.next_query_content,
            clues=list(state.clues),
            max_interest=state.max_interest,
            current_interest=state.current_interest,
            query_target=state.query_target,
            messages=list(state.query_messages),
        )

        out: QueryState = sub.invoke(qstate)
        out = QueryState.model_validate(out)

        # 追加新线索
        if out.clues:
            before = len(state.clues)
            state.clues = list(out.clues)
            after = len(state.clues)
            logger.info("Query: 聚合线索 ✨", added=after - before, total=after)

        # 同步消息与兴趣
        state.query_messages = list(out.messages)
        state.current_interest = out.current_interest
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


def create_rca_agent(max_think_count: int = 3, think_model=None, query_model=None) -> StateGraph:
    """创建顶层 RCA Agent 图。

    核心节点：
    - Thinking: 调用思考子Agent
    - Query: 调用查询子Agent
    结束条件：think_count > max_think_count 或 query_target == 'no_need_to_search'，进入 end_check 后结束。
    """
    logger.info("构建顶层 RCA 图 🧩", max_think_count=max_think_count)

    graph = StateGraph(MainState)

    # 节点
    graph.add_node("thinking", _thinking_node_factory(model=think_model))
    graph.add_node("query", _query_node_factory(model=query_model))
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

    # 设置入口节点
    graph.set_entry_point("thinking")

    return graph
