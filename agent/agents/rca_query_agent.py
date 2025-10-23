from __future__ import annotations

import operator
from types import SimpleNamespace
from typing import Optional, List, Annotated

import structlog
from pydantic import Field
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph

from agent.agents.states import RCAState
from agent.agents.prompt_template import DEFAULT_QUERY_SYSTEM_PROMPT, CODE_IMPORTED
from agent.common.common_utils import parse_time_to_ts, parse_python_code_block, parse_properties_blocks
from agent.agents.tools import build_data_load_tools
from agent.services.data_load_service import get_data_load_service
from agent.agents.code_eval import CodeEvaluator
from agent.models.clue import Clue

logger = structlog.get_logger(__name__)


class QueryState(RCAState):
    """Query 子 Agent 的状态，继承自 RCAState。"""

    start_time: Optional[float] = Field(default=None, description="查询开始时间（秒）")
    end_time: Optional[float] = Field(default=None, description="查询结束时间（秒）")
    query: Optional[str] = Field(default=None, description="查询意图/关键词")

    # LLM 交互
    messages: Annotated[List[AnyMessage], operator.add] = Field(default_factory=list)

    # 代码与执行输出
    code: Optional[str] = Field(default=None, description="模型生成的 python 代码片段")
    result_text: Optional[str] = Field(default=None, description="代码执行的文本输出")


def _prepare_prompt_node(state: QueryState) -> QueryState:
    logger.debug("prepare_prompt: 准备 Human 指令")
    # 只在没有任何 human 指令时注入一条，避免重复累积
    has_human = any(isinstance(m, HumanMessage) for m in state.messages)
    if not has_human:
        st = state.start_time
        et = state.end_time
        q = state.query or ""
        content = (
            "Given the following time window and query intent, output multiple clue properties blocks followed by one python code block.\n"
            f"start_time={st}\nend_time={et}\nquery={q}\n"
            "Remember: each clue must be inside a ```properties block with keys time and info; then provide exactly one ```python block that prints the final Chinese summary to stdout."
        )
        state.messages = state.messages + [HumanMessage(content=content)]
    return state


def _call_model_factory(model, system_prompt: str):
    def node(state: QueryState) -> QueryState:
        logger.debug("call_model: 准备调用 LLM", sys_prompt_len=len(system_prompt or ""), msg_count=len(state.messages))
        msgs = [SystemMessage(content=system_prompt or DEFAULT_QUERY_SYSTEM_PROMPT)] + list(state.messages)
        if model is None:
            err = (
                "Model is not provided. Please return multiple clue properties blocks and ONE fenced ```python code block as specified."
            )
            logger.warn("未提供模型，退回提示", error=err)
            msgs.append(AIMessage(content=err))
            state.messages = msgs
            return state
        resp = model.invoke(msgs)
        text = getattr(resp, "content", None) or str(resp)
        logger.debug("call_model: 获得模型输出", length=len(text))
        state.messages = msgs + [AIMessage(content=text)]
        return state

    return node


def _parse_and_prepare_node(state: QueryState) -> QueryState:
    logger.debug("parse_and_prepare: 解析模型输出并准备执行上下文")
    # 找到最后一条 AI 消息
    last_ai = None
    for m in reversed(state.messages):
        if isinstance(m, AIMessage):
            last_ai = m
            break
    if last_ai is None:
        logger.warn("parse_and_prepare: 未找到 AI 响应，要求补充")
        hm = HumanMessage(content=(
            "You did not return any AI response. Please output multiple ```properties blocks for clues and ONE ```python block."
        ))
        state.messages = state.messages + [hm]
        return state

    text = str(last_ai.content or "")

    # 1) 解析 clues（可能多段 properties）
    blocks = parse_properties_blocks(text)
    added = 0
    for kv in blocks:
        if "time" in kv and "info" in kv:
            ts = parse_time_to_ts(kv.get("time", ""))
            if ts is not None:
                state.add_clue(Clue(time=float(ts), info=kv.get("info", "")))
                added += 1
    logger.info("parse_and_prepare: 解析线索完成 ✨", count=added)

    # 2) 提取 python 代码
    code = parse_python_code_block(text)
    state.code = code or None
    if not code:
        logger.warn("parse_and_prepare: 未找到 python 代码块，要求重试")
        hm = HumanMessage(content=(
            "Format error: Missing fenced ```python code block. Please provide one python block that uses the provided functions and prints final text."
        ))
        state.messages = state.messages + [hm]
        return state

    # 仅提示已接收代码，等待执行
    state.result_text = None
    state.messages = state.messages + [HumanMessage(content="Code received. Proceed to execute.")]
    return state


def _eval_code_node(state: QueryState) -> QueryState:
    logger.debug("eval_code: 开始执行代码", has_code=bool(state.code))
    if not state.code:
        logger.warn("eval_code: 无代码可执行，回退")
        hm = HumanMessage(content=(
            "Missing code. Return one fenced ```python code block as requested."
        ))
        state.messages = state.messages + [hm]
        return state

    # 构建 data_load 执行上下文
    service = get_data_load_service()
    tool_map = build_data_load_tools(service)
    dl = SimpleNamespace()
    for k, fn in tool_map.items():
        name = k.split(".", 1)[1] if "." in k else k
        setattr(dl, name, fn)

    evaluator = CodeEvaluator()
    out, _ctx = evaluator.eval_sync(code=state.code, context={"data_load": dl}, pre_code=CODE_IMPORTED)
    state.result_text = out
    logger.info("eval_code: 执行完成 🧪", out_preview=(out or "")[:160])
    return state


def _end_process_node(state: QueryState) -> QueryState:
    # 确保 current_interest 合法（若起止存在则同步）
    if state.start_time is not None and state.end_time is not None:
        s, e = (state.start_time, state.end_time)
        if s is not None and e is not None:
            if s > e:
                s, e = e, s
            state.set_current_interest(s, e)
    logger.info("end_process: Query 子流程结束 🎯", clues=len(state.clues))
    return state


def create_rca_query_agent(model=None, system_prompt: str = DEFAULT_QUERY_SYSTEM_PROMPT) -> StateGraph:
    logger.info("构建 Query 子Agent 图 🔍")

    graph = StateGraph(QueryState)

    graph.add_node("prepare_prompt", _prepare_prompt_node)
    graph.add_node("call_model", _call_model_factory(model, system_prompt))
    graph.add_node("parse_and_prepare", _parse_and_prepare_node)
    graph.add_node("eval_code", _eval_code_node)
    graph.add_node("end_process", _end_process_node)

    graph.add_edge("prepare_prompt", "call_model")
    graph.add_edge("call_model", "parse_and_prepare")

    def _need_retry(state: QueryState) -> str:
        return "retry" if not state.code else "ok"

    graph.add_conditional_edges(
        "parse_and_prepare",
        _need_retry,
        {
            "retry": "call_model",
            "ok": "eval_code",
        },
    )

    graph.add_edge("eval_code", "end_process")

    # 设置入口节点
    graph.set_entry_point("prepare_prompt")

    return graph
