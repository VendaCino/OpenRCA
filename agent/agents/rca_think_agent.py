from __future__ import annotations

import operator
import re
from typing import Optional, List, Annotated

import structlog
from pydantic import Field
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph

from agent.agents.states import RCAState
from agent.agents.prompt_template import DEFAULT_THINK_SYSTEM_PROMPT
from agent.common.common_utils import parse_time_to_ts, parse_properties_block

logger = structlog.get_logger(__name__)


class ThinkState(RCAState):
    """Thinking 子 Agent 的状态，继承自 RCAState。"""

    think_note: Optional[str] = Field(default=None, description="本次思考的备注")
    next_query_start_time: Optional[float] = Field(default=None, description="下一步查询开始时间（秒）")
    next_query_end_time: Optional[float] = Field(default=None, description="下一步查询结束时间（秒）")
    next_query_content: Optional[str] = Field(default=None, description="下一步查询的关键内容")

    # 用于给模型的消息流
    messages: Annotated[List[AnyMessage], operator.add] = Field(default_factory=list)


def _call_model_factory(model, system_prompt: str):
    def node(state: ThinkState) -> ThinkState:
        logger.debug("call_model: 准备调用 LLM", sys_prompt_len=len(system_prompt or ""), msg_count=len(state.messages))
        msgs = [SystemMessage(content=system_prompt or DEFAULT_THINK_SYSTEM_PROMPT)] + list(state.messages)
        if model is None:
            # 没有提供模型，返回错误指导
            err = (
                "Model is not provided. Please ensure the think agent is created with a valid ChatModel. "
                "Output the required properties block as specified."
            )
            logger.warn("未提供模型，退回提示", error=err)
            msgs.append(AIMessage(content=err))
            state.messages = msgs
            return state
        # 调用模型
        resp = model.invoke(msgs)
        text = getattr(resp, "content", None) or str(resp)
        logger.debug("call_model: 获得模型输出", length=len(text))
        state.messages = msgs + [AIMessage(content=text)]
        return state

    return node


def _check_response_node(state: ThinkState) -> ThinkState:
    logger.debug("check_response: 开始解析模型输出")
    # 寻找最后一条 AI 消息
    last_ai = None
    for m in reversed(state.messages):
        if isinstance(m, AIMessage):
            last_ai = m
            break
    if last_ai is None:
        logger.warn("check_response: 未找到 AI 响应，要求重试")
        hm = HumanMessage(content=(
            "You did not return any AI response. Please respond with a Chinese summary followed by a fenced ```properties block with start_time, end_time, query."
        ))
        state.messages = state.messages + [hm]
        return state

    text = str(last_ai.content or "")

    # 解析 properties 键值
    kv = parse_properties_block(text)
    if not kv:
        logger.warn("check_response: 未找到 properties 块，退回重试")
        hm = HumanMessage(content=(
            "Format error: Missing ```properties block. Please include a block exactly like:\n"
            "```properties\n# next query\nstart_time=...\nend_time=...\nquery=...\n```"
        ))
        state.messages = state.messages + [hm]
        return state

    required = ["start_time", "end_time", "query"]
    missing = [k for k in required if k not in kv]
    if missing:
        logger.warn("check_response: properties 缺少字段", missing=missing)
        hm = HumanMessage(content=f"Format error: Missing keys {missing}. Please output all required keys.")
        state.messages = state.messages + [hm]
        return state

    # 解析时间
    st = parse_time_to_ts(kv["start_time"]) if kv["start_time"] != "" else None
    et = parse_time_to_ts(kv["end_time"]) if kv["end_time"] != "" else None
    if st is None or et is None:
        logger.warn("check_response: 时间无法解析", start=kv.get("start_time"), end=kv.get("end_time"))
        hm = HumanMessage(content=(
            "Format error: start_time/end_time must be Unix seconds or UTC string (YYYY-MM-DD or YYYY-MM-DD HH:MM or ISO8601)."
        ))
        state.messages = state.messages + [hm]
        return state

    # 提取中文总结：去掉 properties 块后的剩余文本
    summary = re.sub(r"```properties.*?```", "", text, flags=re.S | re.I).strip()

    # 更新临时解析结果到 state（供 end_process 使用）
    state.next_query_start_time = float(st)
    state.next_query_end_time = float(et)
    state.next_query_content = kv.get("query", "")
    state.think_note = summary or state.think_note

    logger.info("check_response: 解析完成 ✅", start=state.next_query_start_time, end=state.next_query_end_time)
    return state


def _end_process_node(state: ThinkState) -> ThinkState:
    # 已在 check_response 中写入 next_* 与 think_note，这里仅确保范围合法
    if state.next_query_start_time is not None and state.next_query_end_time is not None:
        if state.next_query_start_time > state.next_query_end_time:
            state.next_query_start_time, state.next_query_end_time = (
                state.next_query_end_time,
                state.next_query_start_time,
            )
            logger.debug("end_process: 交换时间顺序以保证合法")
        # 同步到 current_interest（非强制，可作为合理默认）
        state.set_current_interest(state.next_query_start_time, state.next_query_end_time)
    logger.info("end_process: 完成状态更新 🎯", query=state.next_query_content)
    return state


def create_rca_think_agent(model=None, system_prompt: str = DEFAULT_THINK_SYSTEM_PROMPT) -> StateGraph:
    """构建 Thinking 子 Agent 的图。

    - call_model: 使用 system_prompt + messages 调用模型
    - check_response: 校验并解析模型输出，不合格则生成 human 指令并回到 call_model
    - end_process: 写回解析到的下一步查询条件与思考总结
    """
    logger.info("构建 Thinking 子Agent 图 🧠")

    graph = StateGraph(ThinkState)

    graph.add_node("call_model", _call_model_factory(model, system_prompt))
    graph.add_node("check_response", _check_response_node)
    graph.add_node("end_process", _end_process_node)

    # 边：call -> check -> (失败则回到 call), 成功到 end
    def _need_retry(state: ThinkState) -> str:
        # 如果 check_response 没写入 next_query_start_time 说明失败
        return "retry" if state.next_query_start_time is None or state.next_query_end_time is None else "ok"

    graph.add_edge("call_model", "check_response")
    graph.add_conditional_edges(
        "check_response",
        _need_retry,
        {
            "retry": "call_model",
            "ok": "end_process",
        },
    )

    # 设置入口节点
    graph.set_entry_point("call_model")

    return graph
