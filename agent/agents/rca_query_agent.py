from __future__ import annotations

import operator
from types import SimpleNamespace
from typing import Optional, List, Annotated, Dict, Literal

import structlog
from langchain_core.language_models import BaseChatModel
from pydantic import Field
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph

from agent.agents.states import RCAState
from agent.agents.prompt_template import DEFAULT_QUERY_SYSTEM_PROMPT, CODE_IMPORTED
from agent.common.common_utils import parse_time_to_ts, parse_python_code_block, parse_properties_blocks
from agent.agents.tools import build_data_load_tools
from agent.common.safe_exec import DEFAULT_ALLOWED_IMPORTS
from agent.services.data_load_service import get_data_load_service, DataLoadService
from agent.agents.code_eval import CodeEvaluator
from agent.models.clue import Clue

logger = structlog.get_logger(__name__)


class QueryState(RCAState):
    """Query 子 Agent 的状态，继承自 RCAState。"""
    # LLM 交互
    messages: Annotated[List[AnyMessage], operator.add] = Field(default_factory=list)

    last_think_note: str = Field(description="上次的思考记录")

    # 代码与执行输出
    code: Optional[str] = Field(default=None, description="模型生成的 python 代码片段")
    result_text: Optional[str] = Field(default=None, description="代码执行的文本输出")


def _prepare_prompt_node(state: QueryState) -> QueryState | Dict:
    logger.debug("prepare_prompt: 准备 Human 指令")
    # 只在没有任何 human 指令时注入一条，避免重复累积
    has_human = any(isinstance(m, HumanMessage) for m in state.messages)
    if not has_human:
        st = state.query_range.start
        et = state.query_range.end
        q = state.query_target or ""
        service = get_data_load_service()
        detail_info = "# Detail Info\n"
        for file in service.list_files():
            service.describe(file)
            detail_info += f"  {file} # {service.describe(file)}\n"
        content = (
            f"{state.last_think_note}\n\n"
            "Given the following time window and query intent, output python code block.\n"
            f"start_time={st}\nend_time={et}\nquery={q}\n"
            f"the files in data is {service.list_files()}\n"
            "Remember: exactly one ```python block that prints the final Chinese summary to stdout.\n"
            "If you think you have enough information, you don't need to output any more code\n\n"
            f"{detail_info}"
        )
        return {"messages": [HumanMessage(content=content)]}
    return {}


def _call_model_factory(model, system_prompt: str):
    def node(state: QueryState) -> QueryState | Dict:
        logger.debug("call_model: 准备调用 LLM", sys_prompt_len=len(system_prompt or ""), msg_count=len(state.messages))
        msgs = [SystemMessage(content=system_prompt or DEFAULT_QUERY_SYSTEM_PROMPT)] + list(state.messages)
        resp = model.invoke(msgs)
        text = getattr(resp, "content", None) or str(resp)
        logger.debug("call_model: 获得模型输出", length=len(text))
        code = parse_python_code_block(text)
        return {"messages": [resp], "code": code}
    return node

def _eval_code_node(state: QueryState) -> QueryState | Dict:
    logger.debug("eval_code: 开始执行代码", has_code=bool(state.code))

    # 构建 data_load 执行上下文
    service = get_data_load_service()
    tool_map = build_data_load_tools(service)
    dl = SimpleNamespace()
    for k, fn in tool_map.items():
        name = k.split(".", 1)[1] if "." in k else k
        setattr(dl, name, fn)

    allowed_imports=['data_load', 'pandas', 'datetime', 're', 'math', 'numpy']
    allowed_imports.extend(DEFAULT_ALLOWED_IMPORTS)
    evaluator = CodeEvaluator(allowed_imports=set(allowed_imports))
    code = state.code
    code = code.replace("import data_load", "")
    out, _ctx = evaluator.eval_sync(code=code, context={"data_load": dl}, pre_code=CODE_IMPORTED)
    logger.info("eval_code: 执行完成 🧪", out_preview=(out or "")[:160].replace("\n", "\\n "))
    return {
        # "result_text": out,
        "messages": [HumanMessage(content=f"检测代码输出，如果错误请重试，如果不需要额外信息了就不用输出code了\nCode Result:{out}")],
    }

def _generate_clues_factory(model: BaseChatModel, system_prompt: str):
    def _generate_clues(state: QueryState) -> QueryState | Dict:
        logger.debug("parse_and_prepare: 解析模型输出并准备执行上下文")
        msgs = [SystemMessage(content=system_prompt or DEFAULT_QUERY_SYSTEM_PROMPT)] + list(state.messages)
        msgs = msgs + [HumanMessage(content="")] if state.result_text else msgs
        resp = model.invoke(msgs)
        text = getattr(resp, "content", None) or str(resp)
        logger.debug("call_model: 获得模型输出", length=len(text))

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
    return _generate_clues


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
    graph.add_node("eval_code", _eval_code_node)
    graph.add_node("generate_clues", _generate_clues_factory(model, system_prompt))
    graph.add_node("end_process", _end_process_node)

    graph.add_edge("prepare_prompt", "call_model")

    # call_model -> eval or generate_clues

    def _contains_code(state: QueryState) -> Literal["generate_clues", "eval_code"]:
        return "generate_clues" if not state.code else "eval_code"

    graph.add_conditional_edges("call_model", _contains_code,)

    graph.add_edge("eval_code", "call_model")

    # generate_clues -> end or no clues found re run generate_clues
    def _contains_clues(state: QueryState) -> str:
        return "no_clues" if not state.clues else "has_clues"
    graph.add_conditional_edges(
        "generate_clues",
        _contains_clues,
        {
            "no_clues": "generate_clues",
            "has_clues": "end_process",
        },
    )

    # 设置入口节点
    graph.set_entry_point("prepare_prompt")

    return graph


if __name__ == '__main__':
    graph = create_rca_query_agent()
