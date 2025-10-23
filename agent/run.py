from __future__ import annotations

import os
import argparse

import dotenv
import structlog
from langchain.chat_models import init_chat_model

from langgraph.graph import StateGraph

from agent.agents.rca_main_agent import create_rca_agent, MainState
from agent.common.common_utils import get_project_root
from agent.common.llm_response_saver import LLMResponseSaver

logger = structlog.get_logger(__name__)

dotenv.load_dotenv(os.path.join(get_project_root(), ".env"))

if os.environ.get("PROXY_ADDRESS"):
    os.environ["HTTP_PROXY"] = os.environ["PROXY_ADDRESS"]
    os.environ["HTTPS_PROXY"] = os.environ["PROXY_ADDRESS"]


def _build_gemini_chat(model_name: str):
    """
    构造 Gemini Chat 模型（基于 LangChain 接口）。
    需要安装 `langchain-google-genai`，并提供环境变量 GOOGLE_API_KEY。
    模型名建议使用 `gemini-1.5-flash`（与需求中的 gemini-flash 对应）。
    """
    llm = init_chat_model(f"google_genai:{model_name}")
    logger.info("初始化 Gemini 模型 ✨", model=model_name)

    return LLMResponseSaver(llm, "run", os.path.join(get_project_root(), "agent", "temp"), save_response=True, use_cache=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run RCA Agent with Gemini Flash")
    p.add_argument("--max_think_count", type=int, default=2, help="最大思考轮数")
    p.add_argument(
        "--model", type=str, default="gemini-2.5-flash", help="Gemini 模型名（默认 gemini-1.5-flash）"
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    # 构建 LLM（两路子 agent 共用一个实例足够）
    model = _build_gemini_chat(args.model)

    # 构建主图
    graph: StateGraph = create_rca_agent(
        max_think_count=args.max_think_count,
        think_model=model,
        query_model=model,
    )
    app = graph.compile()

    # 初始状态：不带任何线索，允许思考先提出查询窗口
    state = MainState()

    logger.info("启动 RCA Agent 🚀", max_think=args.max_think_count)
    out: MainState = app.invoke(state)

    # 打印/记录结果
    logger.info(
        "运行完成 ✅",
        think_count=out.think_count,
        clues=len(out.clues),
        query_target=out.query_target,
    )
    if out.think_note:
        logger.info("最后一次思考摘要📝", note=(out.think_note or "")[:200])
    if out.clues:
        # 展示最近几条线索
        for c in out.clues[-5:]:
            logger.info("线索", time=c.time, info=c.info)


if __name__ == "__main__":
    main()
