from __future__ import annotations

import logging
import os
import argparse

import dotenv
import structlog
from langchain.chat_models import init_chat_model

from agent.common.log_utils import setup_logging

from langgraph.graph import StateGraph

from agent.agents.rca_main_agent import create_rca_agent, MainState
from agent.common.common_utils import get_project_root
from agent.common.llm_response_saver import LLMResponseSaver
from agent.services.data_load_service import get_data_load_service

logger = structlog.get_logger(__name__)

dotenv.load_dotenv(os.path.join(get_project_root(), ".env"))

setup_logging(colors=True, level=logging.DEBUG)

if proxy := os.environ.get('PROXY_ADDRESS', '').strip():
    os.environ["http_proxy"] = proxy
    os.environ["https_proxy"] = proxy
    os.environ["no_proxy"] = "localhost,127.0.0.1,192.168.0.0/16"
    logger.info(f"use proxy: {proxy}")


def _build_gemini_chat(model_name: str):
    """
    构造 Gemini Chat 模型（基于 LangChain 接口）。
    需要安装 `langchain-google-genai`，并提供环境变量 GOOGLE_API_KEY。
    模型名建议使用 `gemini-1.5-flash`（与需求中的 gemini-flash 对应）。
    """
    llm = init_chat_model(f"google_genai:{model_name}")
    logger.info("初始化 Gemini 模型 ✨", model=model_name)
    # return llm
    llm_with_saver = LLMResponseSaver(llm, "run", os.path.join(get_project_root(), "agent", "temp"),
                                      save_response=True, use_cache=True, print_message=True)
    llm_with_saver.clean_response_file()
    return llm_with_saver


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run RCA Agent with Gemini Flash")
    p.add_argument("--max_think_count", type=int, default=30, help="最大思考轮数")
    p.add_argument(
        "--model", type=str, default="gemini-2.5-flash", help="Gemini 模型名（默认 gemini-1.5-flash）"
    )
    p.add_argument(
        "--task", type=str, default="", help="整体任务描述（首次无线索时用于引导思考）"
    )
    return p


def main() -> None:
    # 初始化日志（彩色输出）
    setup_logging(colors=True)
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

    csv_folder = os.path.join(get_project_root(), "dataset", "Bank", "telemetry")
    # 初始化数据服务（lazy load，扫描所有带有 YYYY_MM_DD 的路径）
    get_data_load_service(lazy_load=True, root_dir=csv_folder)

    # 初始状态：不带任何线索；若首次无线索，将把 task 传入思考
    state = MainState(task='On March 4, 2021, within the time range of 14:30 to 15:00, a single failure was detected in the system. The exact time when the root cause occurred is unknown. Please identify the specific occurrence time of the root cause.')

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
