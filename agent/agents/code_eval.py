from __future__ import annotations

import asyncio
from typing import Any, Dict, Tuple, Optional

import structlog

from agent.common.safe_exec import (
    run_pre_and_code_safe,
    run_async_thread,
    run_async_process,
)

logger = structlog.get_logger(__name__)


class CodeEvaluator:
    """
    通用代码执行器：
    - 忽略 moviepy 等视频相关概念
    - 支持同步、线程异步、进程异步三种方式
    - 支持 pre_code（不受限）与 code（受限，禁止危险 import）
    - 错误返回英文字符串，日志中文
    """

    def __init__(self) -> None:
        logger.info("CodeEvaluator 初始化 ✅")

    def eval_sync(self, code: str, context: Optional[Dict[str, Any]] = None, pre_code: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        logger.debug("同步执行开始", context_keys=list((context or {}).keys()))
        # 同步路径直接调用安全包装
        return run_pre_and_code_safe(pre_code, code, context)

    async def eval_async(self, code: str, context: Optional[Dict[str, Any]] = None, pre_code: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        logger.debug("线程异步执行入口", context_keys=list((context or {}).keys()))
        return await run_async_thread(pre_code, code, context)

    async def eval_process_async(self, code: str, context: Optional[Dict[str, Any]] = None, pre_code: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        logger.debug("进程异步执行入口", context_keys=list((context or {}).keys()))
        return await run_async_process(pre_code, code, context)
