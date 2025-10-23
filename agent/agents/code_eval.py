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

    def __init__(
        self,
        *,
        allowed_imports: Optional[set[str]] = None,
        blocked_imports: Optional[set[str]] = None,
    ) -> None:
        """
        初始化 CodeEvaluator。
        参数：
        - allowed_imports：None 表示使用 safe_exec 默认白名单；空集合 set() 表示关闭白名单限制；非空集合自定义白名单。
        - blocked_imports：None 表示使用 safe_exec 默认黑名单；空集合 set() 表示关闭黑名单限制；非空集合自定义黑名单。
        """
        self.allowed_imports = allowed_imports
        self.blocked_imports = blocked_imports
        logger.info("CodeEvaluator 初始化 ✅")

    def eval_sync(
        self,
        code: str,
        context: Optional[Dict[str, Any]] = None,
        pre_code: Optional[str] = None,
        *,
        allowed_imports: Optional[set[str]] = None,
        blocked_imports: Optional[set[str]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        logger.debug("同步执行开始", context_keys=list((context or {}).keys()))
        # 方法参数优先，其次使用实例级默认
        ai = allowed_imports if allowed_imports is not None else self.allowed_imports
        bi = blocked_imports if blocked_imports is not None else self.blocked_imports
        return run_pre_and_code_safe(pre_code, code, context, allowed_imports=ai, blocked_imports=bi)

    async def eval_async(
        self,
        code: str,
        context: Optional[Dict[str, Any]] = None,
        pre_code: Optional[str] = None,
        *,
        allowed_imports: Optional[set[str]] = None,
        blocked_imports: Optional[set[str]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        logger.debug("线程异步执行入口", context_keys=list((context or {}).keys()))
        ai = allowed_imports if allowed_imports is not None else self.allowed_imports
        bi = blocked_imports if blocked_imports is not None else self.blocked_imports
        return await run_async_thread(pre_code, code, context, allowed_imports=ai, blocked_imports=bi)

    async def eval_process_async(
        self,
        code: str,
        context: Optional[Dict[str, Any]] = None,
        pre_code: Optional[str] = None,
        *,
        allowed_imports: Optional[set[str]] = None,
        blocked_imports: Optional[set[str]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        logger.debug("进程异步执行入口", context_keys=list((context or {}).keys()))
        ai = allowed_imports if allowed_imports is not None else self.allowed_imports
        bi = blocked_imports if blocked_imports is not None else self.blocked_imports
        return await run_async_process(pre_code, code, context, allowed_imports=ai, blocked_imports=bi)
