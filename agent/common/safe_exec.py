from __future__ import annotations

import asyncio
import builtins
import inspect
import traceback
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Tuple, Optional, Callable
from unittest.mock import DEFAULT

import structlog

logger = structlog.get_logger(__name__)


class OutputCapture:
    """简单的 print 输出收集器"""
    def __init__(self) -> None:
        self._buf: list[str] = []

    def print(self, *args, sep: str = " ", end: str = "\n", file=None, flush: bool = False):
        s = sep.join(str(a) for a in args) + end
        self._buf.append(s)

    def get(self) -> str:
        return "".join(self._buf)


# 允许导入的白名单模块
DEFAULT_ALLOWED_IMPORTS = {
    "math", "random", "re", "json", "datetime", "time", "itertools", "functools", "statistics",
}

# 禁止导入的黑名单模块（优先黑名单）
DEFAULT_BLOCKED_IMPORTS = {
    "os", "subprocess", "sys", "shutil", "pathlib", "socket", "psutil", "multiprocessing",
    "ctypes", "pickle", "site", "importlib", "resource", "signal",
}


def _build_restricted_builtins(
    allowed_imports: Optional[set[str]] = None,
    blocked_imports: Optional[set[str]] = None,
) -> dict[str, Any]:
    """构建受限的内置环境，禁止 __import__ 和 open 等敏感能力。

    参数 allowed_imports / blocked_imports：
    - 传 None 时，使用模块内默认白/黑名单；
    - 传空集合时，表示不启用相应白/黑名单（例如 allowed_imports=set() 表示允许任意导入，仍受 blocked 限制）。
    """
    b = dict(builtins.__dict__)

    # 决定最终名单（None -> 使用默认；否则使用传入值）
    final_allowed = DEFAULT_ALLOWED_IMPORTS if allowed_imports is None else allowed_imports
    final_blocked = DEFAULT_BLOCKED_IMPORTS if blocked_imports is None else blocked_imports

    def _deny_open(*args, **kwargs):  # noqa: ANN001, ANN002
        raise PermissionError("open is not allowed in code sandbox")

    def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: ANN001
        root = name.split(".")[0]
        if final_blocked and root in final_blocked:
            raise ImportError(f"Import of module '{root}' is not allowed in code sandbox")
        if final_allowed is not None and len(final_allowed) > 0 and root not in final_allowed:
            # 开启了白名单（非 None 且非空）时才限制
            raise ImportError(f"Import of module '{root}' is not allowed in code sandbox")
        return builtins.__import__(name, globals, locals, fromlist, level)

    b["__import__"] = _restricted_import
    b["open"] = _deny_open
    return b


def _exec_segment(code: str, context: Dict[str, Any], builtins_override: Optional[dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    """执行一段代码，返回输出与新的上下文。"""
    logger.debug("exec segment start", has_builtins=bool(builtins_override))

    output = OutputCapture()
    # 先放入上下文，再覆盖 print，确保新的输出捕获器生效
    # 从上下文复制一份，最后强制覆盖受控内置与 print
    exec_ctx: dict[str, Any] = {**context}
    exec_ctx["print"] = output.print
    exec_ctx["__builtins__"] = builtins_override if builtins_override is not None else builtins.__dict__

    # 不做 try/except 包裹业务逻辑，除非为了将错误转换为英文文本返回（顶层调用处处理）
    exec(code, exec_ctx, exec_ctx)

    out = output.get() or "<code executed successfully>"
    logger.debug("exec segment done", out_preview=out[:200])
    return out, exec_ctx


def run_pre_and_code(
    pre_code: Optional[str],
    code: str,
    context: Optional[Dict[str, Any]] = None,
    *,
    allowed_imports: Optional[set[str]] = None,
    blocked_imports: Optional[set[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """先执行 pre_code（不受限），再执行 code（受限）。

    allowed_imports / blocked_imports：
    - 传 None 使用默认配置；
    - 传空集合禁用相应名单（例如 allowed_imports=set() 放开白名单限制）。
    """
    ctx: Dict[str, Any] = dict(context or {})

    # 先执行 pre_code：允许完整能力
    if pre_code and pre_code.strip():
        logger.info("执行 pre_code 🚀")
        _out_pre, ctx = _exec_segment(pre_code, ctx, builtins.__dict__)
    else:
        logger.debug("无 pre_code 可执行")

    # 然后执行 code：受限
    logger.info("执行 code（受限）🔒")
    # 在受限执行前，清理上下文中可能遗留的敏感模块引用，避免绕过 __import__ 限制
    final_blocked = DEFAULT_BLOCKED_IMPORTS if blocked_imports is None else blocked_imports
    for blocked in list(final_blocked or []):
        if blocked in ctx:
            logger.warn("清理敏感符号", name=blocked)
            ctx.pop(blocked, None)
    # 同时移除潜在的 __builtins__，避免覆盖受限内置
    if "__builtins__" in ctx:
        ctx.pop("__builtins__", None)
    out_code, ctx = _exec_segment(code, ctx, _build_restricted_builtins(allowed_imports, blocked_imports))

    # 合并输出（仅返回 code 段输出，以免泄露 pre_code 内部细节）
    return out_code, ctx


def run_pre_and_code_safe(
    pre_code: Optional[str],
    code: str,
    context: Optional[Dict[str, Any]] = None,
    *,
    allowed_imports: Optional[set[str]] = None,
    blocked_imports: Optional[set[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """包装一层，确保错误以英文字符串形式返回，便于给 LLM。"""
    try:
        return run_pre_and_code(pre_code, code, context, allowed_imports=allowed_imports, blocked_imports=blocked_imports)
    except Exception:
        tb = traceback.format_exc()
        logger.error("执行出错 ❌", traceback_preview=tb[-400:])
        return f"Execution error: {tb}", {}


# 线程与进程的异步运行封装
_process_pool: Optional[ProcessPoolExecutor] = None


def get_process_pool(max_workers: int | None = None) -> ProcessPoolExecutor:
    global _process_pool
    if _process_pool is None:
        _process_pool = ProcessPoolExecutor(max_workers=max_workers)
        logger.info("创建进程池 🧵🧠", max_workers=_process_pool._max_workers)  # type: ignore[attr-defined]
    return _process_pool


async def run_async_thread(
    pre_code: Optional[str],
    code: str,
    context: Optional[Dict[str, Any]] = None,
    *,
    allowed_imports: Optional[set[str]] = None,
    blocked_imports: Optional[set[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    logger.debug("线程异步执行开始")
    return await asyncio.to_thread(
        run_pre_and_code_safe,
        pre_code,
        code,
        context,
        allowed_imports=allowed_imports,
        blocked_imports=blocked_imports,
    )


def _run_and_sanitize(
    pre_code: Optional[str],
    code: str,
    context: Optional[Dict[str, Any]] = None,
    *,
    allowed_imports: Optional[set[str]] = None,
    blocked_imports: Optional[set[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    out, ctx = run_pre_and_code_safe(pre_code, code, context, allowed_imports=allowed_imports, blocked_imports=blocked_imports)
    # 进程间返回需要可序列化，过滤不可 picklable 的对象（函数、模块等）
    def _is_primitive(v):
        return isinstance(v, (int, float, str, bool, type(None)))
    safe_ctx: Dict[str, Any] = {k: v for k, v in (ctx or {}).items() if _is_primitive(v)}
    return out, safe_ctx


async def run_async_process(
    pre_code: Optional[str],
    code: str,
    context: Optional[Dict[str, Any]] = None,
    *,
    allowed_imports: Optional[set[str]] = None,
    blocked_imports: Optional[set[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    logger.debug("进程异步执行开始")
    loop = asyncio.get_event_loop()
    pool = get_process_pool()
    # run_in_executor 不支持关键字参数，使用 functools.partial 包装
    from functools import partial
    func = partial(
        _run_and_sanitize,
        pre_code,
        code,
        context,
        allowed_imports=allowed_imports,
        blocked_imports=blocked_imports,
    )
    return await loop.run_in_executor(pool, func)