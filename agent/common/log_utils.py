from __future__ import annotations

import logging
import sys
from typing import Optional

import structlog


def setup_logging(colors: bool = True, level: int = logging.INFO) -> None:
    """
    初始化基础日志配置，统一使用 structlog 获取 logger。

    - colors: 是否在控制台启用彩色输出（仅对 ConsoleRenderer 生效）。
    - level: 标准 logging 的日志级别，默认 INFO。

    该函数是幂等的，可多次调用而不会重复添加处理器。
    """
    # 如果 root logger 已经配置过处理器，则认为已初始化，避免重复配置
    root_logger = logging.getLogger()
    if getattr(root_logger, "_openrca_logging_configured", False):
        return

    # 配置标准 logging（供 structlog.forward_to_logger 等使用）
    # 使用 StreamHandler 输出到 stdout，避免与某些环境默认的 stderr 冲突
    root_logger.setLevel(level)
    # 清理已有的 handler，确保一致的输出格式
    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    root_logger.addHandler(handler)

    # structlog 配置
    processors = [
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="ts"),
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    # ConsoleRenderer 控制彩色与否
    console_renderer = structlog.dev.ConsoleRenderer(colors=bool(colors))
    processors.append(console_renderer)

    structlog.configure(
        processors=processors,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # 标记已配置
    setattr(root_logger, "_openrca_logging_configured", True)


__all__ = ["setup_logging"]
