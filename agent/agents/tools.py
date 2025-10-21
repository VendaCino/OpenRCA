from __future__ import annotations

from typing import Callable, Dict, Any
import structlog

from agent.services.data_load_service import DataLoadService

logger = structlog.get_logger(__name__)


# 为 data load service 构建工具集合
# 这些函数返回一个 {tool_name: callable} 的字典，便于集成到 LLM 工具体系

def build_data_load_tools(service: DataLoadService) -> Dict[str, Callable[..., Any]]:
    """构建与 DataLoadService 对应的工具函数。"""

    def tool_load_csv(path: str, name: str | None = None) -> str:
        logger.debug("tool.load_csv", path=path, name=name)
        return service.load_csv(path=path, name=name)

    def tool_list_files() -> list[str]:
        logger.debug("tool.list_files")
        return service.list_files()

    def tool_describe(name: str) -> dict:
        logger.debug("tool.describe", name=name)
        return service.describe(name)

    def tool_query(name: str, start_ts: float, end_ts: float, limit: int = 1000):
        logger.debug("tool.query", name=name, start=start_ts, end=end_ts, limit=limit)
        return service.query(name=name, start_ts=start_ts, end_ts=end_ts, limit=limit)

    return {
        "data_load.load_csv": tool_load_csv,
        "data_load.list_files": tool_list_files,
        "data_load.describe": tool_describe,
        "data_load.query": tool_query,
    }
