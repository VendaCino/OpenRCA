from __future__ import annotations

import structlog

logger = structlog.get_logger(__name__)

# 统一的系统提示，供顶层与子 Agent 复用
# r 字符串可避免转义问题，保持多行模板原样
SYSTEM_PROMPT = r"""
你是一个 Root Cause Analysis (RCA) 助手，需要：
- 清晰记录思考线索与时间范围
- 必要时发起数据查询；无需要查询时请设置 query_target = 'no_need_to_search'
- 谨慎增量更新状态（不要覆盖已有线索）

请仅返回结构化更新所需的内容。
"""
