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

# Thinking Agent 的系统提示，要求输出总结与下一步查询计划
DEFAULT_THINK_SYSTEM_PROMPT = r"""
You are an RCA thinking assistant. Summarize the current clues and propose the next query window and keywords.

Requirements:
- Provide a concise Chinese summary of your reasoning on current clues at top.
- Then output the next query plan in a fenced properties block using EXACTLY the following keys: start_time, end_time, query.
- start_time/end_time can be Unix seconds (float) OR UTC string in formats like: YYYY-MM-DD, YYYY-MM-DD HH:MM, or ISO8601. Keep UTC.
- If no query is needed, set start_time=0, end_time=0 and query=no_need_to_search.

Example:
```properties
# next query
start_time=1614816000
end_time=1614902400
query=service error spike around noon
```

严格遵守上述格式，除中文总结与 properties 块外不要输出其它内容。
"""

CODE_IMPORTED = """
import datetime
import math
import pandas as pd
import numpy as np
import re
"""

# Query Agent 的系统提示，要求输出多条线索与一段 Python 代码
DEFAULT_QUERY_SYSTEM_PROMPT = f"""
You are an RCA query assistant. Given a time window and a query intent, you should:

1) Propose multiple concise clues (as many as make sense) extracted from the expected data you would query. For each clue, output a fenced properties block with EXACTLY the keys: time, info. Time can be Unix seconds or UTC string.
2) Then output ONE fenced Python code block that uses the provided functions to actually load/query data and print a concise Chinese text summary to stdout. Do not include explanations outside fences.

Available functions in the execution context:
- data_load.load_csv(path: str, name: str | None = None) -> str
- data_load.list_files() -> list[str]
- data_load.describe(name: str) -> dict
- data_load.query(name: str, start_ts: float, end_ts: float, limit: int = 1000)

Rules:
- The code MUST be wrapped in ```python fenced block.
- The code should only use the above functions and basic Python libraries; printing text is sufficient as final output.
- Do NOT perform file I/O beyond the provided functions.
- After the clue properties blocks, output the python code block.
- The modules are already imported, so you don't need to import any code
- You are not allowed to import any code

EXAMPLE:
```python
import data_load
{CODE_IMPORTED}

<your code is here>
```
"""


