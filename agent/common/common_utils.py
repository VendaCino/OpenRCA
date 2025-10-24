from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict
import structlog

logger = structlog.get_logger(__name__)


def get_project_root() -> str:
    """
    获取项目根目录路径（OpenRCA 项目根）。
    通过向上查找包含特征文件（如 README.md 或 requirements.txt）的目录来定位。
    在大多数情况下，当前文件位于 <project_root>/agent/common/common_utils.py。
    """
    # 优先依据当前文件位置回溯两级到项目根
    here = Path(__file__).resolve()
    root = here.parents[2]
    # 兜底校验（非严格），仅用于调试输出
    if (root / "README.md").exists() and (root / ".gitignore").exists():
        logger.debug("project root inferred by path", root=str(root))
    else:
        logger.warn("README not found near inferred root, using parent directory 🧭", root=str(root))
    return str(root)


def parse_time_to_ts(value: str, time_zone = None) -> Optional[float]:
    """
    将时间字符串解析为 Unix 时间戳（秒）。
    支持：
    - 纯数字（int/float）直接返回
    - ISO8601（datetime.fromisoformat）
    - "YYYY-MM-DD" (默认按 UTC+8 的 00:00)
    - "YYYY-MM-DD HH:MM" (默认按 UTC+8)
    规则：
    - 如果字符串中带显式时区（含 Z），按其时区解析；
    - 如果不带时区，则默认按 UTC+8 解析。
    返回 None 表示无法解析。
    """
    v = (value or "").strip()
    if not v:
        return None

    # 默认时区：UTC+8
    time_zone = timezone(timedelta(hours=8)) if time_zone is None else time_zone

    # number
    try:
        return float(v)
    except ValueError:
        pass

    # iso8601
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            # 无时区信息，按 UTC+8 解释
            dt = dt.replace(tzinfo=time_zone)
        return dt.timestamp()
    except Exception:
        pass

    # 常见日期时间格式（按 UTC+8 解释）
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(v, fmt).replace(tzinfo=time_zone)
            return dt.timestamp()
        except Exception:
            continue

    logger.warn("failed to parse time string", value=v)
    return None


def parse_properties_block(text: str) -> Dict[str, str]:
    """
    提取并解析文本中的 ```properties 块，返回小写 key 的 kv 字典。
    规则：
    - 仅解析第一段匹配 ```properties ... ``` 的内容；
    - 忽略空行与以 # 开头的注释行；
    - 只接受 key=value 形式，key 转为小写并 strip；
    - value 保留原样的去首尾空格；
    - 未找到块则返回空 dict。
    """
    import re

    if not text:
        return {}
    m = re.search(r"```properties\s*(.*?)```", str(text), flags=re.S | re.I)
    if not m:
        logger.debug("parse_properties_block: 未找到 properties 块")
        return {}
    block = m.group(1)

    kv: Dict[str, str] = {}
    for raw in block.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            logger.debug("parse_properties_block: 非 kv 行，已跳过", line=line)
            continue
        k, v = line.split("=", 1)
        k = (k or "").strip().lower()
        v = (v or "").strip()
        if not k:
            logger.debug("parse_properties_block: 空 key，已跳过", line=line)
            continue
        kv[k] = v
    logger.debug("parse_properties_block: 解析完成", keys=list(kv.keys()))
    return kv


def parse_python_code_block(text: str) -> str:
    """
    提取文本中的第一段 ```python 或 ```py 代码块，返回内部代码字符串（去掉首尾空白）。
    规则：
    - 标签不区分大小写：python / py；
    - 仅匹配第一段出现的代码块；
    - 未找到则返回空字符串（便于 if not code 判断）。
    """
    import re

    if not text:
        return ""
    # 匹配 ```python ... ``` 或 ```py ... ``` 的 fenced code block
    m = re.search(r"```(?:python|py)\s*(.*?)```", str(text), flags=re.S | re.I)
    if not m:
        logger.debug("parse_python_code_block: 未找到 python 代码块")
        return ""
    code = m.group(1)
    code = code.strip("\n\r ")
    logger.debug("parse_python_code_block: 提取完成", length=len(code))
    return code


def parse_properties_blocks(text: str) -> list[dict[str, str]]:
    """
    提取文本中的所有 ```properties 块，逐块解析为小写 key 的 dict 列表。
    - 忽略注释与空行，键值以第一个 '=' 分割。
    - 未找到返回空列表。
    """
    import re

    if not text:
        return []
    blocks = re.findall(r"```properties\s*(.*?)```", str(text), flags=re.S | re.I)
    out: list[dict[str, str]] = []
    for b in blocks:
        kv: dict[str, str] = {}
        for raw in b.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = (k or "").strip().lower()
            v = (v or "").strip()
            if k:
                kv[k] = v
        if kv:
            out.append(kv)
    logger.debug("parse_properties_blocks: 解析完成", count=len(out))
    return out

if __name__ == '__main__':
    print(get_project_root())