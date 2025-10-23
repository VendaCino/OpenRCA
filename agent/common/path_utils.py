from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime

import structlog

logger = structlog.get_logger(__name__)

_DATE_RE = re.compile(r"^(?P<y>\d{4})_(?P<m>\d{2})_(?P<d>\d{2})$")


def extract_yyyymmdd_from_path(path: str | Path) -> Optional[datetime]:
    """从任意路径的任意一层目录中提取 YYYY_MM_DD，返回 datetime（UTC naive）。
    若不存在则返回 None。
    """
    p = Path(path)
    for part in p.parts:
        m = _DATE_RE.match(part)
        if m:
            y, mth, d = int(m.group("y")), int(m.group("m")), int(m.group("d"))
            try:
                dt = datetime(y, mth, d)
                logger.debug("extract date from path", path=str(path), date=str(dt))
                return dt
            except ValueError:
                # 非重试型错误：格式匹配但日期非法
                logger.warn("非法日期片段", part=part, path=str(path))
                return None
    return None


@dataclass
class CsvEntry:
    path: str
    name: str
    date: Optional[datetime]
    ts: Optional[int]


def build_csv_index(root: str | Path) -> Dict[str, List[CsvEntry]]:
    """扫描 root 下所有 CSV（递归），按文件名归类并记录日期信息。
    - 日期来源：路径中任意一层的 YYYY_MM_DD。
    - 返回：{csv_name: [CsvEntry, ...]}，同名的列表按时间升序排列，None 时间的排在最后。
    """
    root_p = Path(root)
    if not root_p.exists():
        raise FileNotFoundError("Root directory not found")

    index: Dict[str, List[CsvEntry]] = {}
    csv_files = sorted(root_p.glob("**/*.csv"))
    logger.info("扫描CSV文件 📂", root=str(root_p), count=len(csv_files))

    for f in csv_files:
        name = f.name
        dt = extract_yyyymmdd_from_path(f)
        ts = int(dt.timestamp()) if dt else None
        entry = CsvEntry(path=str(f), name=name, date=dt, ts=ts)
        index.setdefault(name, []).append(entry)

    # 对每个列表按 ts 排序，None 置后
    for name, lst in index.items():
        lst.sort(key=lambda e: (e.ts is None, e.ts if e.ts is not None else 0))
        logger.debug("index file", name=name, variants=len(lst))

    return index
