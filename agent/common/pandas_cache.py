from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import structlog

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class FileSig:
    """
    文件签名：用来判断缓存是否过期。
    采用 (绝对路径, 文件大小, 修改时间) 三元组，足以覆盖常见变更。
    """

    abs_path: str
    size: int
    mtime_ns: int

    @staticmethod
    def from_path(p: Path) -> "FileSig":
        st = p.stat()
        return FileSig(abs_path=str(p.resolve()), size=st.st_size, mtime_ns=int(st.st_mtime_ns))

    def to_str(self) -> str:
        return f"{self.abs_path}|{self.size}|{self.mtime_ns}"


def _cache_file_for(csv_path: Path, cache_dir: Path, ext: str) -> Path:
    # 用文件签名作为文件名的一部分，避免冲突；同时保留原文件名，便于排查
    sig = FileSig.from_path(csv_path).to_str()
    safe_name = csv_path.name.replace("/", "_")
    return cache_dir / f"{safe_name}.{pd.util.hash_pandas_object(pd.Series([sig]), index=False).iloc[0]}.{ext}"


def _sig_sidecar(cache_path: Path) -> Path:
    return cache_path.with_suffix(cache_path.suffix + ".sig")


def _write_sig(cache_path: Path, sig: FileSig) -> None:
    side = _sig_sidecar(cache_path)
    side.write_text(sig.to_str(), encoding="utf-8")


def _is_cache_fresh(csv_path: Path, cache_path: Path) -> bool:
    side = _sig_sidecar(cache_path)
    if not (cache_path.exists() and side.exists()):
        return False
    current = FileSig.from_path(csv_path).to_str()
    cached = side.read_text(encoding="utf-8").strip()
    return current == cached


def load_csv_with_cache(path: str, cache_dir: Path, *, normalize_timestamp: bool = True) -> pd.DataFrame:
    """
    读取 CSV 并使用磁盘缓存加速后续读取。
    - 首次：read_csv -> 可选 rename timestamp -> to_pickle
    - 后续：优先 read_pickle （若签名匹配且缓存存在）

    说明：统一使用 pandas 的 pickle 格式，速度快、依赖简单。若未来需要 parquet，可在此处扩展。

    错误信息（异常）必须是英文，日志可中文。
    """
    csv_path = Path(path)
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_file_for(csv_path, cache_dir, ext="pkl")

    if _is_cache_fresh(csv_path, cache_path):
        # logger.info("命中缓存 ✅", csv=str(csv_path), cache=str(cache_path))
        df = pd.read_pickle(cache_path)
        return df

    logger.info("缓存失效或不存在，读取CSV ⏳", csv=str(csv_path))
    df = pd.read_csv(csv_path)

    if normalize_timestamp:
        cols = {c.lower(): c for c in df.columns}
        if "timestamp" not in cols:
            raise ValueError("CSV must contain a 'timestamp' column")
        real_ts = cols["timestamp"]
        if real_ts != "timestamp":
            df = df.rename(columns={real_ts: "timestamp"})

    # 写入缓存（pickle + sidecar 签名）
    df.to_pickle(cache_path)
    _write_sig(cache_path, FileSig.from_path(csv_path))
    logger.info("已写入缓存 💾", cache=str(cache_path), rows=len(df), columns=list(df.columns))
    return df
