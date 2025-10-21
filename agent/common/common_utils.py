from __future__ import annotations

from pathlib import Path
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
    if (root / "README.md").exists():
        logger.debug("project root inferred by path", root=str(root))
    else:
        logger.warn("README not found near inferred root, using parent directory 🧭", root=str(root))
    return str(root)
