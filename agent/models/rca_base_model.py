from __future__ import annotations

from pydantic import BaseModel, ConfigDict
import structlog

logger = structlog.get_logger(__name__)


class RCABaseModel(BaseModel):
    """所有模型的基础类，统一配置与日志。"""

    model_config = ConfigDict(
        frozen=False,
        validate_assignment=True,
        extra="forbid",
        str_min_length=0,
        str_strip_whitespace=True,
    )

    # 简单辅助：提供类级 logger
    @property
    def log(self):  # 简短，不加注释
        return logger
