"""运行配置。所有密钥只从环境变量读取。"""

from __future__ import annotations

import os
from dataclasses import dataclass


class ConfigurationError(RuntimeError):
    """配置缺失或不合法。"""


def _read_positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} 必须是整数。") from exc
    if value <= 0:
        raise ConfigurationError(f"{name} 必须大于0。")
    return value


@dataclass(frozen=True)
class DeepSeekSettings:
    """DeepSeek API调用配置。"""

    api_key: str
    base_url: str
    model: str
    timeout_seconds: int
    max_tokens: int
    max_retries: int

    @classmethod
    def from_environment(cls, *, require_api_key: bool = True) -> "DeepSeekSettings":
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if require_api_key and not api_key:
            raise ConfigurationError(
                "未检测到DEEPSEEK_API_KEY。请先在当前终端设置环境变量。"
            )

        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash").strip()
        if not base_url:
            raise ConfigurationError("DEEPSEEK_BASE_URL不能为空。")
        if not model:
            raise ConfigurationError("DEEPSEEK_MODEL不能为空。")

        return cls(
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            model=model,
            timeout_seconds=_read_positive_int("DEEPSEEK_TIMEOUT_SECONDS", 60),
            max_tokens=_read_positive_int("DEEPSEEK_MAX_TOKENS", 3000),
            max_retries=_read_positive_int("DEEPSEEK_MAX_RETRIES", 3),
        )

