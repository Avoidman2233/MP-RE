#!/usr/bin/env python3
"""DeepSeek API 封装：重试、限流、错误处理。

支持 OpenAI 兼容的 API 端点。默认通过环境变量 DEEPSEEK_API_KEY 认证。

用法:
    from scripts.deepseek_api import DeepSeekClient

    client = DeepSeekClient()
    response = client.chat([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Describe a cat."},
    ])
"""

import os
import time
import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ── 默认配置 ──
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"  # DeepSeek V4 Pro = deepseek-chat
DEFAULT_MAX_RETRIES = 3
DEFAULT_TIMEOUT = 120  # 秒
DEFAULT_RPM = 20  # 每分钟最大请求数


class DeepSeekClient:
    """DeepSeek API 客户端，带指数退避重试和速率限制。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout: int = DEFAULT_TIMEOUT,
        rpm: int = DEFAULT_RPM,
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.rpm = rpm

        # 速率限制状态
        self._min_interval = 60.0 / rpm  # 两次请求之间的最小间隔
        self._last_request_time = 0.0

        # 统计
        self.total_tokens = 0
        self.total_requests = 0
        self.total_retries = 0

        if not self.api_key:
            logger.warning(
                "DEEPSEEK_API_KEY 未设置。请设置环境变量或传入 api_key 参数。"
            )

    def _rate_limit(self):
        """等待以满足速率限制。"""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._min_interval:
            wait = self._min_interval - elapsed
            time.sleep(wait)
        self._last_request_time = time.time()

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        response_format: Optional[dict] = None,
    ) -> Optional[str]:
        """发送聊天请求到 DeepSeek API。

        Args:
            messages: OpenAI 格式消息列表
            temperature: 生成温度 (0-2)
            max_tokens: 最大输出 token 数
            response_format: 可选，如 {"type": "json_object"}

        Returns:
            生成的文本内容，或失败时返回 None
        """
        if not self.api_key:
            logger.error("无法发送请求：未设置 API key")
            return None

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format

        for attempt in range(self.max_retries):
            try:
                self._rate_limit()
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                self.total_requests += 1

                # 成功
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    usage = data.get("usage", {})
                    self.total_tokens += usage.get("total_tokens", 0)
                    return content

                # 速率限制 → 退避重试
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", 2 ** attempt))
                    logger.warning(
                        f"速率限制 (429)，{retry_after}s 后重试 (attempt {attempt + 1})"
                    )
                    self.total_retries += 1
                    time.sleep(retry_after)
                    continue

                # 服务端错误 → 退避重试
                if resp.status_code >= 500:
                    wait = 2 ** attempt
                    logger.warning(
                        f"服务端错误 ({resp.status_code})，{wait}s 后重试 "
                        f"(attempt {attempt + 1})"
                    )
                    self.total_retries += 1
                    time.sleep(wait)
                    continue

                # 客户端错误 → 不重试
                logger.error(
                    f"API 错误 ({resp.status_code}): {resp.text[:500]}"
                )
                return None

            except requests.exceptions.Timeout:
                logger.warning(
                    f"请求超时 ({self.timeout}s)，重试 (attempt {attempt + 1})"
                )
                self.total_retries += 1
                time.sleep(2 ** attempt)

            except requests.exceptions.ConnectionError as e:
                logger.warning(
                    f"连接错误: {e}，重试 (attempt {attempt + 1})"
                )
                self.total_retries += 1
                time.sleep(2 ** attempt)

            except Exception as e:
                logger.error(f"未预期的错误: {type(e).__name__}: {e}")
                return None

        logger.error(f"在 {self.max_retries} 次重试后仍然失败")
        return None

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> Optional[str]:
        """发送请求并期望 JSON 格式输出。"""
        return self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

    def get_stats(self) -> dict:
        """获取使用统计。"""
        return {
            "total_requests": self.total_requests,
            "total_retries": self.total_retries,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.total_tokens * 0.002 / 1000,
        }
