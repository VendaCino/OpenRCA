from __future__ import annotations

import json
import os
import hashlib
from typing import Optional, Any

import structlog
from langchain_core.messages import (
        BaseMessage,
        AIMessage,
        HumanMessage,
        ToolMessage,
        messages_from_dict,
        message_to_dict,
    )
from langchain_core.runnables import RunnableConfig
from langchain_core.language_models.chat_models import BaseChatModel
logger = structlog.get_logger(__name__)


# ========= 可复用的轻量工具 =========

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_load(path: str, default: dict) -> dict:
    # 无重试且无 try/except 需求，读取失败交给调用栈；但为了简洁使用存在性分支
    if not os.path.exists(path):
        return dict(default)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_save(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _msg_request_fingerprint(messages: Any) -> str:
    """
    为消息请求生成稳定的哈希：
    - BaseMessage -> 仅取 content；
    - 其他对象 -> JSON 序列化其本身；
    - 列表 -> 逐项处理后再整体 JSON。
    说明：避免包含易变的 id / meta 字段。
    """
    if not isinstance(messages, list):
        try:
            raw = json.dumps(messages, ensure_ascii=False, sort_keys=True, default=str)
        except Exception:
            raw = str(messages)
        return _sha256(raw)

    compact: list[str] = []
    for m in messages:
        if isinstance(m, BaseMessage):
            compact.append(str(m.content))
        else:
            try:
                compact.append(json.dumps(m, ensure_ascii=False, sort_keys=True, default=str))
            except Exception:
                compact.append(str(m))
    return _sha256(json.dumps(compact, ensure_ascii=False))


# ========= Saver 实现 =========

class LLMResponseSaver:
    """
    - llm: 任何兼容 langchain BaseChatModel 的对象；
    - test_name: 测试/任务名（目前未参与逻辑，保留给上层打印/区分使用）；
    - output_dir: 输出目录；
    - save_response: 是否将响应内容追加写入文件；
    - use_cache: 是否使用基于请求指纹的响应缓存。
    """

    def __init__(
        self,
        llm: BaseChatModel,
        test_name: str,
        output_dir: str,
        save_response: bool = True,
        use_cache: bool = False,
        print_message: bool = False,
    ) -> None:
        self.llm = llm
        self.test_name = test_name
        self.output_dir = output_dir
        self.save_response = save_response
        self.use_cache = use_cache
        self._cache_path = os.path.join(self.output_dir, ".llm_cache.json")
        self.print_message = print_message
        logger.debug("LLMResponseSaver initialized", output_dir=output_dir, use_cache=use_cache)

    # -------- cache helpers --------
    def _load_cache(self) -> dict:
        cache = _json_load(self._cache_path, {})
        if cache:
            logger.debug("cache loaded", entries=len(cache))
        return cache

    def _save_cache(self, cache: dict) -> None:
        _json_save(self._cache_path, cache)
        logger.debug("cache saved", entries=len(cache))

    def _print_message(self, message: BaseMessage) -> None:
        if self.print_message:
            message.pretty_print()
            print("-"*30)

    # -------- public LLM APIs --------
    def invoke(
        self,
        messages: Any,
        config: Optional[RunnableConfig] = None,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AIMessage:
        key = _msg_request_fingerprint(messages)
        response: Optional[AIMessage] = None

        self._print_message(messages[-1])

        if self.use_cache:
            cache = self._load_cache()
            if key in cache:
                print("⬇️NOTICE!! A Message From Cache⬇️")
                response = messages_from_dict([cache[key]])[0]  # type: ignore
                logger.info("cache hit ✅")
            else:
                logger.debug("cache miss", key=key[:8])
        else:
            cache = {}

        if response is None:
            response = self.llm.invoke(messages, config, stop=stop, **kwargs)
            cache[key] = message_to_dict(response)
            self._save_cache(cache)
            logger.info("llm invoked and cached ✨")

        self._handle_response(response, messages)

        self._print_message(response)

        return response

    async def ainvoke(
        self,
        messages: Any,
        config: Optional[RunnableConfig] = None,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AIMessage:
        key = _msg_request_fingerprint(messages)
        response: Optional[AIMessage] = None

        self._print_message(messages[-1])

        if self.use_cache:
            cache = self._load_cache()
            if key in cache:
                print("⬇️NOTICE!! A Message From Cache⬇️")
                response = messages_from_dict([cache[key]])[0]  # type: ignore
                logger.info("cache hit ✅")
            else:
                logger.debug("cache miss", key=key[:8])
        else:
            cache = {}

        if response is None:
            response = await self.llm.ainvoke(messages, config, stop=stop, **kwargs)
            cache[key] = message_to_dict(response)
            self._save_cache(cache)
            logger.info("llm invoked and cached ✨")

        self._handle_response(response, messages)

        self._print_message(response)

        return response

    def bind_tools(self, *args, **kwargs) -> "LLMResponseSaver":
        llm_with_tools = self.llm.bind_tools(*args, **kwargs)
        return LLMResponseSaver(
            llm_with_tools, self.test_name, self.output_dir, self.save_response, self.use_cache
        )

    def __getattr__(self, name: str):
        # 透传其他属性/方法
        return getattr(self.llm, name)

    # -------- internal helpers --------
    def _handle_response(self, response: AIMessage, messages: Any) -> None:
        """打印与落盘。"""
        if self.save_response:
            # 如果最后一条不是 AIMessage（可能是工具消息），也保存一下那条内容，方便还原上下文
            if isinstance(messages, list) and messages and not isinstance(messages[-1], AIMessage):
                last = messages[-1]
                if isinstance(last, BaseMessage):
                    self._append_text(str(last.content), last)
                else:
                    self._append_text(str(last), None)

            # 保存 AI 回复
            if isinstance(response.content, list) and response.content:
                self._append_text(str(response.content[0]), response)
            else:
                self._append_text(str(response.content), response)

        # # 交互环境下的 pretty 打印
        # from langchain_core.utils.interactive_env import is_interactive_env
        #
        # if isinstance(messages, list) and messages:
        #     tail = messages[-1]
        #     if isinstance(tail, (HumanMessage, ToolMessage)):
        #         logger.info(tail.pretty_repr(html=is_interactive_env()))
        # logger.info(response.pretty_repr(html=is_interactive_env()))

    def _append_text(self, content: str, response: Optional[BaseMessage]) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, "llm_response.txt")

        # 工具调用追加
        if isinstance(response, AIMessage) and getattr(response, "tool_calls", None):
            tools_json = json.dumps(response.tool_calls, ensure_ascii=False, indent=2)
            content = f"{content}\n\n```tools\n{tools_json}\n```"

        # 分隔符与追加
        existed = os.path.exists(path) and os.path.getsize(path) > 0
        with open(path, "a", encoding="utf-8") as f:
            if existed:
                f.write("\n=*20SPLIT=*20\n")
            f.write(content)
        print(f"Appended LLM response to {path}")

    def clean_response_file(self) -> None:
        path = os.path.join(self.output_dir, "llm_response.txt")
        if os.path.exists(path):
            os.remove(path)
            print(f"Removed LLM response file {path}")
