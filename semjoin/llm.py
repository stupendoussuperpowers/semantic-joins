"""LLM clients. Matchers only see ``CountingLLM`` via ``RunContext.llm``."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol

if TYPE_CHECKING:
    from semjoin.core import RunContext


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    # The prompt and reply filled the context window, so one of them was probably cut.
    context_full: bool = False


class LLMUnavailableError(RuntimeError):
    """The LLM server could not be reached after retries. Stops a run instead of
    being recorded as a failed task, so ``semjoin run --resume`` can redo the task."""


class LLMClient(Protocol):
    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse: ...


class CountingLLM:
    """Wraps a client and charges every call to the context's current stage."""

    def __init__(self, inner: LLMClient, ctx: RunContext):
        self._inner = inner
        self._ctx = ctx

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        resp = self._inner.complete(prompt, system=system)
        stage = self._ctx.current_stage
        self._ctx.llm_calls[stage] += 1
        self._ctx.prompt_tokens[stage] += resp.prompt_tokens
        self._ctx.completion_tokens[stage] += resp.completion_tokens
        if resp.context_full:
            self._ctx.count("llm_context_full")
        return resp


class FakeLLM:
    """Offline stand-in for tests and dry runs.

    ``responder`` maps a prompt to the reply text; the default replies with an
    empty string. Token counts are whitespace word counts.
    """

    def __init__(self, responder: Callable[[str], str] | None = None):
        self._responder = responder or (lambda prompt: "")
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        self.prompts.append(prompt)
        text = self._responder(prompt)
        n_prompt = len(prompt.split()) + (len(system.split()) if system else 0)
        return LLMResponse(text, n_prompt, len(text.split()))


class OllamaClient:
    """Calls a local or remote Ollama server's /api/chat endpoint.

    Defaults come from SEMJOIN_OLLAMA_URL, SEMJOIN_OLLAMA_MODEL,
    SEMJOIN_OLLAMA_NUM_CTX and SEMJOIN_OLLAMA_THINK. Temperature is 0 so runs
    are as repeatable as the model allows. ``num_ctx`` is set explicitly
    because Ollama's default context window is small and it truncates longer
    prompts silently; a 400-value shared-list prompt is about 5k tokens. When
    a prompt and its reply fill the context, a warning goes to stderr.

    ``think`` is sent only when set: ``False`` turns off the reasoning trace of
    thinking models such as Qwen3, which otherwise spend thousands of
    completion tokens (counted as cost) and minutes per batch. Leave it unset
    for models without thinking.
    """

    def __init__(
        self,
        model: str | None = None,
        url: str | None = None,
        timeout: float = 300.0,
        # Backoff 1, 2, 4, ... 32, 60 s: about 2 minutes of waiting, enough for an Ollama restart.
        retries: int = 7,
        num_ctx: int | None = None,
        think: bool | None = None,
    ):
        self.model = model or os.environ.get("SEMJOIN_OLLAMA_MODEL", "qwen2.5:7b")
        self.url = (url or os.environ.get("SEMJOIN_OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.num_ctx = num_ctx or int(os.environ.get("SEMJOIN_OLLAMA_NUM_CTX", "16384"))
        if think is None and os.environ.get("SEMJOIN_OLLAMA_THINK"):
            think = parse_switch(os.environ["SEMJOIN_OLLAMA_THINK"])
        self.think = think

    def settings(self) -> dict[str, object]:
        """What a run should record about this client."""
        return {"model": self.model, "url": self.url, "num_ctx": self.num_ctx, "think": self.think}

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
        }
        if self.think is not None:
            payload["think"] = self.think
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.url}/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.load(r)
                break
            except (OSError, ValueError) as e:  # connection, timeout, HTTP error, bad JSON
                if attempt == self.retries:
                    raise LLMUnavailableError(
                        f"Ollama at {self.url} ({self.model}) failed {self.retries + 1} times: {e!r}"
                    ) from e
                wait = min(2**attempt, 60)
                print(f"warning: Ollama call failed ({e!r}); retry {attempt + 1}/{self.retries} in {wait}s", file=sys.stderr)
                time.sleep(wait)
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)
        context_full = prompt_tokens + completion_tokens >= self.num_ctx
        if context_full:
            print(
                f"warning: {self.model} filled its context ({prompt_tokens} prompt + {completion_tokens} "
                f"completion tokens >= num_ctx={self.num_ctx}); the prompt or reply was probably cut. "
                "Raise SEMJOIN_OLLAMA_NUM_CTX, or turn thinking off.",
                file=sys.stderr,
            )
        return LLMResponse(
            text=data["message"]["content"],
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            context_full=context_full,
        )


def parse_switch(value: str) -> bool:
    """'on'/'true'/'1' -> True, 'off'/'false'/'0' -> False."""
    v = value.strip().lower()
    if v in ("on", "true", "1", "yes"):
        return True
    if v in ("off", "false", "0", "no"):
        return False
    raise ValueError(f"expected on or off, got {value!r}")
