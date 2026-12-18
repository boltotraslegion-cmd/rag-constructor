"""Kimi chat generator adapter (P0.6).

Calls the OpenAI-compatible Kimi endpoint over plain HTTP (stdlib urllib).
The API key comes from the environment variable named by the
`api_key_env` config — the key value never appears in specs, traces or
artifacts. Citation markers [n] in the model output are mapped back to
evidence ids through the context selection policy; unknown numbers are
dropped (the pipeline's citation validator double-checks). API and
connection failures are technical errors, never masked as NoResults.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from rag_constructor.adapters.ollama import TransportError
from rag_constructor.domain.artifacts import BuiltContext, GenerationResult
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import RemoteServiceError, ResourceUnavailable

PLUGIN = "kimi-chat-generator"
VERSION = "0.1.0"

Transport = Callable[[str, dict, dict], dict]

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = (
    "Answer the question using only the provided evidence. "
    "Cite evidence inline with [n] markers matching the numbered evidence blocks. "
    "If the evidence is insufficient, say so explicitly."
)


def urllib_transport(url: str, payload: dict, headers: dict) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise TransportError(status=error.code, message=str(error)) from error


class KimiChatGenerator:
    def __init__(
        self,
        *,
        model: str = "kimi-k2.6",
        api_key_env: str = "KIMI_API_KEY",
        base_url: str = "https://api.moonshot.cn/v1",
        temperature: float = 0.0,
        transport: Transport | None = None,
    ) -> None:
        self._model = model
        self._api_key_env = api_key_env
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._transport = transport or urllib_transport

    def generate(self, context: BuiltContext, ctx: ExecutionContext) -> GenerationResult:
        api_key = os.environ.get(self._api_key_env)
        if not api_key:
            msg = f"Environment variable '{self._api_key_env}' with the Kimi API key is not set."
            raise ResourceUnavailable(msg, code="KIMI_KEY_MISSING", component=PLUGIN)
        ctx.check_network(urlparse(self._base_url).hostname or "")

        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": context.text},
            ],
        }
        response = self._request(payload, api_key)
        text = response["choices"][0]["message"]["content"]
        return GenerationResult(
            text=text,
            model={"plugin": PLUGIN, "version": VERSION, "name": self._model},
            params={"temperature": self._temperature},
            usage=dict(response.get("usage", {})),
            citations=self._map_citations(text, context),
        )

    def _request(self, payload: dict, api_key: str) -> dict:
        url = f"{self._base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"}
        try:
            return self._transport(url, payload, headers)
        except TransportError as error:
            msg = f"Kimi request failed with status {error.status}: {error.message}"
            raise RemoteServiceError(msg, code="KIMI_HTTP_ERROR", component=PLUGIN) from error
        except OSError as error:
            msg = f"Kimi endpoint at {self._base_url} is unreachable: {error}"
            raise ResourceUnavailable(msg, code="KIMI_UNAVAILABLE", component=PLUGIN) from error

    @staticmethod
    def _map_citations(text: str, context: BuiltContext) -> list[dict[str, Any]]:
        by_number = {
            citation["n"]: citation["evidence_id"]
            for citation in context.selection_policy.get("citations", [])
        }
        citations: list[dict[str, Any]] = []
        seen: set[str] = set()
        for marker in _CITATION_PATTERN.findall(text):
            evidence_id = by_number.get(int(marker))
            if evidence_id and evidence_id not in seen:
                seen.add(evidence_id)
                citations.append({"evidence_id": evidence_id})
        return citations
