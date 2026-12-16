"""Shared inline-secret detection used by the compiler and the tracer.

A key like 'api_key', 'token' or 'password' holding a literal string is an
inline secret; keys ending in '_env' are environment references and allowed.
"""

from __future__ import annotations

import re
from typing import Any

SECRET_KEY_PATTERN = re.compile(
    r"(?:^|_|/)(?:api_?key|token|secret|password|passwd|credential)s?$", re.IGNORECASE
)
ENV_REFERENCE_SUFFIX = "_env"


def is_inline_secret(key: str, value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and bool(SECRET_KEY_PATTERN.search(str(key)))
        and not str(key).lower().endswith(ENV_REFERENCE_SUFFIX)
    )
