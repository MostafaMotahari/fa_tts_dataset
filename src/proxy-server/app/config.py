"""File-backed multi-key and multi-proxy configuration for the Interactions relay."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


def read_lines(path: Path, *, optional: bool = False) -> list[str]:
    """Read non-empty, non-comment lines from a secret file without exposing values in errors."""
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise ValueError(f"Cannot read {path.name}") from None

    values: list[str] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        if not item.isascii() or not item.isprintable() or any(ch.isspace() for ch in item) or "," in item:
            raise ValueError(f"Expected valid single entries (one per line) in {path.name}")
        if item not in seen:
            seen.add(item)
            values.append(item)

    if not values and not optional:
        raise ValueError(f"Expected at least one non-empty value in {path.name}")
    return values


def read_value(path: Path, *, optional: bool = False) -> str:
    """Read exactly one scalar credential/token value from a secret file."""
    values = read_lines(path, optional=optional)
    if not values:
        return ""
    if len(values) > 1:
        raise ValueError(f"Expected one non-empty value in {path.name}")
    return values[0]


def _validate_proxy_url(proxy: str) -> None:
    try:
        url = urlsplit(proxy)
        if (
            url.scheme not in {"http", "https", "socks5", "socks5h"}
            or not url.hostname
            or not url.port
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError
    except ValueError:
        raise ValueError("Expected HTTP(S) or SOCKS5 proxy URL(s) with a port in proxy.txt") from None


@dataclass(frozen=True, slots=True)
class Settings:
    api_root: str
    key_path: Path
    relay_token: str = field(repr=False)
    proxy_urls: tuple[str, ...] = field(default=(), repr=False)

    @property
    def base_url(self) -> str:
        """Return the v1 Interactions API base URL (retained for backwards compatibility)."""
        return f"{self.api_root}/v1/"

    @property
    def api_root_url(self) -> str:
        """Return the provider API root URL with trailing slash."""
        return f"{self.api_root}/"

    @property
    def v1beta_base_url(self) -> str:
        """Return the v1beta API base URL."""
        return f"{self.api_root}/v1beta/"

    @property
    def ws_live_url(self) -> str:
        """Return the v1beta Gemini Live API WebSocket endpoint URL."""
        ws_root = "wss://" + self.api_root.removeprefix("https://") if self.api_root.startswith("https://") else "ws://" + self.api_root.removeprefix("http://")
        return f"{ws_root}/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"

    @property
    def proxy_url(self) -> str | None:
        return self.proxy_urls[0] if self.proxy_urls else None

    @classmethod
    def load(cls, directory: Path = Path("/run/secrets")) -> "Settings":
        base = os.getenv("PROVIDER_BASE_URL", "").strip().rstrip("/")
        try:
            url = urlsplit(base)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
                or url.port == 0
            ):
                raise ValueError
        except ValueError:
            raise ValueError("Set PROVIDER_BASE_URL to the API root without credentials or query parameters") from None

        if base.endswith("/v1beta"):
            api_root = base.removesuffix("/v1beta")
        elif base.endswith("/v1"):
            api_root = base.removesuffix("/v1")
        else:
            api_root = base

        token = read_value(directory / "relay_token.txt")
        proxies = tuple(read_lines(directory / "proxy.txt", optional=True))
        for proxy in proxies:
            _validate_proxy_url(proxy)

        settings = cls(api_root, directory / "provider_key.txt", token, proxies)
        settings.provider_keys()
        return settings

    def provider_keys(self) -> list[str]:
        """Re-read active keys so file replacements take effect without restart."""
        keys = read_lines(self.key_path)
        if any(key == self.relay_token for key in keys):
            raise ValueError("Provider keys in provider_key.txt must differ from the local relay token")
        return keys

    def provider_key(self) -> str:
        """Return the first active provider key."""
        return self.provider_keys()[0]
