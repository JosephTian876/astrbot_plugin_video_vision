"""Tests for v0.5.0 upgrades: StarTools data dir, select_provider, shared httpx pool + retries, CEP v2 understanding.video."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import astrbot.api.star as star_mod
import httpx

from vv_plugin import main as main_module
from vv_plugin.core.config import DEFAULT_OPENAI_MODEL, VideoConfig
from vv_plugin.core.openai_vision import VisionHttpPool, analyze_video
from vv_plugin.hooks.cep_bridge import (
    CAPABILITY_PANEL_PROTOCOL,
    CAPABILITY_STATUS_SCHEMA,
    FORBIDDEN_SETTING_KEYS,
    PANEL_ID,
    PANEL_SLOT,
    PLUGIN_ID,
    SAFE_SETTING_KEYS,
)
from vv_plugin.hooks.llm_request import resolve_vision_provider_config
from vv_plugin.main import VideoVisionPlugin

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_neutral_default_model_and_select_provider_schema():
    assert DEFAULT_OPENAI_MODEL == "gemini-2.5-flash"
    schema = json.loads((REPO_ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
    assert schema["openai_model"]["default"] == "gemini-2.5-flash"
    assert schema["vision_provider_id"]["_special"] == "select_provider"
    assert schema["openai_retry_times"]["default"] == 2
    assert "gemini-3.8-flash-high" not in (REPO_ROOT / "_conf_schema.json").read_text(
        encoding="utf-8"
    )
    assert "gemini-3.8-flash-high" not in (REPO_ROOT / "core" / "config.py").read_text(
        encoding="utf-8"
    )


def test_resolve_cache_root_prefers_star_tools_with_standalone_fallback(
    tmp_path: Path, monkeypatch
):
    called: list[str] = []

    class _FakeStarTools:
        @classmethod
        def get_data_dir(cls, plugin_name: str | None = None) -> Path:
            called.append(str(plugin_name))
            return tmp_path / "official_star_tools"

    monkeypatch.setattr(star_mod, "StarTools", _FakeStarTools, raising=False)
    monkeypatch.delenv("VIDEO_VISION_DATA_DIR", raising=False)
    resolved = main_module._resolve_cache_root()
    assert called == [PLUGIN_ID]
    assert resolved == os.path.join(
        os.path.realpath(str(tmp_path / "official_star_tools")),
        "cache",
    )

    monkeypatch.delattr(star_mod, "StarTools", raising=False)
    monkeypatch.setenv("VIDEO_VISION_DATA_DIR", str(tmp_path / "standalone_root"))
    resolved_env = main_module._resolve_cache_root()
    assert resolved_env == os.path.join(
        os.path.realpath(str(tmp_path / "standalone_root")),
        "cache",
    )


def test_vision_provider_id_resolution_and_graceful_fallback():
    class _FakeProvider:
        def __init__(self) -> None:
            self.provider_config = {
                "id": "my-gemini-vision",
                "api_base": "https://vision-relay.example.invalid/v1",
                "key": ["sk-provider-key-9999"],
                "model": "gemini-2.5-pro",
                "proxy": "http://127.0.0.1:7890",
                "custom_headers": {"X-Custom-Source": "astrbot"},
            }

        def get_current_key(self) -> str:
            return "sk-provider-key-9999"

        def get_model(self) -> str:
            return "gemini-2.5-pro"

    fake_ctx = SimpleNamespace(
        get_provider_by_id=lambda pid: _FakeProvider() if pid == "my-gemini-vision" else None
    )
    plugin = VideoVisionPlugin(
        fake_ctx,
        {"provider_mode": "openai_compat", "vision_provider_id": "my-gemini-vision"},
    )
    assert plugin.config.effective_provider_mode == "openai_compat"
    assert plugin.extension_api.companion_v2_status()["runtime_ready"] is True

    resolved_cfg, headers, proxy = asyncio.run(
        resolve_vision_provider_config(plugin, plugin.config)
    )
    assert resolved_cfg.openai_base_url == "https://vision-relay.example.invalid/v1"
    assert resolved_cfg.openai_api_key == "sk-provider-key-9999"
    assert resolved_cfg.openai_model == "gemini-2.5-pro"
    assert headers == {"X-Custom-Source": "astrbot"}
    assert proxy == "http://127.0.0.1:7890"

    # Missing provider degrades smoothly instead of crashing.
    missing_plugin = VideoVisionPlugin(
        fake_ctx,
        {"provider_mode": "openai_compat", "vision_provider_id": "missing-id"},
    )
    fallback_cfg, fb_headers, fb_proxy = asyncio.run(
        resolve_vision_provider_config(missing_plugin, missing_plugin.config)
    )
    assert fallback_cfg.effective_provider_mode == "gemini_native"
    assert fb_headers == {}
    assert fb_proxy == ""


def test_shared_http_pool_reuses_client_and_retries_429_5xx_only():
    sequence = [429, 503, 200]
    calls: list[dict[str, Any]] = []

    class _RetryHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            idx = len(calls)
            calls.append({"path": self.path, "headers": dict(self.headers)})
            if self.path.startswith("/v1/bad"):
                status = 400
                body = b'{"error": "bad request"}'
            elif idx < len(sequence):
                status = sequence[idx]
                body = (
                    json.dumps(
                        {
                            "choices": [
                                {"message": {"role": "assistant", "content": "重试后成功看懂视频"}}
                            ],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                        }
                    ).encode("utf-8")
                    if status == 200
                    else b'{"error": "temporary overload"}'
                )
            else:
                status = 200
                body = json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "第二次复用连接"}}]}
                ).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if status == 429:
                self.send_header("Retry-After", "0.05")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any, **kwargs: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RetryHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def _run() -> None:
        pool = VisionHttpPool()
        try:
            c1 = pool.get_client(httpx_module=httpx, verify_ssl=True)
            c2 = pool.get_client(httpx_module=httpx, verify_ssl=True)
            assert c1 is c2, "同一事件循环与 SSL 参数应复用同一个 httpx.AsyncClient"

            cfg = VideoConfig(
                provider_mode="openai_compat",
                openai_base_url=f"{base}/v1",
                openai_api_key="sk-retry-test",
                openai_model="gemini-2.5-flash",
                openai_timeout_sec=10.0,
                openai_retry_times=2,
            )
            res = await analyze_video(
                "data:video/mp4;base64,AAAA",
                "clip.mp4",
                "描述一下",
                config=cfg,
                http_pool=pool,
                extra_headers={"X-Pool-Test": "yes"},
            )
            assert res.ok is True
            assert res.analysis == "重试后成功看懂视频"
            assert len(calls) == 3
            assert calls[0]["headers"].get("X-Pool-Test") == "yes"

            # 400 non-retryable MUST NOT retry.
            before_400 = len(calls)
            cfg_400 = VideoConfig(
                provider_mode="openai_compat",
                openai_base_url=f"{base}/v1/bad",
                openai_api_key="sk-retry-test",
                openai_model="gemini-2.5-flash",
                openai_timeout_sec=10.0,
                openai_retry_times=3,
            )
            res_400 = await analyze_video(
                "data:video/mp4;base64,AAAA",
                "clip.mp4",
                "描述一下",
                config=cfg_400,
                http_pool=pool,
            )
            assert res_400.ok is False
            assert "HTTP 400" in res_400.reason
            assert len(calls) - before_400 == 1
        finally:
            await pool.aclose()

    try:
        asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_cep_v2_bridge_mit_safe_and_full_lifecycle(tmp_path: Path):
    # 1. Zero astrbot / private_companion / logging imports in hooks/cep_bridge.py.
    bridge_path = REPO_ROOT / "hooks" / "cep_bridge.py"
    tree = ast.parse(bridge_path.read_text(encoding="utf-8"), filename=str(bridge_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("astrbot", "logging"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("astrbot", "logging"))

    # 2. Full CEP v2 lifecycle on understanding.video while keeping v1 extension_api intact.
    class _SaveableConfig(dict):
        def __init__(self, initial: dict[str, Any]) -> None:
            super().__init__(initial)
            self.saved = 0

        def save_config(self) -> None:
            self.saved += 1

    class _FakeHostApiV2:
        def __init__(self) -> None:
            self.panels: dict[str, dict[str, Any]] = {}
            self.unregistered: list[str] = []

        def capabilities(self) -> dict[str, Any]:
            return {
                "protocols": {"capability_panels": CAPABILITY_PANEL_PROTOCOL},
                "cep_v2_primitives": [
                    "register_capability_panel",
                    "unregister_capability_panel",
                ],
                "capability_panel_slots": [PANEL_SLOT],
            }

        def register_capability_panel(self, panel_id: str, **kwargs: Any) -> str:
            tok = f"tok:{panel_id}"
            self.panels[tok] = {"panel_id": panel_id, **kwargs}
            return tok

        def unregister_capability_panel(self, token: str) -> bool:
            self.unregistered.append(token)
            return self.panels.pop(token, None) is not None

    host_api = _FakeHostApiV2()
    companion_star = SimpleNamespace(
        root_dir_name="astrbot_plugin_private_companion",
        activated=True,
        star_cls=SimpleNamespace(extension_api=host_api),
    )
    ctx = SimpleNamespace(get_registered_star=lambda pid: companion_star if pid == "astrbot_plugin_private_companion" else None)

    raw_cfg = _SaveableConfig(
        {
            "provider_mode": "openai_compat",
            "openai_base_url": "https://secret-relay.example.invalid/v1",
            "openai_api_key": "sk-super-secret-token-8888",
            "openai_model": "gemini-2.5-flash",
        }
    )

    async def _run_lifecycle() -> None:
        plugin = VideoVisionPlugin(ctx, raw_cfg)
        plugin.cache_root = str(tmp_path / "disk_cache")
        os.makedirs(plugin.cache_root, exist_ok=True)
        (Path(plugin.cache_root) / "cached1.mp4").write_bytes(b"0" * 2048)
        assert plugin.vision_cache is not None
        plugin.vision_cache.put("k1", "cached analysis")

        # v1 status API stays 100% intact.
        v1 = plugin.extension_api.companion_v2_status()
        assert v1 == {
            "schema": "companion.provider-status.v1",
            "plugin_id": PLUGIN_ID,
            "enabled": True,
            "runtime_ready": True,
        }

        # CEP v2 attaches to understanding.video on initialize().
        await plugin.initialize()
        assert plugin.cep_bridge.is_bound is True
        tok = plugin.cep_bridge.panel_token
        assert tok in host_api.panels
        assert host_api.panels[tok]["slot"] == "understanding.video"
        assert host_api.panels[tok]["panel_id"] == PANEL_ID

        # get_status() returns valid schema and ZERO secrets/URLs/paths.
        status = await plugin.cep_bridge.get_status()
        assert status["schema"] == CAPABILITY_STATUS_SCHEMA
        assert status["version"] == "0.5.0"
        assert set(status["values"].keys()) == SAFE_SETTING_KEYS
        serialized = json.dumps(status, ensure_ascii=False)
        for secret in ("sk-super-secret", "secret-relay.example.invalid", str(tmp_path)):
            assert secret not in serialized

        # Forbidden settings rejected cleanly.
        for bad_key in ("openai_api_key", "openai_base_url", "vision_provider_id"):
            assert bad_key in FORBIDDEN_SETTING_KEYS
            bad_res = await plugin.cep_bridge.update_settings({bad_key: "x"})
            assert bad_res["ok"] is False
            assert bad_res["error"] == "forbidden_setting_key"

        # Safe settings persist off-thread and hot-apply.
        upd = await plugin.cep_bridge.update_settings(
            {"provider_mode": "gemini_native", "vision_with_question": False}
        )
        assert upd["ok"] is True
        assert raw_cfg.saved == 1
        assert plugin.config.provider_mode == "gemini_native"
        assert plugin.config.vision_with_question is False

        # clear_cache clears BOTH memory vision cache and disk cache files.
        cleared = await plugin.cep_bridge.run_action("clear_cache")
        assert cleared["ok"] is True
        assert cleared["vision_cleared"] == 1
        assert cleared["disk_cleared"] == 1
        assert len(plugin.vision_cache) == 0
        assert list(Path(plugin.cache_root).iterdir()) == []

        # terminate() detaches CEP v2 cleanly.
        await plugin.terminate()
        assert plugin.cep_bridge.is_bound is False
        assert host_api.unregistered == [tok]

    asyncio.run(_run_lifecycle())
