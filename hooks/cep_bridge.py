"""MIT-safe, duck-typed CEP v2 capability panel bridge for 基米看得见视频.

Connects ``VideoVisionPlugin`` to ``astrbot_plugin_private_companion``'s
``understanding.video`` capability slot using pure JSON-compatible dicts and
duck-typed ``extension_api`` calls only:

- ZERO imports of ``astrbot_plugin_private_companion`` internals;
- ZERO imports of ``astrbot`` framework modules;
- ZERO stdlib ``logging`` imports (injected logger falls back to no-op);
- 100% silent no-op when ``private_companion`` is absent or on an older version;
- Strict zero-secret / zero-raw-path sanitization for all status snapshots;
- Coexists cleanly alongside v1 ``plugin.extension_api.companion_v2_status()``.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..core.config import VALID_PROVIDER_MODES, VideoConfig

__all__ = [
    "CAPABILITY_PANEL_PROTOCOL",
    "CAPABILITY_STATUS_SCHEMA",
    "COMPANION_PLUGIN_ID",
    "FORBIDDEN_SETTING_KEYS",
    "PANEL_ID",
    "PANEL_SLOT",
    "PLUGIN_ID",
    "SAFE_SETTING_KEYS",
    "VideoVisionCepBridge",
    "build_actions",
    "build_settings_schema",
    "find_companion_extension_api",
]

COMPANION_PLUGIN_ID = "astrbot_plugin_private_companion"
PLUGIN_ID = "astrbot_plugin_video_vision"
PANEL_ID = "video_vision.main"
PANEL_SLOT = "understanding.video"
CAPABILITY_PANEL_PROTOCOL = "companion.capability-panel.v1"
CAPABILITY_STATUS_SCHEMA = "companion.capability-status.v1"
CONFIG_ROUTE = "/#/extension/plugins"

SAFE_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "enable",
        "provider_mode",
        "vision_with_question",
        "handle_quoted_video",
        "hide_local_path",
        "cache_enabled",
        "vision_cache_enabled",
        "notify_on_failure",
    }
)

_BOOL_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "enable",
        "vision_with_question",
        "handle_quoted_video",
        "hide_local_path",
        "cache_enabled",
        "vision_cache_enabled",
        "notify_on_failure",
    }
)

FORBIDDEN_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "vision_provider_id",
        "openai_base_url",
        "openai_api_key",
        "openai_model",
        "openai_timeout_sec",
        "openai_max_tokens",
        "openai_retry_times",
        "vision_verify_ssl",
        "ffmpeg_path",
        "additional_provider_types",
    }
)

_URL_RE = re.compile(r"(?i)https?://[^\s,;\"']+")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{6,}\b")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s,;\"']+")
_UNIX_PATH_RE = re.compile(r"/(?:home|root|Users|etc|var|opt|app|data)/[^\s,;\"']+")
_VERSION_LINE_RE = re.compile(r"^version\s*:\s*['\"]?([^'\"\r\n#]+)['\"]?", re.MULTILINE)


class _NullLogger:
    __slots__ = ()

    def debug(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None

    def info(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None

    def warning(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None

    def error(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None


_NULL_LOGGER = _NullLogger()


def _read_plugin_version() -> str:
    try:
        meta_path = Path(__file__).resolve().parents[1] / "metadata.yaml"
        if meta_path.is_file():
            match = _VERSION_LINE_RE.search(meta_path.read_text(encoding="utf-8"))
            if match:
                parsed = match.group(1).strip()
                if parsed:
                    return parsed[:32]
    except Exception:  # noqa: BLE001
        pass
    return "0.5.0"


def _sanitize_text(text: str, *, secrets: tuple[str, ...] = (), max_len: int = 160) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    for secret in secrets:
        tok = str(secret or "").strip()
        if len(tok) >= 4 and tok in cleaned:
            cleaned = cleaned.replace(tok, "***")
    cleaned = _URL_RE.sub("<url>", cleaned)
    cleaned = _SK_RE.sub("sk-***", cleaned)
    cleaned = _WIN_PATH_RE.sub("<path>", cleaned)
    cleaned = _UNIX_PATH_RE.sub("<path>", cleaned)
    if max_len > 0 and len(cleaned) > max_len:
        return cleaned[: max(1, max_len - 1)].rstrip() + "…"
    return cleaned


def _collect_secrets(cfg: VideoConfig) -> tuple[str, ...]:
    raw = (cfg.openai_api_key, cfg.openai_base_url, cfg.ffmpeg_path)
    out: list[str] = []
    for item in raw:
        val = str(item or "").strip()
        if len(val) >= 4 and val not in out:
            out.append(val)
    return tuple(out)


def _scan_disk_cache_sync(cache_root: str) -> tuple[int, float]:
    """Scan compressed video cache directory off the event loop: ``(file_count, total_mb)``."""
    root = str(cache_root or "").strip()
    if not root or not os.path.isdir(root):
        return 0, 0.0
    count = 0
    total_bytes = 0
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue
                try:
                    total_bytes += entry.stat().st_size
                    count += 1
                except OSError:
                    continue
    except OSError:
        return 0, 0.0
    return count, total_bytes / (1024.0 * 1024.0)


def _clear_disk_cache_sync(cache_root: str) -> int:
    """Remove cached compressed video files safely off the event loop."""
    root = str(cache_root or "").strip()
    if not root or not os.path.isdir(root):
        return 0
    removed = 0
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue
                try:
                    os.remove(entry.path)
                    removed += 1
                except OSError:
                    continue
    except OSError:
        return removed
    return removed


def find_companion_extension_api(context: Any) -> Any | None:
    """Discover active private_companion extension_api via pure duck-typing."""
    if context is None:
        return None

    star = None
    get_star = getattr(context, "get_registered_star", None)
    if callable(get_star):
        try:
            candidate = get_star(COMPANION_PLUGIN_ID)
            if candidate is not None and bool(getattr(candidate, "activated", False)):
                star = candidate
        except Exception:  # noqa: BLE001
            star = None

    if star is None:
        get_all = getattr(context, "get_all_stars", None)
        if callable(get_all):
            try:
                stars = get_all() or ()
            except Exception:  # noqa: BLE001
                stars = ()
            for candidate in stars:
                pid = (
                    getattr(candidate, "root_dir_name", None)
                    or getattr(candidate, "name", None)
                )
                if pid == COMPANION_PLUGIN_ID and bool(getattr(candidate, "activated", False)):
                    star = candidate
                    break

    if star is None:
        return None
    star_cls = getattr(star, "star_cls", None)
    return getattr(star_cls, "extension_api", None)


def _supports_panel_protocol(api: Any) -> bool:
    if not callable(getattr(api, "register_capability_panel", None)):
        return False
    caps_fn = getattr(api, "capabilities", None)
    if callable(caps_fn):
        try:
            caps = caps_fn()
        except Exception:  # noqa: BLE001
            return False
        if isinstance(caps, Mapping):
            if str(caps.get("lifecycle_state") or "").strip().lower() == "stopped":
                return False
            protocols = caps.get("protocols")
            if isinstance(protocols, Mapping):
                proto_ver = protocols.get("capability_panels")
                if proto_ver and proto_ver != CAPABILITY_PANEL_PROTOCOL:
                    return False
            primitives = caps.get("cep_v2_primitives")
            if (
                isinstance(primitives, (list, tuple, set, frozenset))
                and "register_capability_panel" not in primitives
            ):
                return False
            slots = caps.get("capability_panel_slots")
            if (
                isinstance(slots, (list, tuple, set, frozenset))
                and PANEL_SLOT not in slots
            ):
                return False
    return True


def build_settings_schema() -> list[dict[str, Any]]:
    """Return strictly safe non-secret runtime controls for the CEP v2 capability panel."""
    return [
        {
            "key": "enable",
            "type": "bool",
            "label": "启用视频原生理解",
            "description": "总开关，关闭后插件不介入任何视频请求",
            "default": True,
        },
        {
            "key": "provider_mode",
            "type": "select",
            "label": "视频理解模式",
            "description": "openai_compat 独立调用视觉服务（任意主模型可用）；gemini_native 直接原生注入 Gemini",
            "default": "openai_compat",
            "options": [
                {"value": "openai_compat", "label": "OpenAI 兼容视觉服务"},
                {"value": "gemini_native", "label": "Gemini 原生注入"},
            ],
        },
        {
            "key": "vision_with_question",
            "type": "bool",
            "label": "附带用户提问给视觉模型",
            "description": "将用户随视频发送的文字问题一并交给视觉模型作答",
            "default": True,
        },
        {
            "key": "handle_quoted_video",
            "type": "bool",
            "label": "处理引用消息中的视频",
            "description": "回复一条包含视频的消息时同样自动解析并理解视频",
            "default": True,
        },
        {
            "key": "hide_local_path",
            "type": "bool",
            "label": "注入后抹除本机路径",
            "description": "防止主模型看到本地路径后自行调用代码工具抽帧",
            "default": True,
        },
        {
            "key": "cache_enabled",
            "type": "bool",
            "label": "启用压缩磁盘缓存",
            "description": "按内容哈希缓存已压缩视频，重复投递不再重跑 ffmpeg",
            "default": True,
        },
        {
            "key": "vision_cache_enabled",
            "type": "bool",
            "label": "启用视觉结果内存缓存",
            "description": "完全相同的重复视频投递直接复用分析文本（仅 openai_compat 生效）",
            "default": True,
        },
        {
            "key": "notify_on_failure",
            "type": "bool",
            "label": "失败时向模型说明",
            "description": "视频超限或处理失败时注入简短英文说明，避免模型答非所问",
            "default": True,
        },
    ]


def build_actions() -> list[dict[str, Any]]:
    """Return safe operational actions for the capability panel."""
    return [
        {
            "id": "clear_cache",
            "label": "清空压缩与视觉缓存",
            "icon": "trash-2",
            "tone": "warn",
            "description": "清空内存中的视觉分析结果缓存与磁盘上的压缩视频缓存文件",
        }
    ]


class VideoVisionCepBridge:
    """CEP v2 ``understanding.video`` capability panel lifecycle bridge."""

    def __init__(self, plugin: Any, *, logger: Any | None = None) -> None:
        self._plugin = plugin
        self._logger = logger if logger is not None else _NULL_LOGGER
        self._api: Any | None = None
        self._panel_token: Any | None = None

    @property
    def is_bound(self) -> bool:
        return self._panel_token is not None

    @property
    def panel_token(self) -> Any | None:
        return self._panel_token

    def is_panel_active(self) -> bool:
        return not bool(getattr(self._plugin, "_terminated", False))

    def try_attach(self) -> bool:
        if bool(getattr(self._plugin, "_terminated", False)):
            return False
        api = find_companion_extension_api(getattr(self._plugin, "context", None))
        if api is None:
            return False
        return self.bind(api)

    def bind(self, extension_api: Any) -> bool:
        """Bind ``understanding.video`` capability panel idempotently."""
        if extension_api is None or bool(getattr(self._plugin, "_terminated", False)):
            return False
        if not _supports_panel_protocol(extension_api):
            return False

        if self._api is not None and self._api is not extension_api:
            self.detach()

        if self._api is extension_api and self._panel_token is not None:
            return True

        try:
            self._panel_token = extension_api.register_capability_panel(
                PANEL_ID,
                plugin_id=PLUGIN_ID,
                plugin=self._plugin,
                slot=PANEL_SLOT,
                secondary_slots=(),
                title="基米看得见视频",
                subtitle="原生视频理解 · 自动压缩缓存 · 双模式热切",
                icon="video",
                priority=60,
                is_active=self.is_panel_active,
                get_status=self.get_status,
                settings_schema=build_settings_schema(),
                update_settings=self.update_settings,
                actions=build_actions(),
                run_action=self.run_action,
                service_types=(),
                config_route=CONFIG_ROUTE,
            )
        except Exception as exc:  # noqa: BLE001
            self._panel_token = None
            self._logger.debug("[VideoVision] CEP v2 能力面板注册跳过: %s", type(exc).__name__)
            return False

        if self._panel_token is not None:
            self._api = extension_api
            self._logger.info("[VideoVision] 已接入 CEP v2 能力面板 (slot=%s)", PANEL_SLOT)
            return True
        return False

    def detach(self) -> None:
        api = self._api
        token = self._panel_token
        self._api = None
        self._panel_token = None
        if api is None or token is None:
            return
        unreg = getattr(api, "unregister_capability_panel", None)
        if callable(unreg):
            try:
                unreg(token)
            except Exception as exc:  # noqa: BLE001
                self._logger.debug("[VideoVision] 注销 CEP v2 能力面板失败（已忽略）: %s", type(exc).__name__)

    def get_safe_values(self) -> dict[str, Any]:
        cfg: VideoConfig = self._plugin.config
        return {
            "enable": bool(cfg.enable),
            "provider_mode": str(cfg.provider_mode),
            "vision_with_question": bool(cfg.vision_with_question),
            "handle_quoted_video": bool(cfg.handle_quoted_video),
            "hide_local_path": bool(cfg.hide_local_path),
            "cache_enabled": bool(cfg.cache_enabled),
            "vision_cache_enabled": bool(cfg.vision_cache_enabled),
            "notify_on_failure": bool(cfg.notify_on_failure),
        }

    def compute_revision(self, values: Mapping[str, Any] | None = None) -> str:
        payload = dict(values) if values is not None else self.get_safe_values()
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()[:16]

    async def get_status(self) -> dict[str, Any]:
        """Build strictly sanitized ``companion.capability-status.v1`` live snapshot."""
        cfg: VideoConfig = self._plugin.config
        values = self.get_safe_values()
        revision = self.compute_revision(values)
        terminated = bool(getattr(self._plugin, "_terminated", False))
        secrets = _collect_secrets(cfg)

        cache_root = str(getattr(self._plugin, "cache_root", "") or "")
        disk_files, disk_mb = await asyncio.to_thread(_scan_disk_cache_sync, cache_root)

        vision_cache = getattr(self._plugin, "vision_cache", None)
        v_entries = len(vision_cache) if vision_cache is not None else 0
        v_hits = int(getattr(getattr(vision_cache, "stats", None), "hits", 0))
        v_misses = int(getattr(getattr(vision_cache, "stats", None), "misses", 0))

        has_ffmpeg = bool(getattr(self._plugin, "ffmpeg", ""))
        has_ffprobe = bool(getattr(self._plugin, "ffprobe", ""))
        effective_mode = cfg.effective_provider_mode
        degraded_to_native = cfg.provider_mode != effective_mode

        warnings: list[str] = []
        if terminated:
            state = "unavailable"
            state_label = "已停止"
            summary = "视频理解插件已停止运行。"
        elif not cfg.enable:
            state = "disabled"
            state_label = "已停用"
            summary = "视频原生理解总开关已关闭，不介入视频消息。"
        elif degraded_to_native:
            state = "degraded"
            state_label = "已降级原生"
            summary = "未配置视觉服务通道，已自动降级为 Gemini 原生注入模式。"
            warnings.append(
                "当前为 openai_compat 模式但未选择 vision_provider_id 或填齐视觉服务三要素，已自动降级为 gemini_native。"
            )
        else:
            state = "ready"
            state_label = "运行中"
            if effective_mode == "openai_compat":
                src = "复用 AstrBot 提供商" if cfg.vision_provider_id else "独立视觉服务"
                summary = f"OpenAI 兼容视觉服务（{src}），支持自动压缩与视觉结果缓存。"
            else:
                summary = "Gemini 原生视频注入模式，直接透传视频内容块给主模型。"

        if not terminated and (not has_ffmpeg or not has_ffprobe):
            warnings.append("未检测到完整 ffmpeg / ffprobe，超限视频将跳过压缩直接按策略处理。")

        mode_label = (
            "OpenAI 视觉服务" if effective_mode == "openai_compat" else "Gemini 原生"
        )
        if effective_mode == "openai_compat":
            source_detail = (
                "复用 AstrBot 提供商"
                if cfg.vision_provider_id
                else f"独立接口 · 重试上限 {cfg.openai_retry_times} 次"
            )
        else:
            source_detail = "已从 openai_compat 降级" if degraded_to_native else "依赖主对话 Gemini 模型"

        if vision_cache is not None and effective_mode == "openai_compat":
            vcache_val = f"{v_entries} / {cfg.vision_cache_max_entries} 条"
            vcache_detail = f"命中 {v_hits} · 未命中 {v_misses} · TTL {int(cfg.vision_cache_ttl_sec)}s"
            vcache_tone = "ok"
        elif cfg.vision_cache_enabled:
            vcache_val = "仅兼容模式生效"
            vcache_detail = "gemini_native 不缓存文本分析"
            vcache_tone = "neutral"
        else:
            vcache_val = "已关闭"
            vcache_detail = "每次重复投递均重新调用视觉服务"
            vcache_tone = "neutral"

        if cfg.cache_enabled:
            dcache_val = f"{disk_files} 个 · {disk_mb:.1f} MB"
            dcache_detail = f"上限 {cfg.cache_max_mb} MB · singleflight={'开' if cfg.ffmpeg_singleflight else '关'}"
            dcache_tone = "ok"
        else:
            dcache_val = "已关闭"
            dcache_detail = f"残留 {disk_files} 个文件（{disk_mb:.1f} MB）"
            dcache_tone = "neutral"

        ffmpeg_val = "FFmpeg 就绪" if (has_ffmpeg and has_ffprobe) else "缺少 FFmpeg"
        ffmpeg_detail = (
            f"并发上限 {cfg.ffmpeg_max_concurrency} · 体积闸门 {cfg.max_size_mb:g} MB"
            f" → {cfg.compress_max_mb:g} MB"
        )

        metrics = [
            {
                "label": "理解模式",
                "value": mode_label,
                "detail": source_detail,
                "tone": "warn" if degraded_to_native else ("ok" if cfg.enable else "neutral"),
            },
            {
                "label": "压缩与并发",
                "value": ffmpeg_val,
                "detail": ffmpeg_detail,
                "tone": "ok" if (has_ffmpeg and has_ffprobe) else "warn",
            },
            {
                "label": "视觉结果缓存",
                "value": vcache_val,
                "detail": vcache_detail,
                "tone": vcache_tone,
            },
            {
                "label": "压缩磁盘缓存",
                "value": dcache_val,
                "detail": dcache_detail,
                "tone": dcache_tone,
            },
        ]

        badges = [
            {
                "label": "路径中立化: 已开启" if cfg.hide_local_path else "路径中立化: 已关闭",
                "tone": "ok" if cfg.hide_local_path else "warn",
            },
            {
                "label": "引用视频: 已开启" if cfg.handle_quoted_video else "引用视频: 已关闭",
                "tone": "ok" if cfg.handle_quoted_video else "neutral",
            },
            {
                "label": "提供商复用: 已绑定" if cfg.vision_provider_id else "提供商复用: 独立配置",
                "tone": "ok" if cfg.vision_provider_id else "neutral",
            },
            {
                "label": f"连接池重试: ≤{cfg.openai_retry_times}次",
                "tone": "ok" if cfg.openai_retry_times > 0 else "neutral",
            },
        ]

        return {
            "schema": CAPABILITY_STATUS_SCHEMA,
            "state": state,
            "state_label": state_label[:32],
            "summary": _sanitize_text(summary, secrets=secrets, max_len=160),
            "version": _read_plugin_version(),
            "metrics": metrics,
            "badges": badges[:6],
            "warnings": [
                _sanitize_text(w, secrets=secrets, max_len=180)
                for w in warnings[:4]
                if w
            ],
            "values": values,
            "revision": revision,
        }

    async def update_settings(self, changes: Mapping[str, Any]) -> dict[str, Any]:
        """Validate, persist off-thread, and hot-reload safe runtime parameters."""
        if bool(getattr(self._plugin, "_terminated", False)):
            return {
                "ok": False,
                "error": "plugin_terminated",
                "message": "插件已停止，无法更新配置。",
            }

        if not isinstance(changes, Mapping):
            return {
                "ok": False,
                "error": "invalid_changes",
                "message": "配置变更必须是字典对象。",
            }

        if not changes:
            values = self.get_safe_values()
            return {
                "ok": True,
                "updated": [],
                "values": values,
                "revision": self.compute_revision(values),
                "message": "未检测到需要更新的配置项。",
            }

        unknown_keys = sorted(str(k) for k in changes.keys() if k not in SAFE_SETTING_KEYS)
        if unknown_keys:
            return {
                "ok": False,
                "error": "forbidden_setting_key",
                "invalid_keys": unknown_keys,
                "message": f"不允许通过快捷面板修改以下配置项：{', '.join(unknown_keys)}",
            }

        validated: dict[str, Any] = {}
        for key, raw_val in changes.items():
            if key in _BOOL_SETTING_KEYS:
                if not isinstance(raw_val, bool):
                    return {
                        "ok": False,
                        "error": "invalid_setting_type",
                        "field": key,
                        "message": f"配置项 {key} 必须为布尔值。",
                    }
                validated[key] = raw_val
            elif key == "provider_mode":
                if not isinstance(raw_val, str):
                    return {
                        "ok": False,
                        "error": "invalid_setting_type",
                        "field": key,
                        "message": "provider_mode 必须为字符串。",
                    }
                norm = raw_val.strip().lower()
                if norm not in VALID_PROVIDER_MODES:
                    return {
                        "ok": False,
                        "error": "invalid_setting_value",
                        "field": key,
                        "message": f"provider_mode 取值无效：{norm}",
                    }
                validated[key] = norm

        raw_cfg_obj = getattr(self._plugin, "raw_config_obj", None)
        if raw_cfg_obj is None or not hasattr(raw_cfg_obj, "__setitem__"):
            raw_cfg_obj = dict(getattr(self._plugin, "raw_config", {}) or {})
            self._plugin.raw_config_obj = raw_cfg_obj

        sentinel = object()
        backup = {
            k: raw_cfg_obj.get(k, sentinel) if hasattr(raw_cfg_obj, "get") else sentinel
            for k in validated
        }

        try:
            for key, val in validated.items():
                raw_cfg_obj[key] = val
            snapshot = dict(raw_cfg_obj) if hasattr(raw_cfg_obj, "items") else dict(validated)
            save_fn = getattr(raw_cfg_obj, "save_config", None)
            if callable(save_fn):
                if inspect.iscoroutinefunction(save_fn):
                    await save_fn()
                else:
                    res = await asyncio.to_thread(save_fn)
                    if inspect.isawaitable(res):
                        await res
        except Exception as exc:  # noqa: BLE001
            for key, prev in backup.items():
                if prev is sentinel:
                    if hasattr(raw_cfg_obj, "pop"):
                        raw_cfg_obj.pop(key, None)
                else:
                    raw_cfg_obj[key] = prev
            self._logger.warning("[VideoVision] 保存快捷配置失败: %s", type(exc).__name__)
            return {
                "ok": False,
                "error": "save_failed",
                "message": f"保存配置失败：{type(exc).__name__}",
            }

        apply_fn = getattr(self._plugin, "apply_runtime_config", None)
        if callable(apply_fn):
            apply_fn(snapshot)

        values = self.get_safe_values()
        return {
            "ok": True,
            "updated": sorted(validated.keys()),
            "values": values,
            "revision": self.compute_revision(values),
            "message": f"已更新 {len(validated)} 项视频理解配置并实时生效。",
        }

    async def run_action(self, action_id: str) -> dict[str, Any]:
        """Execute safe operational action (``clear_cache``)."""
        if bool(getattr(self._plugin, "_terminated", False)):
            return {
                "ok": False,
                "error": "plugin_terminated",
                "message": "插件已停止，无法执行操作。",
            }

        aid = str(action_id or "").strip()
        if aid == "clear_cache":
            vision_cache = getattr(self._plugin, "vision_cache", None)
            mem_cleared = 0
            if vision_cache is not None:
                mem_cleared = len(vision_cache)
                clear_fn = getattr(vision_cache, "clear", None)
                if callable(clear_fn):
                    clear_fn()
                else:
                    entries = getattr(vision_cache, "_entries", None)
                    if hasattr(entries, "clear"):
                        entries.clear()

            cache_root = str(getattr(self._plugin, "cache_root", "") or "")
            disk_cleared = await asyncio.to_thread(_clear_disk_cache_sync, cache_root)
            if mem_cleared == 0 and disk_cleared == 0:
                msg = "当前视觉结果缓存与压缩磁盘缓存均为空。"
            else:
                msg = f"已清空缓存（视觉缓存 {mem_cleared} 条，压缩文件 {disk_cleared} 个）。"
            return {
                "ok": True,
                "action_id": "clear_cache",
                "vision_cleared": mem_cleared,
                "disk_cleared": disk_cleared,
                "message": msg,
            }

        return {
            "ok": False,
            "error": "unknown_action",
            "message": f"不支持的操作：{aid or '<empty>'}",
        }
