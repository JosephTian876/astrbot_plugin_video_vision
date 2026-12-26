"""文档与实现一致性（R2B 维度 9 的 9 处）。

对应修复项：B19。断言写得很具体 —— 文档写错一次，这里就会红。
"""

from __future__ import annotations

import json
from pathlib import Path

from vv_plugin.hooks.llm_request import _NEUTRALIZE_TEXT

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")
CHANGELOG = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
METADATA = (REPO / "metadata.yaml").read_text(encoding="utf-8")
SCHEMA = json.loads((REPO / "_conf_schema.json").read_text(encoding="utf-8"))
MEDIA_SOURCE = (REPO / "core" / "media.py").read_text(encoding="utf-8")


def squash(text: str) -> str:
    return "".join(text.split())


def test_version_is_bumped():
    """0.5.0：CEP v2 升级、一键复用提供商、连接池重试与插件市场全仓合规。"""
    assert "version: 0.5.0" in METADATA
    assert CHANGELOG.startswith("# 更新日志")
    assert "## 0.5.0" in CHANGELOG
    assert "## 0.4.1" in CHANGELOG
    assert "## 0.4.0" in CHANGELOG
    assert "## 0.3.2" in CHANGELOG
    # 历史条目必须保留（用户升级时要能查旧版本改了什么）
    assert "## 0.3.1" in CHANGELOG
    assert "## 0.3.0" in CHANGELOG
    assert "## 0.2.1" in CHANGELOG
    # README 也要提一次当前版本（用户第一眼看到的地方），且不许还写着旧版本
    assert "当前版本 **0.5.0**" in README
    assert "当前版本 **0.4.1**" not in README
    assert "当前版本 **0.4.0**" not in README
    assert "当前版本 **0.3.2**" not in README
    assert "当前版本 **0.3.1**" not in README
    assert "当前版本 **0.3.0**" not in README
    assert "当前版本 **0.2.1**" not in README


def test_changelog_030_lists_the_three_changes_and_the_falsified_claim():
    """F.2 要求的五段：六个键、限流、缓存、删装饰器、既有用例全绿。

    另外必须写清**被证伪的说法**：追问不重发视频时插件根本不运行，
    所以"连续追问更快"不成立。
    """
    section = CHANGELOG.split("## 0.3.0", 1)[1].split("## 0.2.1", 1)[0]
    for needle in (
        "ffmpeg_max_concurrency",
        "ffmpeg_queue_timeout_sec",
        "ffmpeg_singleflight",
        # 修正审计 §B.1 的前提：上限不是"无限"，而是默认线程池的 min(32, cpu+4)
        "min(32",
    ):
        assert needle in section, needle


def test_changelog_021_lists_the_fixed_items():
    section = CHANGELOG.split("## 0.2.1", 1)[1].split("## 0.2.0", 1)[0]
    for needle in ("缓存", "truncate", "-fs", "GreedyStr", "1e999", "tests/", "18MB"):
        assert needle in section, needle


def test_astrbot_lower_bound_matches_what_the_code_needs():
    """mark_as_temp 自 4.24.1 起，占位符与 modalities 自 4.23.5 起。"""
    assert 'astrbot_version: ">=4.24.1,<5"' in METADATA
    assert "需要 **AstrBot >= 4.26**" not in CHANGELOG
    assert "4.24.1" in CHANGELOG
    assert "4.23.5" in CHANGELOG
    assert "AstrBot **>= 4.24.1**" in README


def test_astrbot_lower_bound_says_it_was_not_run_on_that_version():
    """回归（VERIFY2 P3-9）：下界是按符号存在性论证的，文档不能暗示实跑过。"""
    for text in (README, CHANGELOG):
        assert "符号存在性" in text
        assert "没有在 4.24.1 上" in text
        assert "/videotest` 输出回报" in text


def test_size_fuse_claim_is_no_longer_absolute():
    assert "不会压出超预算的文件" not in README
    assert "不会压出超预算的文件" not in MEDIA_SOURCE
    assert "-fs" in README
    assert "硬上限" in README


def test_core_zero_dependency_claim_is_qualified():
    assert "core/ 下**不允许**出现 `import astrbot`" not in README
    assert "除 `injector.py` 从 `astrbot.api` 取 `logger`" in README
    assert "astrbot.api" in README


def test_code_side_dependency_claims_match_reality():
    """回归（VERIFY2 P3-2）：README 改了口径，代码里的两句规则没跟着改。

    ``core/__init__.py`` 曾写"本包内所有模块**不得**导入 astrbot.*"，而
    ``core/injector.py`` 的 import 段就 ``from astrbot.api import logger``；
    ``injector.py`` 的模块 docstring 也曾写"**不依赖 AstrBot**"。
    这里同时锁两件事：说法必须限定，**实际导入**也只允许那一条。
    """
    import ast

    package = (REPO / "core" / "__init__.py").read_text(encoding="utf-8")
    injector = (REPO / "core" / "injector.py").read_text(encoding="utf-8")
    assert "不得**导入 astrbot" not in package
    assert "astrbot.api" in package
    assert "**不依赖 AstrBot**" not in injector

    imports: list[tuple[str, str, list[str]]] = []
    for path in sorted((REPO / "core").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "astrbot"
            ):
                imports.append(
                    (path.name, node.module or "", [a.name for a in node.names])
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("astrbot"):
                        imports.append((path.name, alias.name, []))
    assert imports == [("injector.py", "astrbot.api", ["logger"])], imports


def test_readme_directory_tree_lists_every_core_module():
    """目录树必须与 ``core/*.py`` 一一对应（本轮新增 ``decide.py`` 时踩到的漂移）。"""
    import re

    listed = set(re.findall(r"^│\s+[├└]── (\w+)\.py", README, re.MULTILINE))
    actual = {path.stem for path in (REPO / "core").glob("*.py")} - {"__init__"}
    assert listed == actual, f"README 少列/多列: {sorted(listed ^ actual)}"
    assert "decide.py" in README, "判决模块必须出现在目录树里"


def test_hide_local_path_example_matches_the_real_output():
    assert "[Video: fileseg_xxx.mp4]" not in README
    real = _NEUTRALIZE_TEXT["gemini_native"].replace("{name}", "fileseg_xxx.mp4")
    assert squash(real) in squash(README)


def test_compat_table_describes_the_real_rewrite():
    assert "改写成不含路径的说明" in README


def test_videotest_example_matches_the_new_report():
    for needle in (
        "## `/videotest` 诊断指令",
        "模式   : gemini_native",
        "provider: type=",
        "闸门   :",
        "编码上限:",
        "MIME   :",
        "凭据   : 视觉服务",
        "prompt :",
    ):
        assert needle in README, needle
    assert "l10_probe.mp4" not in README


def test_the_verdict_label_in_the_docs_is_not_the_one_the_companion_deletes():
    """README 的示例必须用 `结论`：`判定   :` 会被陪伴插件在发出前删掉。

    证据与守卫源码见 ``tests/test_interop.py`` 的模块说明。
    """
    from vv_plugin.core.diagnostics import VERDICT_LABEL

    assert VERDICT_LABEL == "结论   :"
    assert f"{VERDICT_LABEL} 体积 21.8MB > 闸门 13.0MB → 压缩" in README
    # 示例正文里不能留旧标签（正文里出现"判定"只允许是在解释它为什么不能用）
    assert "判定   : 体积" not in README
    assert "判定   : 未超限" not in README
    # 兼容性表格里必须点名这条出站文本约束（否则读者不知道为什么不能改回「判定」）
    assert "出站文本不长得像复核字段" in README
    assert "user_memory.py:9174-9210" in README
    assert "test_interop.py" in README
    assert "跨插件兼容" in CHANGELOG


def test_videotest_honesty_lines_are_documented():
    """0.2.1 新增的三类"说清楚"：corrupt 判定、未知后缀警示、配置修正回显。"""
    assert "无法解析（时长读取失败）→ 会以 corrupt 失败" in README
    assert "不在已知视频容器内" in README
    assert "(推断)" in README
    assert "配置修正:" in README
    assert "配置提示:" in README


def test_degradation_warning_promise_is_precise():
    hint = SCHEMA["provider_mode"]["hint"]
    assert "告警一次" in hint
    assert "钩子不再重复告警" in hint
    assert "真的只告警一次" in CHANGELOG


def test_cache_single_artifact_behaviour_is_documented():
    assert "不会进缓存" in SCHEMA["cache_max_mb"]["hint"]
    assert "不会进缓存" in README


def test_videotest_extension_check_is_documented():
    assert "不校验扩展名" in README


def test_truncate_semantics_are_documented():
    assert "按体积预算" in SCHEMA["oversize_action"]["hint"]
    assert "truncate_to" in SCHEMA["oversize_action"]["hint"]
    assert "按体积预算截断" in README or "按体积截断" in README


def test_data_uri_hard_limit_is_documented():
    assert "18MB" in README
    assert "18MB" in SCHEMA["max_size_mb"]["hint"]


def test_requirements_has_no_new_runtime_dependency():
    requirements = (REPO / "requirements.txt").read_text(encoding="utf-8")
    for line in requirements.splitlines():
        stripped = line.strip()
        assert not stripped or stripped.startswith("#"), stripped


def test_schema_hints_mention_the_new_guards():
    assert "墙钟" in SCHEMA["max_compress_seconds"]["hint"]
    assert "1.3-3.2" in SCHEMA["compress_max_mb"]["hint"]


def test_compress_hint_explains_the_gate_ceiling():
    """回归（VERIFY2 P3-3）：面板 hint 只说"必须小于闸门"，没说会被闸门收敛。

    README / CHANGELOG 都写了 90%，只有用户真会在面板上读到的那一句漏了 ——
    于是"我填了 15，为什么生效 11.7"在面板里查不到解释。
    """
    hint = SCHEMA["compress_max_mb"]["hint"]
    assert "max_size_mb" in hint
    assert "90%" in hint
    assert "启动" in hint and "/videotest" in hint
    assert "11.7" in hint and "13.0" in hint  # 例子里的原值 -> 生效值


def test_videotest_entry_points_are_documented_honestly():
    """``/videotest`` 只能从**本条事件**里拿视频，文档不能承诺做不到的事。

    旧 README 写「或回复一条含视频的消息」还算对，但插件内提示写的是
    「或先发一个视频/视频文件，再发送 /videotest」—— 真机上那是两条独立消息、
    两个独立事件（11:34:35 发视频 → 11:34:40 发命令 → 只得到用法提示）。
    """
    from vv_plugin.core.diagnostics import USAGE_TEXT

    # README：三种入口 + 明确写出"先发视频再发命令不行"
    assert "引用（回复）那条视频消息" in README
    assert "先单独发一个视频" in README
    assert "是不行的" in README
    # 插件内提示：同样的说法，且旧的那句必须消失
    assert "引用（回复）那条视频消息" in USAGE_TEXT
    assert "先单独发一个视频" in USAGE_TEXT
    assert "再发送 /videotest" not in USAGE_TEXT
    assert "先发视频再发命令" in CHANGELOG


# ---------------------------------------------------- 0.3.0：限流 / 缓存文档


def test_schema_hints_explain_the_concurrency_knobs():
    """面板 hint 必须把语义说全：0=关闭、排队上限、singleflight 依赖缓存。"""
    max_hint = SCHEMA["ffmpeg_max_concurrency"]["hint"]
    assert "并发" in max_hint
    assert "0" in max_hint and "关闭" in max_hint
    queue_hint = SCHEMA["ffmpeg_queue_timeout_sec"]["hint"]
    assert "排队" in queue_hint
    assert "busy" in queue_hint
    flight_hint = SCHEMA["ffmpeg_singleflight"]["hint"]
    assert "singleflight" in flight_hint
    assert "cache_enabled" in flight_hint


def test_readme_documents_the_concurrency_section():
    assert "## 并发、排队与缓存" in README
    for needle in (
        "ffmpeg_max_concurrency",
        "ffmpeg_queue_timeout_sec",
        "ffmpeg_singleflight",
        # 审计 §B.1 要求修正的说法：上限不是"无限"，而是默认线程池
        "min(32, cpu+4)",
        # 失败分类表里要有 busy
        "busy",
    ):
        assert needle in README, needle
    assert "无限并发" not in README
    assert "不会压出超预算的文件" not in README


# ---------------------------------------------- 0.3.0：视觉结果缓存（文档）


def test_schema_hints_explain_the_vision_cache_knobs():
    """面板 hint 必须写清"只对完全相同的重复投递命中"、TTL 与容量语义。"""
    enabled = SCHEMA["vision_cache_enabled"]["hint"]
    assert "完全相同" in enabled
    assert "重启" in enabled or "内存" in enabled
    ttl = SCHEMA["vision_cache_ttl_sec"]["hint"]
    assert "TTL" in ttl or "存活" in ttl
    assert "续期" in ttl
    entries = SCHEMA["vision_cache_max_entries"]["hint"]
    assert "LRU" in entries or "最久未使用" in entries
    assert "内存" in entries


def test_vision_cache_hint_names_the_compress_cache_coupling():
    """P1-2：面板上必须能查到"关掉压缩缓存会怎样"。

    修 P1-1 之前，这个组合是"视觉缓存永不命中"；修好之后是"仍然命中，但需要压缩
    的视频每次都要重压一遍"。hint 必须写**修好之后的事实**，不能留过时警告。
    """
    hint = SCHEMA["vision_cache_enabled"]["hint"]
    assert "cache_enabled" in hint
    assert "不影响" in hint and "命中" in hint
    assert "重" in hint and "压" in hint


def test_readme_documents_the_vision_cache_section():
    assert "vision_cache_enabled" in README
    assert "vision_cache_ttl_sec" in README
    assert "vision_cache_max_entries" in README
    assert "视觉缓存" in README
    # 审计证伪过的那句话不许出现在 README 里（追问不重发视频时插件根本不运行）
    assert "连续追问" not in README
    assert "追问更快" not in README
    # 缓存只对"完全相同的重复投递"生效，这一点必须写清楚
    assert "完全相同的" in README or "完全相同" in README
    # /videotest 绕过缓存必须写清楚（诊断要真实调用）
    assert "绕过" in README or "不经过缓存" in README


def test_changelog_030_explains_the_vision_cache():
    section = CHANGELOG.split("## 0.3.0", 1)[1].split("## 0.2.1", 1)[0]
    for needle in (
        "vision_cache_enabled",
        "vision_cache_ttl_sec",
        "vision_cache_max_entries",
        # 被证伪的说法必须写明，否则用户会以为"追问更快"
        "连续追问",
    ):
        assert needle in section, needle


# ------------------------------------- 0.3.0 文档诚实（VERIFY-B P2-1 / P2-2 / P3）


def test_readme_cache_benefit_matches_the_measured_posts():
    """缓存收益只能写成「同一视频 + 同一提问 + 同一模型/prompt 的重复投递」。

    VERIFY-B P2-1：0.3.0 的 README 把收益写反（「现在会各花一次」），并且把
    ``/videotest`` 当成受益场景 —— 而它**绕过**缓存（§2.6 实测两次都真 POST）。
    """
    assert "现在会各花一次" not in README
    assert "现在只付一次" in README
    # 受益条件写全（视频字节 + 提问 + 模型/prompt 三个维度）
    assert "同一视频+同一提问+同一模型/prompt" in squash(README)
    # /videotest 不是受益场景，必须显式写清
    assert "不是受益场景" in README
    # API 计数证据必须在正文里（不能只有「会变快」这类形容词）
    assert "服务端 `POST` 增量" in README
    assert "+1" in README and "+0" in README


def test_equivalence_claim_is_scoped_and_names_the_budget_warning_exception():
    """VERIFY-B P2-2：三开关全关 ⇏ 逐字节等价；唯一例外是那条预算告警。

    实测（探针见交付记录）：三开关全关 + 0.2.1 旧键 ``max_compress_seconds=45``
    → 0 差异；改成 60 时 ``normalized()`` 多一条预算告警（启动 WARNING +
    ``/videotest`` 的 ``配置修正:`` 行）。告警与三个开关无关。
    """
    for text, name in ((README, "README"), (CHANGELOG, "CHANGELOG")):
        flat = squash(text)
        assert "逐字节回到 0.2.1" not in flat, name
        assert "逐字节行为" not in flat, name
        assert "注入决策与既有日志行为等价" in flat, name
        assert "唯一的例外" in flat, name
        assert "预算告警" in flat, name
        assert "max_compress_seconds" in flat, name


def test_readme_says_three_switches_not_two():
    """README 标题写「两条开关」而表里是三行（VERIFY-B P3-1）。"""
    assert "两条开关" not in README
    assert "三条开关" in README
    assert "三条开关" in CHANGELOG


def test_vision_cache_is_documented_as_openai_compat_only():
    """VERIFY-B P3-2：``gemini_native`` 不产生文本结果，缓存既不查也不写。"""
    cache_section = README.split("### 视觉理解结果缓存", 1)[1].split("### ", 1)[0]
    assert "只在`openai_compat`生效" in squash(cache_section)
    assert "gemini_native" in cache_section
    assert "只在 `openai_compat` 生效" in CHANGELOG


def test_metadata_yaml_has_the_required_fields():
    """``@register`` 删掉之后，``metadata.yaml`` 是**唯一**的身份来源。

    AstrBot 的 ``_PluginUpdater.validate_plugin_metadata`` 要求
    ``name/desc/version/author`` 都是非空字符串（缺了插件直接加载失败），
    ``load()`` 再用这些字段逐个覆盖 ``star_map`` 里的身份，``repo`` 则是插件
    更新的唯一来源。这里用行式解析（不引 yaml 依赖）把四要素 + repo + 版本格式锁住。
    """
    import re

    fields: dict[str, str] = {}
    for line in METADATA.splitlines():
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
        if match:
            fields[match.group(1)] = match.group(2).strip()

    for key in ("name", "desc", "version", "author"):
        assert fields.get(key), f"metadata.yaml 缺少必需字段 {key}"
        assert fields[key] != "|", f"metadata.yaml 的 {key} 是空的块标量"
    assert re.fullmatch(r"\d+\.\d+\.\d+", fields["version"]), fields["version"]
    assert fields["version"] == "0.5.0"
    assert fields["repo"].startswith("https://"), fields["repo"]
    assert fields["name"] == "astrbot_plugin_video_vision"
    # 四个必填字段之外，面板展示用的字段也不许丢
    for key in ("display_name", "short_desc", "astrbot_version"):
        assert fields.get(key), f"metadata.yaml 缺少 {key}"
    # 特性清单要跟着版本走：每个对外行为都得在 description 里露过面
    assert "ffmpeg 并发限流" in METADATA
    assert "视觉理解结果缓存" in METADATA
    # 0.3.2：引用视频（ref 形态）下载
    assert "ref 形态" in METADATA


# ------------------------------------------- 0.3.1：核心原生视频输入时让位


def test_readme_documents_the_native_yield():
    """让位：README 必须写清两条判据、4.29.1 上零变化、以及"测不到的那一半"。

    这一版最容易写错的两处：把 ``modalities`` 未配置当成"支持 video"（核心会把
    ``video_urls`` 清空，让位等于丢视频），以及暗示本仓库验证过"核心真的把视频
    送到了 provider"（那只能在装了 PR #10202 的环境里看）。
    """
    heading = "## 核心自己会传视频时自动让位"
    assert heading in README
    section = README.split(heading, 1)[1].split("\n## ", 1)[0]
    for needle in ('"video"', "video_urls", "modalities", "hide_local_path", "4.29.1"):
        assert needle in section, needle
    # 让位与 provider_mode 无关（闸门在 _effective_mode 之前），必须写明，
    # 否则 openai_compat 用户会以为"视觉服务再也不会被调用"是 bug。
    assert "provider_mode" in section
    assert "PR #10202" in README
    # 不设去重标记这件事必须写在文档里（否则下一个人会"顺手"补上）
    assert "_DONE_ATTR" in section or "去重标记" in section


def test_changelog_031_pins_the_yield_contract():
    """CHANGELOG 的 0.3.1 段要能独立回答"为什么、判据、代价、怎么验"。"""
    section = CHANGELOG.split("## 0.3.1", 1)[1].split("## 0.3.0", 1)[0]
    for needle in (
        "video_urls",
        "modalities",
        "hide_local_path",
        "_DONE_ATTR",
        "4.29.1",
        "675 passed",
    ):
        assert needle in section, needle


def test_readme_modality_checklist_covers_the_three_modes():
    """模态勾选表：三种模式各自"需要 / 不要"与原因，缺一行就会重新长出猜测。

    勾错模态不会报错，只会让视频静默消失 —— 这张表是用户唯一能自查的地方，所以
    三行与三列都要锁住，防止将来悄悄删掉某一行。
    """
    heading = "### 三种模式该勾哪些模态"
    assert heading in README
    section = README.split(heading, 1)[1].split("\n## ", 1)[0]

    for mode in ("核心原生", "gemini_native", "openai_compat"):
        assert mode in section, mode
    for column in ("需要勾选", "不要勾选", "一句话原因"):
        assert column in section, column
    # 两个槽位的事实必须写全：audio 是借道，video 是原生
    assert "`audio`" in section and "`video`" in section
    # 核对办法指向真实的诊断输出（闸门 ② 就是 modalities 判定）
    assert "闸门" in section


# ------------------------------------ 「陪伴」宿主的只读状态接口（互操作文档）


def test_readme_documents_the_companion_status_contract():
    """接口是**鸭子类型约定**，唯一让别人看到它的地方就是 README。

    这里锁四件事：字面量、四个字段、同步约束，以及最容易漏的那句"宿主 catalog
    没登记就不会被调用"—— 少了最后一条，读者会以为装上插件页面上就多一张卡。
    """
    heading = "### 与「陪伴」宿主的只读状态接口"
    assert heading in README
    section = README.split(heading, 1)[1].split("\n## ", 1)[0]

    assert "不是 AstrBot 官方字段" in section
    assert "companion_v2_status" in section
    assert "extension_api" in section
    assert "companion.provider-status.v1" in section
    assert "astrbot_plugin_video_vision" in section
    for field in ("schema", "plugin_id", "enabled", "runtime_ready"):
        assert f"`{field}`" in section, field
    # 同步 + 降级语义：这两条改了宿主就会显示 installed / waiting
    assert "同步" in section and "async def" in section
    assert "降级" in section and "gemini_native" in section
    # 生效前提：宿主 catalog 必须先登记本插件
    assert "EXTERNAL_PROVIDERS" in section
    assert "陪伴小屋" in section


def test_changelog_040_has_no_broken_escapes_and_041_lists_fixes():
    section_041 = CHANGELOG.split("## 0.4.1", 1)[1].split("## 0.4.0", 1)[0]
    for needle in (
        "<attachment>",
        "selected_provider",
        "SSRF",
        "AsyncSingleFlight",
        ".ts",
        "_DONE_ATTR",
    ):
        assert needle in section_041, needle

    section_040 = CHANGELOG.split("## 0.4.0", 1)[1].split("## 0.3.2", 1)[0]
    for needle in ("`req.video_urls`", "`extension_api.companion_v2_status()`", "`ruff`"):
        assert needle in section_040, needle
    for control_char in ("\x07", "\x0b", "\x1b"):
        assert control_char not in section_040


def test_production_code_never_uses_stdlib_logging():
    """插件市场全仓 AST 合规门禁（cloud.astrbot.app）：含 tests/ 在内禁止内置 ``logging``。"""
    import ast

    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    all_py_files = sorted(
        path
        for path in REPO.rglob("*.py")
        if not any(part in skip_dirs for part in path.parts)
    )
    assert all_py_files, "未扫描到任何 .py 文件"

    offenders: list[str] = []
    del_offenders: list[str] = []
    prod_print_offenders: list[str] = []
    astrbot_logger_files: set[str] = set()
    for path in all_py_files:
        rel_parts = path.relative_to(REPO).parts
        rel = path.relative_to(REPO).as_posix()
        is_test = "tests" in rel_parts
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "logging" or alias.name.startswith("logging."):
                        offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "logging" or mod.startswith("logging."):
                    offenders.append(f"{rel}:{node.lineno}: from {mod}")
                if (
                    not is_test
                    and mod == "astrbot.api"
                    and any(a.name == "logger" for a in node.names)
                ):
                    astrbot_logger_files.add(rel)
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "logging"
            ):
                offenders.append(f"{rel}:{node.lineno}: logging.{node.attr}")
            elif isinstance(node, ast.FunctionDef) and node.name == "__del__":
                del_offenders.append(f"{rel}:{node.lineno}: def __del__")
            elif isinstance(node, ast.Call):
                fn = node.func
                if not is_test and isinstance(fn, ast.Name) and fn.id == "print":
                    prod_print_offenders.append(f"{rel}:{node.lineno}: print()")
                name = getattr(fn, "attr", None) or getattr(fn, "id", None)
                if name in {"import_module", "__import__"}:
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value == "logging" or arg.value.startswith(
                                "logging."
                            ):
                                offenders.append(
                                    f"{rel}:{node.lineno}: {name}({arg.value!r})"
                                )
        if not is_test:
            assert '"plugin_data"' not in source and "'plugin_data'" not in source, (
                f"{rel} 不应手拼 plugin_data，请使用 StarTools.get_data_dir()"
            )

    assert offenders == [], "全仓（含 tests/）违规使用内置 logging:\n" + "\n".join(offenders)
    assert del_offenders == [], "全仓禁止定义 __del__:\n" + "\n".join(del_offenders)
    assert prod_print_offenders == [], "生产代码禁止 print():\n" + "\n".join(
        prod_print_offenders
    )
    assert {"main.py", "hooks/llm_request.py", "core/injector.py"} <= astrbot_logger_files

    gitattributes = (REPO / ".gitattributes").read_text(encoding="utf-8")
    assert "docs/architecture.png export-ignore" in gitattributes
    assert "tests/ export-ignore" in gitattributes


def test_architecture_diagram_is_present_linked_and_timeless():
    """架构图资产齐备、已嵌入 README，且不含易过期的版本号或文件行数。"""
    import re

    png = REPO / "docs" / "architecture.png"
    html = REPO / "docs" / "architecture.html"
    assert png.is_file(), "缺少 docs/architecture.png"
    assert html.is_file(), "缺少 docs/architecture.html"
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), (
        "docs/architecture.png 不是有效 PNG"
    )
    assert "docs/architecture.png" in README, "README 未嵌入架构图 docs/architecture.png"

    html_text = html.read_text(encoding="utf-8")
    assert not re.search(r"\bv?\d+\.\d+\.\d+\b", html_text), (
        "架构图 HTML 不应包含易过期的精确版本号"
    )
    assert not re.search(r"\d+\s*行", html_text), (
        "架构图 HTML 不应包含易过期的文件行数统计"
    )

