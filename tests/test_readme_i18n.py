"""README bilingual pairing guardrail (README.md ↔ README.zh.md).

The pairing map below is the machine-checked record of which English heading
corresponds to which Chinese heading. Adding a `##` section to either README
without updating this map (and the other language) fails the suite — the two
versions cannot drift silently. Each version must also link to the other
(language switch line under the title).
"""

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# English `##` heading -> Chinese `##` heading. Single source of truth for the
# bilingual pairing; update BOTH this map and the two READMEs together.
HEADING_PAIRS: dict[str, str] = {
    "Current Shape": "当前形态",
    "Interactive GUI": "交互式界面",
    "Offline Demo (provider-free)": "离线演示（无需模型服务）",
    "Quick Start": "快速开始",
    "Runtime Modes": "运行时模式",
    "Configuration": "配置",
    "Runtime Data": "运行时数据",
    "Observability": "可观测性",
    "Repository Map": "仓库地图",
    "Testing": "测试",
    "Documentation": "文档",
}


def _headings(text: str) -> set[str]:
    return set(re.findall(r"^## (.+)$", text, flags=re.MULTILINE))


def test_readme_versions_link_to_each_other():
    en = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    zh = (PROJECT_ROOT / "README.zh.md").read_text(encoding="utf-8")
    assert "README.zh.md" in en, "README.md must link to the Chinese version"
    assert "README.md" in zh, "README.zh.md must link to the English version"


def test_readme_heading_parity():
    en = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    zh = (PROJECT_ROOT / "README.zh.md").read_text(encoding="utf-8")
    en_headings = _headings(en)
    zh_headings = _headings(zh)
    assert en_headings == set(HEADING_PAIRS), (
        f"README.md headings drifted from HEADING_PAIRS: "
        f"missing={set(HEADING_PAIRS) - en_headings}, "
        f"extra={en_headings - set(HEADING_PAIRS)}"
    )
    assert zh_headings == set(HEADING_PAIRS.values()), (
        f"README.zh.md headings drifted from HEADING_PAIRS: "
        f"missing={set(HEADING_PAIRS.values()) - zh_headings}, "
        f"extra={zh_headings - set(HEADING_PAIRS.values())}"
    )
