"""Release metadata agrees with itself, and links from the app and README lead somewhere."""

import re
import tomllib
from pathlib import Path

import pytest

from retention import __version__

ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r"\]\((?!https?://|#)([^)#]+)(?:#[^)]*)?\)")


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def slugs(markdown: str) -> set[str]:
    """Heading anchors as GitHub and MkDocs both build them for plain headings."""
    headings = re.findall(r"^#+ (.+)$", markdown, flags=re.MULTILINE)
    return {re.sub(r"[^\w\s-]", "", h).strip().lower().replace(" ", "-") for h in headings}


def test_version_is_the_same_everywhere() -> None:
    assert tomllib.loads(read("pyproject.toml"))["project"]["version"] == __version__
    assert f"\nversion: {__version__}\n" in read("CITATION.cff")
    released = re.findall(r"^## (\d+\.\d+\.\d+)", read("CHANGELOG.md"), flags=re.MULTILINE)
    assert released[0] == __version__


def test_app_errors_link_to_real_entries() -> None:
    used = {
        anchor
        for path in (ROOT / "app").rglob("*.py")
        for anchor in re.findall(r'help_link\(\s*"([^"]+)"', path.read_text(encoding="utf-8"))
    }
    assert used
    assert used <= slugs(read("docs/troubleshooting.md"))


@pytest.mark.parametrize("name", ["README.md", "DATA.md"])
def test_relative_links_exist(name: str) -> None:
    """MkDocs checks docs/; these pages sit outside it."""
    broken = [target for target in LINK.findall(read(name)) if not (ROOT / target).exists()]
    assert not broken
