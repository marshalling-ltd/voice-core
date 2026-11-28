"""Checks on the documentation that mkdocs does not make. Run with: python3 -m unittest discover -s scripts

`mkdocs build --strict` (the docs workflow) catches broken links. These catch the pages that are
there but wrong: a page nobody can reach, and a module table that has fallen behind the files in
`src/`. The same checks as voice-notes, fitted to voice-core's single architecture page.
"""

import os
import re
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ARCHITECTURE = ("docs", "architecture.md")


def read(*path):
    with open(os.path.join(ROOT, *path), encoding="utf-8") as f:
        return f.read()


def section(heading):
    """The text under a `## heading` of the architecture page, up to the next `## `."""
    page = read(*ARCHITECTURE)
    marker = f"\n## {heading}\n"
    if marker not in page:
        raise AssertionError(f"no '## {heading}' section in docs/architecture.md")
    return page.split(marker, 1)[1].split("\n## ", 1)[0]


def table_paths(text):
    """Every path in backticks in the first column of the tables in `text`."""
    rows = [l for l in text.splitlines() if l.startswith("| `")]
    return {p for row in rows for p in re.findall(r"`([^`]+)`", row.split("|")[1])}


def source_files(folder):
    """The `.rs` files of a folder under `src/`, without the `_tests.rs` files."""
    return {n for n in os.listdir(os.path.join(ROOT, "src", folder))
            if n.endswith(".rs") and not n.endswith("_tests.rs")}


class DocsTests(unittest.TestCase):
    def test_every_page_is_in_the_menu(self):
        nav = read("mkdocs.yml").split("\nnav:\n", 1)[1]
        listed = set(re.findall(r":\s*(\S+\.md)\s*$", nav, re.M))
        docs = os.path.join(ROOT, "docs")
        found = set()
        for folder, _, files in os.walk(docs):
            found |= {os.path.relpath(os.path.join(folder, n), docs) for n in files if n.endswith(".md")}
        self.assertEqual(sorted(found - listed), [], "pages missing from the nav in mkdocs.yml")
        self.assertEqual(sorted(listed - found), [], "nav entries without a page")

    def test_the_module_table_names_every_module(self):
        listed = table_paths(section("Modules"))
        modules = {f"src/{n}" for n in source_files("")}
        for name in os.listdir(os.path.join(ROOT, "src")):
            if os.path.isdir(os.path.join(ROOT, "src", name)):
                # A folder is named either as a whole (`src/biometrics/`) or file by file.
                if f"src/{name}/" in listed:
                    modules.add(f"src/{name}/")
                else:
                    modules |= {f"src/{name}/{f}" for f in source_files(name) if f != "mod.rs"}
        self.assertEqual(sorted(modules - listed), [], "modules missing from the Modules table in docs/architecture.md")

    def test_the_module_table_names_no_path_that_is_gone(self):
        gone = sorted(p for p in table_paths(section("Modules")) if not os.path.exists(os.path.join(ROOT, p)))
        self.assertEqual(gone, [], "paths in the Modules table of docs/architecture.md that do not exist")

    def test_the_admin_lock_table_names_every_biometrics_file(self):
        listed = table_paths(section("Admin lock"))
        files = source_files("biometrics") - {"mod.rs"}
        self.assertEqual(sorted(files - listed), [], "src/biometrics/ files missing from the Admin lock table")
        self.assertEqual(sorted(listed - files), [], "files in the Admin lock table that are not in src/biometrics/")


if __name__ == "__main__":
    unittest.main()
