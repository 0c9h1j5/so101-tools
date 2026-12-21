import ast
import io
import tokenize
import subprocess
from xml.parsers import expat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

def _git_paths(*args):
    output = subprocess.check_output(["git", *args], cwd=ROOT)
    return set(output.decode("utf-8").split("\0")) - {""}


def _guarded_files():
    original = _git_paths("ls-tree", "-rz", "--name-only", "origin/main")
    current = _git_paths("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    return sorted(
        name for name in current - original
        if not name.startswith(".audit/") and (name.endswith((".py", ".toml", ".xml")) or Path(name).name == ".env.example")
    )


GUARDED_FILES = _guarded_files()


def _comment_lines(text):
    return [t.start[0] for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]


def _docstring_owners(tree):
    owners = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                owners.append(getattr(node, "name", "<module>"))
    return owners


@pytest.mark.parametrize("relative", GUARDED_FILES)
def test_guarded_file_has_no_comments_or_docstrings(relative):
    text = (ROOT / relative).read_text(encoding="utf-8")
    suffix = Path(relative).suffix
    if suffix == ".xml":
        parser = expat.ParserCreate()
        comments = []
        parser.CommentHandler = comments.append
        parser.Parse(text, True)
        assert comments == []
    else:
        assert _comment_lines(text) == []
        if suffix == ".py":
            assert _docstring_owners(ast.parse(text)) == []
