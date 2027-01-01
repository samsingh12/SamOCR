"""Each name of a module is given once: a second function of the same name would quietly take the place of the first."""

import ast
from pathlib import Path

import pytest

import samocr

MODULES = sorted(Path(samocr.__file__).parent.glob("*.py"))


def given_twice(source: str) -> list[str]:
    """Functions and classes of a module (and methods of a class) that a later one of the same name replaces."""
    found = []
    for scope in [tree := ast.parse(source), *(node for node in tree.body if isinstance(node, ast.ClassDef))]:
        seen = set()
        for node in scope.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not getattr(node, "decorator_list", []):
                found += [node.name] * (node.name in seen)
                seen.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                seen |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
    return found


def test_a_name_given_twice_is_found():
    assert given_twice("def a(): pass\ndef b(): pass\ndef a(): pass") == ["a"] and given_twice("from x import a\ndef a(): pass") == ["a"]
    assert given_twice("class A:\n    def f(self): pass\n    def f(self): pass") == ["f"] and given_twice("def a(): pass\ndef b(): pass") == []


@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.stem)
def test_no_function_takes_the_place_of_another(path):
    assert given_twice(path.read_text(encoding="utf-8")) == []
