from .. import query_processor

import pytest

import ast


def match(pattern, data, vars=None):
    if vars is None:
        vars = {}
    if type(pattern) is list:
        vars[pattern[0]] = data
        return 1, vars
    if type(pattern) is not tuple:
        return (pattern == data), vars
    if len(data) != len(pattern):
        return 0, vars
    for pattern, data in map(None, pattern, data):
        same, vars = match(pattern, data, vars)
        if not same:
            break
    return same, vars


def rewrite_not_in(code):
    tree = ast.parse(code)
    query_processor.RewriteChangeNotInPrescedence().visit(tree)
    return ast.dump(tree)


@pytest.mark.parametrize('code, expected', [
    # `not in` binds looser than the boolean operators
    ("a and b not in c", "(a and b) not in c"),
    ("a or b not in c", "(a or b) not in c"),
    ("(a and b) not in c", "(a and b) not in c"),
    ("a and b not in c and d", "((a and b) not in c) and d"),
    # Python drops the parentheses, so this is the same query as the first
    ("a and (b not in c)", "(a and b) not in c"),
    # a leading not-in operand is not rewritten
    ("(b not in c) and a", "(b not in c) and a"),
    # nested boolean operators are rewritten too
    ("a or b and c not in d", "a or ((b and c) not in d)"),
    ("f(a or b and c not in d)", "f(a or ((b and c) not in d))"),
    (
        "(a or b and c not in d) and e not in f",
        "((a or ((b and c) not in d)) and e) not in f"
    ),
    ("a and b or c not in d", "(a and b or c) not in d"),
    (
        "a and b not in c or d not in e",
        "((a and b) not in c or d) not in e"
    ),
])
def test_rewrite_notin_precedence(code, expected):
    assert rewrite_not_in(code) == ast.dump(ast.parse(expected))
