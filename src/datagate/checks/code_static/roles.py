"""Train / eval role inference from identifiers, dict keys, branch conditions and call arguments.

Precision first: when signals disagree or are absent the role is unknown and rules stay silent.
"""

from __future__ import annotations

import ast
import re
from enum import Enum


class Role(str, Enum):
    TRAIN = "train"
    EVAL = "eval"


TRAIN_TOKENS = {"train", "training", "trn", "aug", "augment", "augmentation", "augmentations", "fit", "tr"}
EVAL_TOKENS = {"val", "valid", "validation", "eval", "evaluation", "test", "testing", "infer", "inference",
               "predict", "prediction", "holdout", "dev", "te", "tst", "inf"}
_SPLIT = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z])(?=[A-Z])")


def tokens(name: str) -> list[str]:
    return [t.lower() for t in _SPLIT.split(name) if t]


def role_of_name(name: str | None) -> Role | None:
    if not name:
        return None
    toks = set(tokens(name))
    is_train = bool(toks & TRAIN_TOKENS)
    is_eval = bool(toks & EVAL_TOKENS)
    if is_train and not is_eval:
        return Role.TRAIN
    if is_eval and not is_train:
        return Role.EVAL
    return None


def role_of_value(value: object) -> Role | None:
    if isinstance(value, bool):
        return Role.TRAIN if value else Role.EVAL
    if isinstance(value, str):
        return role_of_name(value)
    return None


def target_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return node.slice.value
    return None


def invert(role: Role | None) -> Role | None:
    if role is None:
        return None
    return Role.EVAL if role == Role.TRAIN else Role.TRAIN


def role_of_condition(test: ast.expr) -> Role | None:
    """Role selected by the *body* of `if test:` (the else branch gets the inverse)."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return invert(role_of_condition(test.operand))
    if isinstance(test, (ast.Name, ast.Attribute)):
        name = target_name(test)
        toks = set(tokens(name or ""))
        # boolean flags: train / is_train / training / self.training / is_eval / test_mode
        if toks & TRAIN_TOKENS and not toks & EVAL_TOKENS:
            return Role.TRAIN
        if toks & EVAL_TOKENS and not toks & TRAIN_TOKENS:
            return Role.EVAL
        return None
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op, right = test.ops[0], test.comparators[0]
        consts: list[object] = []
        if isinstance(right, ast.Constant):
            consts = [right.value]
        elif isinstance(right, (ast.Tuple, ast.List, ast.Set)):
            consts = [e.value for e in right.elts if isinstance(e, ast.Constant)]
        elif isinstance(test.left, ast.Constant):
            consts = [test.left.value]
        roles = {role_of_value(c) for c in consts if isinstance(c, str)} - {None}
        if len(roles) != 1:
            return None
        role = roles.pop()
        if isinstance(op, (ast.Eq, ast.In, ast.Is)):
            return role
        if isinstance(op, (ast.NotEq, ast.NotIn, ast.IsNot)):
            return invert(role)
    return None
