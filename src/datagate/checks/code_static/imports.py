"""Per-module import alias map: resolves `T.Normalize` -> `torchvision.transforms.Normalize`."""

from __future__ import annotations

import ast

# Names a star import may bring in, for the libraries whose star imports we resolve.
_STAR_HINTS = {
    "torchvision.transforms": "transforms",
    "torchvision.transforms.v2": "transforms",
    "albumentations": "albumentations",
    "sklearn.preprocessing": "sklearn",
    "torch.utils.data": "torchdata",
}


class ImportMap:
    def __init__(self, tree: ast.Module) -> None:
        self.alias: dict[str, str] = {}
        self.star: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        self.alias[a.asname] = a.name
                    else:
                        top = a.name.split(".")[0]
                        self.alias.setdefault(top, top)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                for a in node.names:
                    if a.name == "*":
                        self.star.append(node.module)
                    else:
                        self.alias[a.asname or a.name] = f"{node.module}.{a.name}"

    def qualname(self, node: ast.AST) -> str | None:
        """Dotted, import-resolved name of a Name/Attribute expression (None for anything else)."""
        parts: list[str] = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if not isinstance(cur, ast.Name):
            return None
        head = cur.id
        if head in self.alias:
            head = self.alias[head]
        elif self.star and not parts:
            for mod in self.star:
                if mod in _STAR_HINTS:
                    head = f"{mod}.{head}"
                    break
        return ".".join([head, *reversed(parts)])

    def call_name(self, call: ast.Call) -> str | None:
        return self.qualname(call.func)


def short(qual: str | None) -> str:
    return qual.rsplit(".", 1)[-1] if qual else ""


def library(qual: str | None) -> str | None:
    if not qual:
        return None
    if qual.startswith("torchvision.transforms"):
        return "torchvision"
    if qual.startswith(("albumentations", "A.")):
        return "albumentations"
    if qual.startswith("monai.transforms"):
        return "monai"
    if qual.startswith("torch.nn"):
        return "torch"
    return None
