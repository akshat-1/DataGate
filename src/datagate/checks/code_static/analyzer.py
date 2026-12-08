"""Extract pipeline facts from one Python module: transform pipelines, DataLoaders, fit/split events,
feature/target selections, dataset classes and argparse defaults. Rules consume these facts."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

from datagate.checks.code_static.imports import ImportMap, library, short
from datagate.checks.code_static.roles import (
    Role,
    invert,
    role_of_condition,
    role_of_name,
    role_of_value,
    target_name,
)

COMPOSE = {"Compose", "Sequential", "OneOf"}
LOADER_NAMES = {"torch.utils.data.DataLoader", "torch.utils.data.dataloader.DataLoader", "monai.data.DataLoader"}
SPLIT_FUNCS = {"train_test_split"}
CV_SPLITTERS = {"KFold", "StratifiedKFold", "GroupKFold", "ShuffleSplit", "StratifiedShuffleSplit",
                "GroupShuffleSplit", "TimeSeriesSplit", "RepeatedKFold", "RepeatedStratifiedKFold",
                "StratifiedGroupKFold"}
CV_FUNCS = {"cross_val_score", "cross_validate", "cross_val_predict"}
FIT_MODULES = ("sklearn.preprocessing", "sklearn.impute", "sklearn.feature_extraction", "sklearn.decomposition",
               "sklearn.feature_selection", "category_encoders")


@dataclass
class TransformCall:
    name: str
    qual: str
    lib: str | None
    call: ast.Call
    line: int
    col: int


@dataclass
class Pipeline:
    transforms: list[TransformCall]
    role: Role | None
    family: str
    label: str
    line: int
    col: int
    lib: str | None
    var: str | None = None


@dataclass
class LoaderCall:
    call: ast.Call
    role: Role | None
    line: int
    col: int
    kwargs: dict[str, ast.expr]
    dataset: ast.expr | None
    label: str
    has_star_kwargs: bool


@dataclass
class Event:
    kind: str  # fit | split | assign | target | features
    line: int
    col: int
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClassInfo:
    name: str
    file: str
    global_rng_lines: list[int] = field(default_factory=list)
    instance_rngs: dict[str, tuple[int, bool]] = field(default_factory=dict)  # attr -> (line, seeded_const)
    used_attrs: set[str] = field(default_factory=set)


@dataclass
class ModuleFacts:
    path: str
    source_lines: list[str]
    imports: ImportMap
    pipelines: list[Pipeline] = field(default_factory=list)
    loaders: list[LoaderCall] = field(default_factory=list)
    scopes: dict[str, list[Event]] = field(default_factory=dict)
    classes: dict[str, ClassInfo] = field(default_factory=dict)
    constants: dict[str, Any] = field(default_factory=dict)
    arg_defaults: dict[str, Any] = field(default_factory=dict)
    assigned_calls: dict[str, ast.Call] = field(default_factory=dict)  # var -> Call it was assigned from
    split_calls: list[tuple[int, int, dict[str, Any]]] = field(default_factory=list)
    normalize_calls: list[tuple[int, int, Role | None]] = field(default_factory=list)

    def snippet(self, line: int) -> str:
        return self.source_lines[line - 1].strip()[:200] if 0 < line <= len(self.source_lines) else ""


def literal(node: ast.AST | None, constants: dict[str, Any] | None = None) -> Any:
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    if constants is not None and isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    return None


def root_name(node: ast.AST | None) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call, ast.Starred)):
        if isinstance(node, ast.Call):
            node = node.func.value if isinstance(node.func, ast.Attribute) else None
        else:
            node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


class Analyzer:
    def __init__(self, path: str, source: str, tree: ast.Module) -> None:
        self.tree = tree
        self.imports = ImportMap(tree)
        self.parents = _parents(tree)
        self.facts = ModuleFacts(path=path, source_lines=source.splitlines(), imports=self.imports)

    # ---- context helpers ---------------------------------------------------------------------
    def enclosing(self, node: ast.AST, kinds: tuple[type, ...]) -> ast.AST | None:
        cur = self.parents.get(node)
        while cur is not None and not isinstance(cur, kinds):
            cur = self.parents.get(cur)
        return cur

    def scope_key(self, node: ast.AST) -> str:
        fn = self.enclosing(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if fn is None:
            return "<module>"
        cls = self.enclosing(fn, (ast.ClassDef,))
        name = fn.name  # type: ignore[attr-defined]
        return f"{cls.name}.{name}" if isinstance(cls, ast.ClassDef) else name

    def branch_role(self, node: ast.AST) -> Role | None:
        """Role implied by enclosing if/else branches (and early-return guards in the same block)."""
        child = node
        cur = self.parents.get(node)
        while cur is not None and not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            if isinstance(cur, ast.If):
                r = role_of_condition(cur.test)
                if r is not None:
                    if child in cur.body:
                        return r
                    if child in cur.orelse:
                        return invert(r)
            if isinstance(cur, ast.IfExp):
                r = role_of_condition(cur.test)
                if r is not None:
                    return r if child is cur.body else invert(r) if child is cur.orelse else None
            child, cur = cur, self.parents.get(cur)
        # `if train: return A` ... `return B` (B is the implicit else)
        stmt = node
        while stmt is not None and not isinstance(stmt, ast.stmt):
            stmt = self.parents.get(stmt)  # type: ignore[assignment]
        body_owner = self.parents.get(stmt) if stmt is not None else None
        for block in _blocks(body_owner):
            if stmt in block:
                for prev in block[: block.index(stmt)]:
                    if isinstance(prev, ast.If) and prev.body and isinstance(prev.body[-1], (ast.Return, ast.Raise)) \
                            and not prev.orelse:
                        r = role_of_condition(prev.test)
                        if r is not None:
                            return invert(r)
        return None

    def context_role(self, node: ast.AST) -> tuple[Role | None, str, str]:
        """(role, family, label) for an expression such as a Compose(...) or DataLoader(...) call."""
        scope = self.scope_key(node)
        parent = self.parents.get(node)
        # value in a dict literal: {"train": ..., "val": ...}
        if isinstance(parent, ast.Dict) and node in parent.values:
            key = parent.keys[parent.values.index(node)]
            kval = literal(key)
            if isinstance(kval, str):
                return role_of_value(kval), f"{scope}#dict{id(parent)}", kval
        # list element inside a parent Compose: ignore (handled by the outer pipeline)
        # assignment target
        stmt = parent
        while stmt is not None and not isinstance(stmt, ast.stmt):
            stmt = self.parents.get(stmt)
        label = ""
        role: Role | None = None
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for t in targets:
                name = target_name(t)
                if name:
                    label = name
                    role = role_of_name(name)
                    if role is not None:
                        break
        if role is None:
            role = self.branch_role(node)
        if role is None and isinstance(parent, ast.keyword):
            call = self.parents.get(parent)
            if isinstance(call, ast.Call):
                role = self.call_role(call)
        fn = self.enclosing(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if role is None and fn is not None:
            role = role_of_name(fn.name)  # type: ignore[attr-defined]
            label = label or fn.name  # type: ignore[attr-defined]
        return role, scope if fn is not None else "<module>", label or scope

    def call_role(self, call: ast.Call) -> Role | None:
        """Role from a dataset/loader call: train=False, split="val", is_train=..., mode="test"."""
        for kw in call.keywords:
            if kw.arg is None:
                continue
            arg = kw.arg.lower()
            val = literal(kw.value)
            if arg in ("train", "is_train", "training") and isinstance(val, bool):
                return role_of_value(val)
            if arg in ("split", "mode", "subset", "stage", "phase") and isinstance(val, str):
                return role_of_value(val)
        stmt = call
        while stmt is not None and not isinstance(stmt, ast.stmt):
            stmt = self.parents.get(stmt)  # type: ignore[assignment]
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                r = role_of_name(target_name(t))
                if r is not None:
                    return r
        return None

    # ---- extraction --------------------------------------------------------------------------
    def run(self) -> ModuleFacts:
        self._constants_and_args()
        self._classes()
        nested: set[int] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                qual = self.imports.call_name(node)
                name = short(qual)
                if name in COMPOSE and library(qual) and id(node) not in nested:
                    self._pipeline(node, qual or name, nested)
                elif qual in LOADER_NAMES or (name == "DataLoader" and qual and "data" in qual):
                    self._loader(node)
                if name == "Normalize" and library(qual):
                    role, _, _ = self.context_role(self._outermost_pipeline_call(node))
                    self.facts.normalize_calls.append((node.lineno, node.col_offset, role))
        self._events()
        return self.facts

    def _outermost_pipeline_call(self, node: ast.AST) -> ast.AST:
        best = node
        cur = self.parents.get(node)
        while cur is not None and not isinstance(cur, ast.stmt):
            if isinstance(cur, ast.Call) and short(self.imports.call_name(cur)) in COMPOSE:
                best = cur
            cur = self.parents.get(cur)
        return best

    def _constants_and_args(self) -> None:
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                val = literal(node.value)
                if val is not None:
                    self.facts.constants[node.targets[0].id] = val
        for call in ast.walk(self.tree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument":
                flags = [literal(a) for a in call.args if isinstance(literal(a), str)]
                default = next((literal(k.value) for k in call.keywords if k.arg == "default"), None)
                dest = next((literal(k.value) for k in call.keywords if k.arg == "dest"), None)
                longs = [f for f in flags if f.startswith("--")]
                name = dest or (longs[0][2:] if longs else (flags[0].lstrip("-") if flags else None))
                if name:
                    self.facts.arg_defaults[name.replace("-", "_")] = default
            if isinstance(call, ast.Assign) and len(call.targets) == 1 and isinstance(call.value, ast.Call):
                target = target_name(call.targets[0])
                if target:
                    self.facts.assigned_calls.setdefault(target, call.value)

    def _pipeline(self, call: ast.Call, qual: str, nested: set[int]) -> None:
        items: list[ast.expr] = []
        if call.args and isinstance(call.args[0], (ast.List, ast.Tuple)):
            items = list(call.args[0].elts)
        elif short(qual) == "Sequential":
            items = list(call.args)
        for kw in call.keywords:
            if kw.arg == "transforms" and isinstance(kw.value, (ast.List, ast.Tuple)):
                items = list(kw.value.elts)
        transforms: list[TransformCall] = []

        def collect(elts: list[ast.expr]) -> None:
            for el in elts:
                if not isinstance(el, ast.Call):
                    continue
                q = self.imports.call_name(el) or ""
                n = short(q)
                if n in COMPOSE and library(q):
                    nested.add(id(el))
                    inner = el.args[0].elts if el.args and isinstance(el.args[0], (ast.List, ast.Tuple)) else []
                    collect(list(inner))
                    continue
                if n in ("RandomApply", "RandomChoice", "RandomOrder"):
                    transforms.append(TransformCall(n, q, library(q), el, el.lineno, el.col_offset))
                    inner = el.args[0].elts if el.args and isinstance(el.args[0], (ast.List, ast.Tuple)) else []
                    collect(list(inner))
                    continue
                transforms.append(TransformCall(n, q, library(q), el, el.lineno, el.col_offset))

        collect(items)
        if not transforms:
            return
        role, family, label = self.context_role(call)
        var = None
        stmt = self.parents.get(call)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            var = target_name(stmt.targets[0])
        self.facts.pipelines.append(Pipeline(transforms, role, family, label, call.lineno, call.col_offset,
                                             library(qual), var))

    def _loader(self, call: ast.Call) -> None:
        kwargs = {k.arg: k.value for k in call.keywords if k.arg}
        dataset = call.args[0] if call.args else kwargs.get("dataset")
        role, _family, label = self.context_role(call)
        if role is None and dataset is not None:
            role = role_of_name(target_name(dataset)) if not isinstance(dataset, ast.Call) else self.call_role(dataset)
            if role is None and isinstance(dataset, ast.Name) and dataset.id in self.facts.assigned_calls:
                role = self.call_role(self.facts.assigned_calls[dataset.id])
        self.facts.loaders.append(LoaderCall(call, role, call.lineno, call.col_offset, kwargs, dataset, label,
                                             any(k.arg is None for k in call.keywords)))

    def _classes(self) -> None:
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.ClassDef):
                continue
            info = ClassInfo(node.name, self.facts.path)
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self" \
                            and item.name != "__init__":
                        info.used_attrs.add(sub.attr)
                    if not isinstance(sub, ast.Call):
                        continue
                    qual = self.imports.call_name(sub) or ""
                    if item.name == "__init__":
                        parent = self.parents.get(sub)
                        if qual in ("numpy.random.default_rng", "numpy.random.RandomState", "random.Random",
                                    "numpy.random.Generator") and isinstance(parent, ast.Assign):
                            for t in parent.targets:
                                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                                    seeded = bool(sub.args) and literal(sub.args[0]) is not None
                                    info.instance_rngs[t.attr] = (sub.lineno, seeded)
                    elif (qual.startswith("numpy.random.") and short(qual) not in ("default_rng", "RandomState",
                                                                                    "Generator", "seed")) or \
                            (qual.startswith("random.") and qual.count(".") == 1 and short(qual) != "seed"):
                        info.global_rng_lines.append(sub.lineno)
            self.facts.classes[node.name] = info

    # ---- sequential events per scope (fit/split/target/features) ----------------------------
    def _events(self) -> None:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign):
                self._assign_event(node)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                self._call_event(node.value, None)
        for evs in self.facts.scopes.values():
            evs.sort(key=lambda e: (e.line, e.col))

    def _add(self, node: ast.AST, ev: Event) -> None:
        self.facts.scopes.setdefault(self.scope_key(node), []).append(ev)

    def _assign_event(self, node: ast.Assign) -> None:
        targets: list[str] = []
        for t in node.targets:
            if isinstance(t, (ast.Tuple, ast.List)):
                targets += [n for n in (target_name(e) for e in t.elts) if n]
            elif target_name(t):
                targets.append(target_name(t))  # type: ignore[arg-type]
        value = node.value
        if isinstance(value, ast.Call):
            self._call_event(value, targets)
        # data lineage: X = df.drop(...) / X = df[...] / X = df
        src = root_name(value)
        if src and targets:
            self._add(node, Event("assign", node.lineno, node.col_offset, {"targets": targets, "source": src}))
        # targets & feature selections
        if len(targets) == 1:
            self._selection_event(node, targets[0], value)

    def _selection_event(self, node: ast.Assign, target: str, value: ast.expr) -> None:
        if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name):
            key = literal(value.slice, self.facts.constants)
            frame = value.value.id
            if isinstance(key, str):
                self._add(node, Event("target_sel", node.lineno, node.col_offset,
                                      {"var": target, "frame": frame, "column": key}))
            elif isinstance(key, list) and all(isinstance(k, str) for k in key):
                self._add(node, Event("feature_sel", node.lineno, node.col_offset,
                                      {"var": target, "frame": frame, "columns": key}))
            elif isinstance(value.slice, ast.Name) and value.slice.id in self.facts.constants:
                cols = self.facts.constants[value.slice.id]
                if isinstance(cols, list):
                    self._add(node, Event("feature_sel", node.lineno, node.col_offset,
                                          {"var": target, "frame": frame, "columns": cols}))
        elif isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and target.lower() in ("y", "target",
                                                                                                         "labels", "y_all"):
            self._add(node, Event("target_sel", node.lineno, node.col_offset,
                                  {"var": target, "frame": value.value.id, "column": value.attr}))
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and isinstance(value.func.value, ast.Name):
            frame, meth = value.func.value.id, value.func.attr
            if meth == "pop" and value.args:
                col = literal(value.args[0], self.facts.constants)
                if isinstance(col, str):
                    self._add(node, Event("target_pop", node.lineno, node.col_offset,
                                          {"var": target, "frame": frame, "column": col}))
            elif meth == "drop":
                cols = None
                axis_cols = False
                for kw in value.keywords:
                    if kw.arg == "columns":
                        cols, axis_cols = literal(kw.value, self.facts.constants), True
                    elif kw.arg == "axis" and literal(kw.value) in (1, "columns"):
                        axis_cols = True
                if cols is None and value.args:
                    cols = literal(value.args[0], self.facts.constants)
                    if len(value.args) > 1 and literal(value.args[1]) in (1, "columns"):
                        axis_cols = True
                if axis_cols and cols is not None:
                    cols = [cols] if isinstance(cols, str) else list(cols) if isinstance(cols, (list, tuple)) else None
                    if cols is not None:
                        self._add(node, Event("feature_drop", node.lineno, node.col_offset,
                                              {"var": target, "frame": frame, "dropped": cols}))
        elif isinstance(value, ast.Name):
            self._add(node, Event("frame_alias", node.lineno, node.col_offset, {"var": target, "frame": value.id}))

    def _call_event(self, call: ast.Call, targets: list[str] | None) -> None:
        qual = self.imports.call_name(call) or ""
        name = short(qual)
        func = call.func
        # estimator construction
        if targets and any(qual.startswith(m) for m in FIT_MODULES):
            self._add(call, Event("estimator", call.lineno, call.col_offset, {"vars": targets, "qual": qual}))
        if targets and name in CV_SPLITTERS:
            self._add(call, Event("cv", call.lineno, call.col_offset, {"vars": targets, "qual": qual}))
        if isinstance(func, ast.Attribute) and func.attr in ("fit", "fit_transform", "transform"):
            est = func.value
            est_var = est.id if isinstance(est, ast.Name) else None
            est_qual = self.imports.call_name(est) if isinstance(est, ast.Call) else None
            data_root = root_name(call.args[0]) if call.args else None
            self._add(call, Event(func.attr, call.lineno, call.col_offset,
                                  {"est_var": est_var, "est_qual": est_qual, "data": data_root,
                                   "targets": targets or []}))
        if name in SPLIT_FUNCS or name in CV_FUNCS:
            roots = [r for r in (root_name(a) for a in call.args) if r]
            kw = {k.arg: literal(k.value) for k in call.keywords if k.arg}
            kw_present = {k.arg for k in call.keywords if k.arg}
            self._add(call, Event("split", call.lineno, call.col_offset, {"roots": roots, "func": name}))
            if name in SPLIT_FUNCS:
                self.facts.split_calls.append((call.lineno, call.col_offset, {
                    "stratify": "stratify" in kw_present and kw.get("stratify", 0) is not None,
                    "shuffle": kw.get("shuffle", True), "func": name}))
        elif isinstance(func, ast.Attribute) and func.attr == "split" and isinstance(func.value, ast.Name):
            roots = [r for r in (root_name(a) for a in call.args) if r]
            self._add(call, Event("cv_split", call.lineno, call.col_offset, {"cv": func.value.id, "roots": roots,
                                                                              "groups": "groups" in {k.arg for k in call.keywords} or len(call.args) >= 3}))


def _blocks(owner: ast.AST | None) -> list[list[ast.stmt]]:
    if owner is None:
        return []
    out = []
    for name in ("body", "orelse", "finalbody"):
        block = getattr(owner, name, None)
        if isinstance(block, list):
            out.append(block)
    return out
