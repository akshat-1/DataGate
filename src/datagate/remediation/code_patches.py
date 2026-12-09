"""Deterministic patch templates for static pipeline findings, emitted as one unified diff (never applied).

Edits are conservative and anchored at the finding's AST position: keyword flips inside the flagged DataLoader call,
an explicit `worker_init_fn`, deterministic eval transforms, copying the training Normalize literals, and TODO
comments where the right change needs a human (fit-before-split, target columns). Anything that cannot be patched
safely is listed instead.
"""

from __future__ import annotations

import ast
import difflib
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from datagate.core.models import Category, Finding

_CALL_NAME = re.compile(r"[\w.]*\w")


class _File:
    def __init__(self, text: str) -> None:
        self.text = text
        self.lines = text.splitlines(keepends=True)
        self.inserts: dict[int, list[str]] = defaultdict(list)  # 0-based line index -> lines inserted above
        self.wants_helper = False
        self.rng_attrs: set[str] = set()  # dataset RNG attributes seeded with a constant in __init__

    # -- spans -----------------------------------------------------------------------------------
    def call_span(self, line: int, col: int = 0) -> tuple[int, int, int, int] | None:
        """(start line, start col of '(', end line, end col of ')') for the call at line/col (1-based line)."""
        i = line - 1
        if not 0 <= i < len(self.lines):
            return None
        j = self.lines[i].find("(", col)
        if j < 0:
            return None
        depth = 0
        quote: str | None = None
        for li in range(i, min(len(self.lines), i + 60)):
            text = self.lines[li]
            start = j if li == i else 0
            k = start
            while k < len(text):
                ch = text[k]
                if quote:
                    if ch == "\\":
                        k += 2
                        continue
                    if ch == quote:
                        quote = None
                elif ch in "'\"":
                    quote = ch
                elif ch == "#":
                    break
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        return i, j, li, k
                k += 1
        return None

    def span_text(self, span: tuple[int, int, int, int]) -> str:
        i, j, li, k = span
        if i == li:
            return self.lines[i][j:k + 1]
        return self.lines[i][j:] + "".join(self.lines[i + 1:li]) + self.lines[li][:k + 1]

    def set_span_text(self, span: tuple[int, int, int, int], new: str) -> None:
        i, j, li, k = span
        head, tail = self.lines[i][:j], self.lines[li][k + 1:]
        replaced = (head + new + tail).splitlines(keepends=True)
        if len(replaced) != li - i + 1:
            raise ValueError("edit changed the number of lines")
        self.lines[i:li + 1] = replaced

    def sub_in_call(self, line: int, col: int, pattern: str, repl: str) -> bool:
        span = self.call_span(line, col)
        if span is None:
            return False
        text = self.span_text(span)
        new, n = re.subn(pattern, repl, text)
        if n == 0:
            return False
        self.set_span_text(span, new)
        return True

    def add_kwarg(self, line: int, col: int, kwarg: str) -> bool:
        span = self.call_span(line, col)
        if span is None:
            return False
        body = self.span_text(span)[1:-1]
        if not body.strip():
            body = kwarg
        else:  # append after the last argument (keywords must follow positionals); keep the line count
            end = len(body.rstrip())
            if body[end - 1] == ",":
                body = f"{body[:end]} {kwarg},{body[end:]}"
            else:
                body = f"{body[:end]}, {kwarg}{body[end:]}"
        self.set_span_text(span, f"({body})")
        return True

    def comment_above(self, line: int, text: str) -> None:
        src = self.lines[line - 1] if 0 < line <= len(self.lines) else ""
        indent = src[: len(src) - len(src.lstrip())]
        self.inserts[line - 1].append(f"{indent}# {text}\n")

    def render(self) -> str:
        out: list[str] = []
        for idx, ln in enumerate(self.lines):
            out.extend(self.inserts.get(idx, []))
            out.append(ln)
        text = "".join(out)
        if self.wants_helper:
            text = _insert_after_imports(text, _seed_helper(sorted(self.rng_attrs)))
        return text


def _insert_after_imports(text: str, block: str) -> str:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    end = 0
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            end = node.end_lineno or node.lineno
        elif isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) and end == 0:
            end = node.end_lineno or node.lineno  # module docstring
        else:
            break
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return "".join(lines[:end]) + "\n\n" + block + "\n\n\n" + "".join(lines[end:]).lstrip("\n")


def _seed_helper(rng_attributes: list[str]) -> str:
    body = [
        "def seed_worker(worker_id):  # added by `datagate fix`: distinct, reproducible RNG streams per worker",
        "    import random",
        "",
        "    import numpy as np",
        "    import torch",
        "",
        "    seed = torch.initial_seed() % 2**32",
        "    np.random.seed(seed)",
        "    random.seed(seed)",
    ]
    if rng_attributes:  # RNGs built with a constant seed in __init__ are copied into every worker: re-seed them
        body += [
            "    info = torch.utils.data.get_worker_info()",
            f"    for name in {tuple(rng_attributes)!r}:",
            "        rng = getattr(info.dataset, name, None) if info is not None else None",
            "        if isinstance(rng, np.random.Generator):",
            "            setattr(info.dataset, name, np.random.default_rng(seed))",
            "        elif rng is not None:",
            "            setattr(info.dataset, name, type(rng)(seed))",
        ]
    return "\n".join(body)


# ---- per-rule handlers -------------------------------------------------------------------------
def _loc(f: Finding) -> tuple[int, int]:
    loc = f.locations[0]
    return loc.line, loc.col


def _drop_last(fh: _File, f: Finding) -> bool:
    line, col = _loc(f)
    return fh.sub_in_call(line, col, r"\bdrop_last\s*=\s*True\b", "drop_last=False")


def _shuffle(fh: _File, f: Finding) -> bool:
    line, col = _loc(f)
    if f.details.get("role") == "eval":
        return fh.sub_in_call(line, col, r"\bshuffle\s*=\s*True\b", "shuffle=False")
    if fh.sub_in_call(line, col, r"\bshuffle\s*=\s*False\b", "shuffle=True"):
        return True
    span = fh.call_span(line, col)
    if span is None or re.search(r"\b(shuffle|sampler|batch_sampler)\s*=", fh.span_text(span)):
        return False
    return fh.add_kwarg(line, col, "shuffle=True")


def _workers(fh: _File, f: Finding) -> bool:
    line, col = _loc(f)
    span = fh.call_span(line, col)
    if span is None or "worker_init_fn" in fh.span_text(span):
        return False
    if not fh.add_kwarg(line, col, "worker_init_fn=seed_worker"):
        return False
    if "def seed_worker" not in fh.text:
        fh.wants_helper = True
        if f.details.get("rng_attribute"):
            fh.rng_attrs.add(str(f.details["rng_attribute"]))
    return True


_DETERMINISTIC = {
    ("torchvision", "RandomResizedCrop"): lambda p, a: f"{p}Resize({a}), {p}CenterCrop({a})",
    ("torchvision", "RandomCrop"): lambda p, a: f"{p}CenterCrop({a})",
    ("albumentations", "RandomResizedCrop"): lambda p, a: f"{p}Resize({a})",
    ("albumentations", "RandomCrop"): lambda p, a: f"{p}CenterCrop({a})",
}


def _random_aug(fh: _File, f: Finding) -> bool:
    line, col = _loc(f)
    name, lib = str(f.details.get("transform", "")), str(f.details.get("library", "torchvision"))
    span = fh.call_span(line, col)
    if span is None or span[0] != span[2]:
        return False  # multi-line transform calls are left to a human
    i, j, _, k = span
    text = fh.lines[i]
    m = None
    for cand in _CALL_NAME.finditer(text[:j]):
        if cand.end() == j:
            m = cand
    if m is None or not m.group(0).endswith(name):
        return False
    prefix = m.group(0)[: -len(name)]
    args = text[j + 1:k]
    build = _DETERMINISTIC.get((lib, name))
    if build is not None:
        first = re.sub(r"^\s*size\s*=\s*", "", args.split(",")[0] if lib == "torchvision" else args).strip()
        if not first:
            return False
        fh.lines[i] = text[: m.start()] + build(prefix, first) + text[k + 1:]
        return True
    call = text[m.start(): k + 1]
    stripped = text.strip()
    if stripped in (call, call + ","):
        indent = text[: len(text) - len(text.lstrip())]
        fh.lines[i] = f"{indent}# {stripped}  # removed by `datagate fix`: random augmentation in evaluation\n"
        return True
    for pat in (re.escape(call) + r"\s*,\s*", r",\s*" + re.escape(call)):
        new, n = re.subn(pat, "", text, count=1)
        if n:
            fh.lines[i] = new
            return True
    return False


def _normalize_args(fh: _File, start_line: int) -> tuple[int, tuple[int, int, int, int]] | None:
    for li in range(start_line - 1, min(len(fh.lines), start_line + 40)):
        pos = fh.lines[li].find("Normalize(")
        if pos >= 0:
            span = fh.call_span(li + 1, pos)
            if span is not None and span[0] == span[2]:
                return li, span
            return None
    return None


def _norm_drift(fh: _File, f: Finding) -> bool:
    diffs = [str(d) for d in f.details.get("differences", [])]
    line, _ = _loc(f)
    if any(d.startswith("Normalize mean/std differ") for d in diffs):
        train_line = int(f.details.get("train_line") or 0)
        tr = _normalize_args(fh, train_line) if train_line else None
        ev = _normalize_args(fh, line)
        if tr and ev and tr[0] != ev[0]:
            fh.set_span_text(ev[1], fh.span_text(tr[1]))
            rest = [d for d in diffs if not d.startswith("Normalize mean/std differ")]
            if rest:
                fh.comment_above(line, "TODO(datagate fix): TRAIN_EVAL_NORM_DRIFT — also align: " + "; ".join(rest))
            return True
    fh.comment_above(line, "TODO(datagate fix): TRAIN_EVAL_NORM_DRIFT — make evaluation preprocessing match "
                           "training: " + "; ".join(diffs))
    return True


def _fit_before_split(fh: _File, f: Finding) -> bool:
    line, _ = _loc(f)
    est = f.details.get("estimator", "this transformer")
    split_line = f.details.get("split_line")
    where = f" (line {split_line})" if split_line else ""
    fh.comment_above(line, f"TODO(datagate fix): FIT_BEFORE_SPLIT — fit {est} on the training split only, after "
                           f"the split{where}, then transform validation/test with it")
    return True


def _target_leak(fh: _File, f: Finding) -> bool:
    line, _ = _loc(f)
    cols = f.details.get("target") or f.details.get("post_outcome_columns") or []
    fh.comment_above(line, f"TODO(datagate fix): TARGET_LEAK_FEATURE_COL — remove {cols} from the feature "
                           "columns")
    return True


HANDLERS: dict[str, Callable[[_File, Finding], bool]] = {
    "DROP_LAST_EVAL_DATA": _drop_last,
    "EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED": _shuffle,
    "UNSEEDED_DATALOADER_WORKERS": _workers,
    "RANDOM_AUG_IN_EVAL": _random_aug,
    "TRAIN_EVAL_NORM_DRIFT": _norm_drift,
    "FIT_BEFORE_SPLIT": _fit_before_split,
    "TARGET_LEAK_FEATURE_COL": _target_leak,
}


def build_code_diff(findings: list[Finding], code_root: Path) -> tuple[str, list[str]]:
    """Unified diff (paths relative to `code_root`, `a/` `b/` prefixes) and notes for findings left unpatched."""
    by_file: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        if f.category == Category.PIPELINE_CODE and f.locations and f.rule_code in HANDLERS:
            by_file[f.locations[0].file].append(f)
    chunks: list[str] = []
    skipped: list[str] = []
    for rel, items in sorted(by_file.items()):
        path = Path(rel) if Path(rel).is_absolute() else code_root / rel
        try:
            original = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            skipped.extend(f"{rel}:{f.locations[0].line} {f.rule_code}: file not readable" for f in items)
            continue
        fh = _File(original)
        # keyword/line edits first (bottom-up), comment insertions are applied at render time
        for f in sorted(items, key=lambda x: (-x.locations[0].line, x.rule_code)):
            try:
                ok = HANDLERS[f.rule_code](fh, f)
            except ValueError:
                ok = False
            if not ok:
                skipped.append(f"{rel}:{f.locations[0].line} {f.rule_code}: no safe automatic patch")
        new = fh.render()
        if new != original:
            shown = Path(rel).as_posix().lstrip("/")
            chunks.append("".join(difflib.unified_diff(original.splitlines(keepends=True),
                                                       new.splitlines(keepends=True),
                                                       f"a/{shown}", f"b/{shown}")))
    return "".join(chunks), skipped
