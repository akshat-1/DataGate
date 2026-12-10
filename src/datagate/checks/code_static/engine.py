"""Static pipeline linter: discover Python files, extract facts, run rules, honour suppressions."""

from __future__ import annotations

import ast
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from datagate.checks.code_static import rules as R
from datagate.checks.code_static.analyzer import Analyzer, ClassInfo, ModuleFacts
from datagate.core.findings import make_finding
from datagate.core.models import CodeLocation, Finding, Scope, Severity

EXCLUDED_DIRS = {".venv", "venv", "env", ".env", "site-packages", "build", "dist", ".git", "node_modules",
                 "__pycache__", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints"}
MAX_FILE_BYTES = 1024 * 1024
_SUPPRESS = re.compile(r"#\s*datagate:\s*ignore(?:\[([A-Z0-9_,\s]+)\])?")


@dataclass
class CodeAnalysis:
    root: str
    files: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    facts: list[ModuleFacts] = field(default_factory=list)


def discover(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix == ".py" else []
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS and not d.endswith(".egg-info")
                             and not (Path(dirpath) / d / "pyvenv.cfg").exists())  # any virtualenv
        for f in sorted(filenames):
            p = Path(dirpath) / f
            if f.endswith(".py"):
                try:
                    if p.stat().st_size <= MAX_FILE_BYTES:
                        out.append(p)
                except OSError:
                    continue
    return out


def suppressed(lines: list[str], line: int, rule: str) -> bool:
    """`# datagate: ignore[RULE]` at the end of the line, or on its own line directly above."""
    for ln in (line, line - 1):
        if 0 < ln <= len(lines):
            text = lines[ln - 1]
            if ln != line and not text.lstrip().startswith("#"):
                continue
            m = _SUPPRESS.search(text)
            if m and (m.group(1) is None or rule in {r.strip() for r in m.group(1).split(",")}):
                return True
    return False


def analyze_code(paths: list[str], *, target_columns: list[str] | None = None,
                 ignore_rules: list[str] | None = None, max_evidence: int = 20) -> CodeAnalysis:
    roots = [Path(p).expanduser() for p in paths]
    base = roots[0] if len(roots) == 1 and roots[0].is_dir() else Path.cwd()
    result = CodeAnalysis(root=str(base))
    ignore = set(ignore_rules or ())
    files: list[Path] = []
    for r in roots:
        files.extend(discover(r))
    parse_errors: list[tuple[str, int, str]] = []
    for f in files:
        rel = _rel(f, base)
        result.files.append(rel)
        try:
            source = f.read_text(encoding="utf-8-sig", errors="replace")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(source, filename=rel)
        except (SyntaxError, ValueError) as exc:
            parse_errors.append((rel, getattr(exc, "lineno", 1) or 1, str(getattr(exc, "msg", exc))))
            continue
        except OSError as exc:
            parse_errors.append((rel, 1, str(exc)))
            continue
        result.facts.append(Analyzer(rel, source, tree).run())

    classes: dict[str, ClassInfo] = {}
    dup: set[str] = set()
    for facts in result.facts:
        for name, info in facts.classes.items():
            if name in classes:
                dup.add(name)
            classes[name] = info
    for name in dup:  # ambiguous across files: be conservative
        classes.pop(name, None)

    findings: list[Finding] = []
    cross_file = R.norm_drift_cross_file(result.facts)
    for facts in result.facts:
        hits: list[R.Hit] = []
        hits += R.random_aug_in_eval(facts)
        hits += R.norm_drift(facts)
        hits += cross_file.get(facts.path, [])
        hits += R.shuffle_rules(facts)
        hits += R.worker_seeding(facts, classes)
        hits += R.fit_before_split(facts)
        hits += R.target_leak(facts, list(target_columns or ()))
        seen: set[tuple[str, int, str]] = set()
        for h in hits:
            key = (h.rule, h.line, h.symbol)
            if key in seen or h.rule in ignore or suppressed(facts.source_lines, h.line, h.rule):
                continue
            seen.add(key)
            findings.append(make_finding(
                h.rule, f"{facts.path}:{h.line}: {h.summary}", affected_count=1,
                locations=[CodeLocation(file=facts.path, line=h.line, col=h.col, snippet=facts.snippet(h.line))],
                scope=Scope(file=facts.path, column=h.symbol), details=h.details,
                severity=Severity.parse(h.severity) if h.severity else None, max_evidence=max_evidence,
            ))
    for rel, line, msg in parse_errors:
        if "CODE_PARSE_ERROR" in ignore:
            continue
        findings.append(make_finding(
            "CODE_PARSE_ERROR", f"{rel}:{line}: could not parse ({msg})", affected_count=1,
            locations=[CodeLocation(file=rel, line=line)], scope=Scope(file=rel), details={"error": msg},
        ))
    result.findings = findings
    return result


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
