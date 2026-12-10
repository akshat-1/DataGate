"""Severity-grouped terminal summary (rich)."""

from __future__ import annotations

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from datagate.core.models import AuditReport, CoverageBadge, Severity

SEV_STYLE = {Severity.CRITICAL: "bold white on red", Severity.HIGH: "bold red", Severity.WARN: "yellow",
             Severity.INFO: "cyan"}
BADGE_STYLE = {CoverageBadge.FULL: "bold black on green", CoverageBadge.LOCAL: "bold black on green",
               CoverageBadge.BOUNDED: "bold black on yellow", CoverageBadge.LOCAL_BOUNDED: "bold black on yellow",
               CoverageBadge.METADATA: "bold white on grey37", CoverageBadge.CODE_ONLY: "bold white on grey37"}


def _size(n: int | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return str(n)


def render(report: AuditReport, console: Console | None = None, *, verbose: bool = False, top: int = 5) -> None:
    console = console or Console()
    head = Text()
    head.append(" " + report.coverage_badge.value + " ", style=BADGE_STYLE.get(report.coverage_badge, "bold"))
    head.append(f"  {report.target}\n", style="bold")
    head.append(f"provider: {report.dataset.provider}   preset: {report.preset}   fail-on: {report.fail_on.value}",
                style="dim")
    rows = [head]
    if report.remote:
        r = report.remote
        rows.append(Text(
            f"access: {r.access_mode.value}   transferred: {_size(r.bytes_transferred)}"
            f"{' of ' + _size(r.total_remote_bytes) if r.total_remote_bytes else ''}   "
            f"samples: {r.samples_scanned}   complete: {'yes' if r.is_complete_scan else 'no'}", style="dim"))
        rows.append(Text(r.coverage_note, style="italic"))
    console.print(Panel(Group(*rows), title="DataGate audit", title_align="left", border_style="blue"))

    if report.manifest is not None:
        _render_manifest(report, console)
    if report.dataset.splits:
        t = Table(title="Dataset", title_justify="left", show_edge=False, header_style="bold")
        t.add_column("split")
        t.add_column("samples", justify="right")
        t.add_column("modality")
        t.add_column("labels (top)")
        for s in report.dataset.splits:
            top_labels = sorted(s.label_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
            labels = ", ".join(f"{k}: {v}" for k, v in top_labels)
            if len(s.label_counts) > 5:
                labels += f" … ({len(s.label_counts)} classes)"
            t.add_row(s.name, str(s.samples), s.modality or "", labels or "—")
        console.print(t)
    if report.dataset.inferences:
        console.print(Text("inferred: " + "; ".join(report.dataset.inferences), style="dim"))

    if not report.findings:
        console.print(Text("\n✓ No findings.", style="bold green"))
    for sev in (Severity.CRITICAL, Severity.HIGH, Severity.WARN, Severity.INFO):
        group = [f for f in report.findings if f.severity == sev]
        if not group:
            continue
        t = Table(title=f"{sev.value} ({len(group)})", title_justify="left", title_style=SEV_STYLE[sev],
                  show_edge=False, header_style="bold", expand=True)
        t.add_column("rule", no_wrap=True)
        t.add_column("finding", ratio=3)
        t.add_column("affected", justify="right", no_wrap=True)
        t.add_column("basis", no_wrap=True)
        shown = group if verbose else group[:top]
        for f in shown:
            affected = str(f.affected_count) + (f" ({f.affected_ratio:.1%})" if f.affected_ratio else "")
            detail = Text(f.summary)
            linked = f.details.get("linked_code") if isinstance(f.details, dict) else None
            if linked:
                detail.append(f"\n  ↳ code: {', '.join(linked)}", style="cyan")
            if verbose:
                for ev in f.evidence_samples[:5]:
                    detail.append(f"\n  • {ev.sample_id}" + (f" — {ev.detail}" if ev.detail else ""), style="dim")
                detail.append(f"\n  fix: {f.recommended_fix}", style="green")
            basis = "observed" if f.confidence_basis.value == "exact_observed" else "estimated"
            t.add_row(f.rule_code, detail, affected, basis)
        if len(group) > len(shown):
            t.add_row("", Text(f"… {len(group) - len(shown)} more (use --verbose or the HTML report)", style="dim"),
                      "", "")
        console.print(t)

    counts = ", ".join(f"{v} {k.lower()}" for k, v in report.counts_by_severity.items() if v)
    status = "FAIL" if report.exit_code else "PASS"
    style = "bold red" if report.exit_code else "bold green"
    if report.coverage_badge.value == "Code Only":
        n = report.code_files_scanned
        scanned = f"{n} Python file(s) checked" if n is not None else "loaders probed"
    else:
        scanned = f"{report.dataset.total_samples} samples"
        if report.code_files_scanned is not None:
            scanned += f" + {report.code_files_scanned} Python file(s)"
    console.print(Text(f"\n{status}", style=style) + Text(
        f"  {len(report.findings)} finding(s){' (' + counts + ')' if counts else ''}; "
        f"fail-on {report.fail_on.value}; {scanned} in "
        f"{report.perf.get('total_seconds', 0):.2f}s"))


def _render_manifest(report: AuditReport, console: Console) -> None:
    m = report.manifest
    assert m is not None
    t = Table(title=f"Manifest ({len(m.files)} entries, {_size(m.total_bytes)})", title_justify="left",
              show_edge=False, header_style="bold")
    for col in ("path", "split", "format", "size", "rows"):
        t.add_column(col, justify="right" if col in ("size", "rows") else "left")
    for f in m.files[:40]:
        t.add_row(f.path, f.split or "—", f.format, _size(f.size), "" if f.rows is None else str(f.rows))
    if len(m.files) > 40:
        t.add_row(f"… {len(m.files) - 40} more", "", "", "", "")
    console.print(t)
    if m.scan_plan:
        p = m.scan_plan
        parts = [f"splits: {', '.join(m.splits) or 'unknown'}"]
        if m.total_rows is not None:
            parts.append(f"rows (from footers): {m.total_rows}")
        if p.max_samples:
            parts.append(f"bounded scan cap: {p.max_samples} samples / {p.max_download_mb or '∞'} MB")
        if p.estimated_seconds_bounded is not None:
            parts.append(f"est. bounded scan ≈ {p.estimated_seconds_bounded:.0f}s")
        if p.estimated_seconds_full is not None:
            parts.append(f"est. full stream ≈ {p.estimated_seconds_full:.0f}s")
        if p.measured_bytes_per_sec:
            parts.append(f"measured ≈ {_size(int(p.measured_bytes_per_sec))}/s")
        console.print(Text("plan: " + "; ".join(parts), style="dim"))
