"""Turn probe statistics into findings."""

from __future__ import annotations

from typing import Any

import numpy as np

from datagate.core.findings import make_finding
from datagate.core.models import Finding, Scope, Severity

KNOWN_NORMS: list[tuple[str, list[float], list[float]]] = [
    ("ImageNet", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ("0.5/0.5", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ("CIFAR-10", [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
    ("MNIST", [0.1307], [0.3081]),
]
IGNORE_INDEX = -100.0


def _finding(rule: str, loader: str, summary: str, details: dict[str, Any], severity: Severity | None = None,
             splits: tuple[str, ...] = (), aspect: str = "", fix: str | None = None) -> Finding:
    return make_finding(rule, summary, affected_count=1, details=details, severity=severity, fix=fix,
                        scope=Scope(splits=splits or (loader,), column=f"probe:{aspect}" if aspect else "probe"))


def _import_hint(e: dict[str, Any]) -> str | None:
    """Standalone executables cannot import the user's packages (torch, ...): say so instead of a bare error."""
    from datagate._launch import FROZEN_IMPORT_HINT, is_frozen

    if is_frozen() and e.get("type") in ("ModuleNotFoundError", "ImportError"):
        return FROZEN_IMPORT_HINT
    return None


def _is_float(dtypes: list[str]) -> bool:
    return any(d.startswith(("float", "bfloat")) for d in dtypes)


def _is_int(dtypes: list[str]) -> bool:
    return bool(dtypes) and all(d.startswith(("int", "uint")) for d in dtypes)


def _token_input(s: dict[str, Any]) -> bool:
    return _is_int(s["dtypes"]) and all(len(sh) == 1 for sh in s["shapes"])


def per_loader(ld: dict[str, Any]) -> list[Finding]:
    name = ld["name"]
    out: list[Finding] = []
    if ld.get("error"):
        e = ld["error"]
        out.append(_finding("PROBE_LOADER_ERROR", name,
                            f"loader '{name}' raised {e['type']}: {e['message'][:160]}"
                            + (f" (at {e['where']})" if e.get("where") else ""),
                            {"error": e, "batches_before_error": ld["batches"]}, fix=_import_hint(e)))
    if ld["batches"] == 0 and not ld.get("error"):
        out.append(_finding("PROBE_EMPTY_LOADER", name, f"loader '{name}' yielded no batches", {}))
    inp, lab = ld["input"], ld["label"]
    bad = inp["nan"] + inp["inf"] + lab.get("nan", 0) + lab.get("inf", 0)
    if bad:
        out.append(_finding("PROBE_NAN_INF_BATCH", name,
                            f"loader '{name}' produced {inp['nan']} NaN and {inp['inf']} Inf input values"
                            + (f", {lab['nan'] + lab['inf']} NaN/Inf labels" if lab.get("nan") or lab.get("inf") else "")
                            + f" in {ld['batches']} batches",
                            {"input_nan": inp["nan"], "input_inf": inp["inf"], "label_nan": lab.get("nan", 0),
                             "label_inf": lab.get("inf", 0)}))
    if _is_float(inp["dtypes"]) and inp["min"] is not None and inp["min"] >= 0 and 2 < inp["max"] <= 255 \
            and (inp["mean"] or 0) > 1:
        out.append(_finding("PROBE_UNNORMALIZED_INPUT", name,
                            f"loader '{name}' yields float inputs in [{inp['min']:.3g}, {inp['max']:.3g}] "
                            f"(mean {inp['mean']:.3g}): pixel scaling/normalization is missing",
                            {"min": inp["min"], "max": inp["max"], "mean": inp["mean"]}))
    if "uint8" in inp["dtypes"]:
        out.append(_finding("PROBE_UINT8_INPUT", name, f"loader '{name}' yields uint8 inputs", {"dtypes": inp["dtypes"]}))
    if len(inp["shapes"]) > 1 and not _token_input(inp):
        out.append(_finding("PROBE_SHAPE_INCONSISTENT", name,
                            f"loader '{name}' yields inputs of {len(inp['shapes'])} different shapes: "
                            + ", ".join(str(tuple(s)) for s in inp["shapes"][:4]), {"shapes": inp["shapes"][:20]}))
    neg = [v for v in lab.get("negatives", []) if v != IGNORE_INDEX]
    if neg:
        out.append(_finding("PROBE_LABEL_RANGE", name, f"loader '{name}' yields negative labels {neg[:5]}",
                            {"negative_labels": neg[:20]}, severity=Severity.HIGH, aspect="negative"))
    return out


def _double_normalized(tr: dict[str, Any], ev: dict[str, Any],
                       extra: list[tuple[str, list[float], list[float]]]) -> dict[str, Any] | None:
    mt, st = tr.get("channel_mean"), tr.get("channel_std")
    me, se = ev.get("channel_mean"), ev.get("channel_std")
    if mt is None or me is None or st is None or se is None or len(mt) != len(me):
        mt, st, me, se = [tr["mean"]], [tr["std"]], [ev["mean"]], [ev["std"]]
        if None in (mt[0], st[0], me[0], se[0]):
            return None
    mt_a, st_a, me_a, se_a = (np.asarray(v, dtype=float) for v in (mt, st, me, se))
    for label, m, s in [*extra, *KNOWN_NORMS]:
        if len(m) not in (1, len(mt_a)):
            continue
        m_a, s_a = np.broadcast_to(np.asarray(m, float), mt_a.shape), np.broadcast_to(np.asarray(s, float), mt_a.shape)
        pred_m, pred_s = (mt_a - m_a) / s_a, st_a / s_a
        ok_m = np.all(np.abs(me_a - pred_m) <= 0.1 * np.abs(pred_m) + 0.1 * pred_s + 0.02)
        ok_s = np.all(np.abs(se_a / np.maximum(pred_s, 1e-9) - 1) <= 0.15)
        if ok_m and ok_s and np.any(np.abs(pred_m - mt_a) > 0.2):
            known = next((k for k, km, ks in KNOWN_NORMS if np.allclose(km, m, atol=1e-3) and np.allclose(ks, s, atol=1e-3)
                          and k != label), None)
            name = f"{known} ({label})" if known else label
            return {"matched_normalization": name, "mean": list(m), "std": list(s)}
    train_normalized = np.all(np.abs(mt_a) < 1.5) and np.all(st_a < 2.0)
    if train_normalized and np.all(se_a / np.maximum(st_a, 1e-9) > 2.5) and np.all(me_a < -1.0):
        return {"matched_normalization": "generic (std inflated >2.5x, mean strongly negative)"}
    return None


def cross_loader(train: dict[str, Any], ev: dict[str, Any],
                 extra_norms: list[tuple[str, list[float], list[float]]]) -> list[Finding]:
    out: list[Finding] = []
    tn, en = train["name"], ev["name"]
    if train.get("error") or ev.get("error") or not train["batches"] or not ev["batches"]:
        return out
    ti, ei, tl, el = train["input"], ev["input"], train["label"], ev["label"]
    splits = (tn, en)
    if ti["dtypes"] and ei["dtypes"] and ti["dtypes"] != ei["dtypes"]:
        out.append(_finding("PROBE_DTYPE_MISMATCH", en, f"input dtype {ti['dtypes']} in '{tn}' vs {ei['dtypes']} in '{en}'",
                            {"train": ti["dtypes"], "eval": ei["dtypes"], "what": "input"}, splits=splits,
                            aspect="input"))
    if tl["dtypes"] and el["dtypes"] and tl["dtypes"] != el["dtypes"]:
        sev = Severity.HIGH
        out.append(_finding("PROBE_DTYPE_MISMATCH", en, f"label dtype {tl['dtypes']} in '{tn}' vs {el['dtypes']} in '{en}'",
                            {"train": tl["dtypes"], "eval": el["dtypes"], "what": "label"}, severity=sev, splits=splits,
                            aspect="label"))
    if len(ti["shapes"]) == 1 and len(ei["shapes"]) == 1 and ti["shapes"] != ei["shapes"] and not _token_input(ti):
        out.append(_finding("PROBE_TRAIN_VAL_SHAPE_MISMATCH", en,
                            f"inputs are {tuple(ti['shapes'][0])} in '{tn}' but {tuple(ei['shapes'][0])} in '{en}'",
                            {"train": ti["shapes"][0], "eval": ei["shapes"][0]}, splits=splits))
    if _is_float(ti["dtypes"]) and _is_float(ei["dtypes"]) and ti["count"] and ei["count"]:
        dbl = _double_normalized(ti, ei, extra_norms)
        if dbl is not None:
            out.append(_finding("PROBE_DOUBLE_NORMALIZED", en,
                                f"'{en}' inputs look normalized twice relative to '{tn}' "
                                f"(mean {ei['mean']:.2f} vs {ti['mean']:.2f}, std {ei['std']:.2f} vs {ti['std']:.2f}; "
                                f"matches a second {dbl['matched_normalization']} Normalize)",
                                {**dbl, "train_mean": ti.get("channel_mean", ti["mean"]),
                                 "eval_mean": ei.get("channel_mean", ei["mean"]),
                                 "train_std": ti.get("channel_std", ti["std"]), "eval_std": ei.get("channel_std", ei["std"])},
                                splits=splits))
        else:
            drift = _range_drift(ti, ei)
            if drift:
                out.append(_finding("PROBE_TRAIN_VAL_RANGE_DRIFT", en,
                                    f"input statistics of '{en}' differ from '{tn}': " + "; ".join(drift), {
                                        "train_mean": ti.get("channel_mean", ti["mean"]),
                                        "eval_mean": ei.get("channel_mean", ei["mean"]),
                                        "train_std": ti.get("channel_std", ti["std"]),
                                        "eval_std": ei.get("channel_std", ei["std"])}, splits=splits))
    tu, eu = tl.get("unique"), el.get("unique")
    if tu and eu and _is_int(tl["dtypes"]) and _is_int(el["dtypes"]):
        lo, hi = min(tu), max(tu)
        outside = sorted(v for v in eu if (v < lo or v > hi) and v != IGNORE_INDEX)
        if outside:
            out.append(_finding("PROBE_LABEL_RANGE", en,
                                f"'{en}' labels {outside[:5]} fall outside the '{tn}' label range [{lo:g}, {hi:g}]",
                                {"outside": outside[:50], "train_range": [lo, hi]}, splits=splits))
    elif _is_float(el["dtypes"]) and _is_int(tl["dtypes"]):
        out.append(_finding("PROBE_LABEL_RANGE", en, f"'{en}' labels are float while '{tn}' labels are integers",
                            {"train": tl["dtypes"], "eval": el["dtypes"]}, severity=Severity.HIGH, splits=splits))
    return out


def _range_drift(ti: dict[str, Any], ei: dict[str, Any]) -> list[str]:
    mt, st = ti.get("channel_mean") or [ti["mean"]], ti.get("channel_std") or [ti["std"]]
    me, se = ei.get("channel_mean") or [ei["mean"]], ei.get("channel_std") or [ei["std"]]
    if len(mt) != len(me) or None in (*mt, *st, *me, *se):
        return []
    out = []
    for c, (a, sa, b, sb) in enumerate(zip(mt, st, me, se, strict=True)):
        tag = f"channel {c}" if len(mt) > 1 else "inputs"
        if sa > 1e-9 and abs(b - a) > sa:
            out.append(f"{tag} mean {b:.3g} vs {a:.3g} (> 1 train std)")
        elif sa > 1e-9 and not 0.4 <= sb / sa <= 2.5:
            out.append(f"{tag} std {sb:.3g} vs {sa:.3g}")
    return out


def determinism(ev: dict[str, Any]) -> list[Finding]:
    h1, h2 = ev.get("hashes") or [], ev.get("hashes2") or []
    if not h1 or not h2 or ev.get("error"):
        return []
    n = min(len(h1), len(h2))
    differ = sum(1 for a, b in zip(h1[:n], h2[:n], strict=True) if a != b)
    if not differ:
        return []
    return [_finding("PROBE_EVAL_NONDETERMINISTIC", ev["name"],
                     f"{differ} of the first {n} batches of '{ev['name']}' changed between two passes",
                     {"batches_compared": n, "batches_differing": differ})]


def probe_findings(result: dict[str, Any], extra_norms: list[tuple[str, list[float], list[float]]] | None = None) -> list[Finding]:
    if result.get("setup_error"):
        e = result["setup_error"]
        return [_finding("PROBE_LOADER_ERROR", "<setup>",
                         f"building the loaders failed: {e['type']}: {e['message'][:200]}"
                         + (f" (at {e['where']})" if e.get("where") else ""), {"error": e},
                         fix=_import_hint(e))]
    loaders = result.get("loaders", [])
    out: list[Finding] = []
    for ld in loaders:
        out += per_loader(ld)
    train = next((ld for ld in loaders if ld["role"] == "train"), None)
    for ld in loaders:
        if ld["role"] != "eval":
            continue
        out += determinism(ld)
        if train is not None:
            out += cross_loader(train, ld, extra_norms or [])
    return out
