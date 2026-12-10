"""Static pipeline-code rules evaluated over extracted module facts."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from datagate.checks.code_static.analyzer import (
    ClassInfo,
    LoaderCall,
    ModuleFacts,
    Pipeline,
    TransformCall,
    literal,
)
from datagate.checks.code_static.imports import short
from datagate.checks.code_static.roles import Role, role_of_name, target_name

TV_STOCHASTIC = {
    "RandomResizedCrop", "RandomCrop", "RandomHorizontalFlip", "RandomVerticalFlip", "RandomRotation",
    "RandomAffine", "RandomPerspective", "ColorJitter", "RandomGrayscale", "RandomErasing", "RandAugment",
    "AutoAugment", "TrivialAugmentWide", "AugMix", "RandomApply", "RandomChoice", "RandomOrder", "RandomInvert",
    "RandomPosterize", "RandomSolarize", "RandomAdjustSharpness", "RandomAutocontrast", "RandomEqualize",
    "GaussianBlur", "ElasticTransform", "MixUp", "CutMix", "RandomPhotometricDistort", "RandomZoomOut",
    "RandomIoUCrop", "ScaleJitter", "RandomShortestSize", "RandomResize", "RandomChannelPermutation",
    "GaussianNoise",
}
ALB_DETERMINISTIC_AT_P1 = {"HorizontalFlip", "VerticalFlip", "Transpose", "ToGray", "InvertImg"}
ALB_STOCHASTIC = {
    "HorizontalFlip", "VerticalFlip", "RandomCrop", "RandomResizedCrop", "RandomSizedCrop", "ShiftScaleRotate",
    "Rotate", "SafeRotate", "RandomRotate90", "RandomBrightnessContrast", "ColorJitter", "HueSaturationValue",
    "GaussNoise", "GaussianBlur", "MotionBlur", "MedianBlur", "Blur", "CoarseDropout", "Cutout", "GridDropout",
    "Transpose", "Affine", "ElasticTransform", "GridDistortion", "OpticalDistortion", "CLAHE", "RandomGamma",
    "ToGray", "ChannelShuffle", "RGBShift", "Sharpen", "Emboss", "ISONoise", "ImageCompression", "Downscale",
    "Perspective", "RandomScale", "RandomShadow", "RandomFog", "RandomRain", "RandomSunFlare", "InvertImg",
    "Posterize", "Solarize", "Equalize", "RandomToneCurve", "PixelDropout", "OneOf", "SomeOf",
    "RandomSizedBBoxSafeCrop", "BBoxSafeRandomCrop", "CropAndPad", "ChannelDropout", "MultiplicativeNoise",
}
SIZE_OPS = {"Resize", "CenterCrop", "RandomResizedCrop", "RandomCrop", "RandomSizedCrop", "Crop"}
SCALING_OPS = {"ToTensor", "ConvertImageDtype"}
PREPROCESSING = {"Normalize", "ToTensor", "ToTensorV2", "Resize", "CenterCrop", "ToDtype", "ToImage",
                 "ConvertImageDtype", "PILToTensor", "LongestMaxSize", "SmallestMaxSize", "PadIfNeeded"}
POST_OUTCOME = re.compile(r"(^|_)(outcome|result|after|post|discharge|readmit|readmission|future|next|"
                          r"target_|label_|leak)($|_)|^post_|^next_|_after$", re.I)
LABEL_ENCODERS = {"LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer"}  # learn the class set only
WORKER_ARGS = ("num_workers", "workers", "n_workers", "num_worker", "j", "loader_workers")


@dataclass
class Hit:
    rule: str
    line: int
    col: int
    summary: str
    symbol: str
    details: dict[str, Any]
    severity: str | None = None


# ---- transforms ------------------------------------------------------------------------------
def _p(t: TransformCall) -> float | None:
    for kw in t.call.keywords:
        if kw.arg in ("p", "always_apply"):
            val = literal(kw.value)
            if kw.arg == "always_apply" and val is True:
                return 1.0
            if kw.arg == "p" and isinstance(val, (int, float)):
                return float(val)
    if t.name == "RandomApply" and len(t.call.args) > 1:
        val = literal(t.call.args[1])
        return float(val) if isinstance(val, (int, float)) else None
    return None


def stochastic(t: TransformCall) -> bool:
    p = _p(t)
    if p == 0.0:
        return False
    if t.lib == "albumentations":
        if t.name in ALB_DETERMINISTIC_AT_P1 and p is not None and p >= 1.0:
            return False
        return t.name in ALB_STOCHASTIC
    return t.name in TV_STOCHASTIC


def _arg(t: TransformCall, idx: int, *names: str, constants: dict[str, Any] | None = None) -> Any:
    for kw in t.call.keywords:
        if kw.arg in names:
            return literal(kw.value, constants)
    if len(t.call.args) > idx:
        return literal(t.call.args[idx], constants)
    return None


def _size_of(t: TransformCall, constants: dict[str, Any]) -> tuple[str, Any] | None:
    if t.name not in SIZE_OPS:
        return None
    if t.lib == "albumentations":
        size = _arg(t, -1, "size", constants=constants)
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return ("exact", tuple(size))
        h = _arg(t, 0, "height", constants=constants)
        w = _arg(t, 1, "width", constants=constants)
        if isinstance(h, int) and isinstance(w, int):
            return ("exact", (h, w))
        return None
    size = _arg(t, 0, "size", constants=constants)
    if isinstance(size, int):
        return ("short", size) if t.name == "Resize" else ("exact", (size, size))
    if isinstance(size, (list, tuple)) and len(size) == 1 and isinstance(size[0], int):
        return ("short", size[0]) if t.name == "Resize" else ("exact", (size[0], size[0]))
    if isinstance(size, (list, tuple)) and len(size) == 2 and all(isinstance(v, int) for v in size):
        return ("exact", tuple(size))
    return None


def final_size(p: Pipeline, constants: dict[str, Any]) -> tuple[int, int] | None:
    out: tuple[int, int] | None = None
    for t in p.transforms:
        s = _size_of(t, constants)
        if s is None:
            continue
        kind, val = s
        out = val if kind == "exact" else None
    return out


def normalize_params(p: Pipeline, constants: dict[str, Any]) -> tuple[bool, tuple[Any, Any] | None]:
    for t in p.transforms:
        if t.name == "Normalize":
            mean = _arg(t, 0, "mean", constants=constants)
            std = _arg(t, 1, "std", constants=constants)
            if isinstance(mean, (list, tuple)) and isinstance(std, (list, tuple)):
                return True, (tuple(float(v) for v in mean), tuple(float(v) for v in std))
            if isinstance(mean, (int, float)) and isinstance(std, (int, float)):
                return True, ((float(mean),), (float(std),))
            return True, None
    return False, None


def scales_to_unit(p: Pipeline) -> bool:
    for t in p.transforms:
        if t.name in SCALING_OPS:
            return True
        if t.name == "ToDtype" and any(kw.arg == "scale" and literal(kw.value) is True for kw in t.call.keywords):
            return True
    return False


def _close(a: tuple[float, ...], b: tuple[float, ...], tol: float = 1e-3) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def random_aug_in_eval(facts: ModuleFacts) -> Iterator[Hit]:
    for p in facts.pipelines:
        if p.role != Role.EVAL:
            continue
        bad = [t for t in p.transforms if stochastic(t)]
        for t in bad:
            yield Hit("RANDOM_AUG_IN_EVAL", t.line, t.col,
                      f"evaluation pipeline '{p.label}' applies random transform {t.name}",
                      f"{p.label}:{t.name}", {"pipeline": p.label, "transform": t.name, "library": t.lib})


def _full(p: Pipeline) -> bool:  # augmentation-only sub-pipelines are not compared
    return any(t.name in PREPROCESSING for t in p.transforms)


def _pipeline_diffs(tr: Pipeline, tc: dict[str, Any], ev: Pipeline, ec: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    has_t, norm_t = normalize_params(tr, tc)
    has_e, norm_e = normalize_params(ev, ec)
    if has_t != has_e:
        diffs.append(f"Normalize only in the {'training' if has_t else 'evaluation'} pipeline")
    elif norm_t and norm_e and not (_close(norm_t[0], norm_e[0]) and _close(norm_t[1], norm_e[1])):
        diffs.append(f"Normalize mean/std differ: train {list(norm_t[0])}/{list(norm_t[1])} vs "
                     f"eval {list(norm_e[0])}/{list(norm_e[1])}")
    st, se = final_size(tr, tc), final_size(ev, ec)
    if st and se and st != se:
        diffs.append(f"final input size differs: train {st[0]}x{st[1]} vs eval {se[0]}x{se[1]}")
    if tr.lib == ev.lib == "torchvision" and scales_to_unit(tr) != scales_to_unit(ev):
        diffs.append(f"[0,1] scaling (ToTensor/ToDtype(scale=True)) only in the "
                     f"{'training' if scales_to_unit(tr) else 'evaluation'} pipeline")
    return diffs


def _drift_hit(tr: Pipeline, ev: Pipeline, diffs: list[str], train_file: str | None = None) -> Hit:
    where = f"{train_file}:{tr.line}" if train_file else f"line {tr.line}"
    details: dict[str, Any] = {"train_pipeline": tr.label, "train_line": tr.line, "eval_pipeline": ev.label,
                               "differences": diffs}
    if train_file:
        details["train_file"] = train_file
    return Hit("TRAIN_EVAL_NORM_DRIFT", ev.line, ev.col,
               f"evaluation pipeline '{ev.label}' does not match training pipeline '{tr.label}' "
               f"({where}): " + "; ".join(diffs), f"{tr.label}~{ev.label}", details)


def norm_drift(facts: ModuleFacts) -> Iterator[Hit]:
    trains = [p for p in facts.pipelines if p.role == Role.TRAIN and _full(p)]
    evals = [p for p in facts.pipelines if p.role == Role.EVAL and _full(p)]
    if not trains or not evals:
        return
    for ev in evals:
        same = [t for t in trains if t.family == ev.family]
        tr = same[0] if same else (trains[0] if len(trains) == 1 else None)
        if tr is None:
            continue
        diffs = _pipeline_diffs(tr, facts.constants, ev, facts.constants)
        if diffs:
            yield _drift_hit(tr, ev, diffs)


def norm_drift_cross_file(all_facts: list[ModuleFacts]) -> dict[str, list[Hit]]:
    """Pair eval pipelines with the training pipeline of a sibling script (train.py vs eval.py).

    Only for files that have evaluation pipelines but no training pipeline, and only when the
    sibling files in the same directory define exactly one training pipeline: otherwise the
    pairing would be a guess.
    """
    out: dict[str, list[Hit]] = {}
    by_dir: dict[str, list[ModuleFacts]] = {}
    for f in all_facts:
        by_dir.setdefault(f.path.rsplit("/", 1)[0] if "/" in f.path else "", []).append(f)
    for group in by_dir.values():
        trains = [(f, p) for f in group for p in f.pipelines if p.role == Role.TRAIN and _full(p)]
        for f in group:
            evals = [p for p in f.pipelines if p.role == Role.EVAL and _full(p)]
            if not evals or any(p.role == Role.TRAIN and _full(p) for p in f.pipelines):
                continue
            others = [(g, p) for g, p in trains if g is not f]
            if len(others) != 1:
                continue
            tf, tr = others[0]
            for ev in evals:
                diffs = _pipeline_diffs(tr, tf.constants, ev, f.constants)
                if diffs:
                    out.setdefault(f.path, []).append(_drift_hit(tr, ev, diffs, train_file=tf.path))
    return out


# ---- loaders ---------------------------------------------------------------------------------
def shuffle_rules(facts: ModuleFacts) -> Iterator[Hit]:
    for ld in facts.loaders:
        if ld.role is None or ld.has_star_kwargs:
            continue
        shuffle = ld.kwargs.get("shuffle")
        shuffle_val = literal(shuffle) if shuffle is not None else False
        if shuffle is not None and not isinstance(shuffle_val, bool):
            continue  # computed (e.g. shuffle=is_train)
        sampler = "sampler" in ld.kwargs or "batch_sampler" in ld.kwargs
        if ld.role == Role.TRAIN and not shuffle_val and not sampler:
            yield Hit("EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED", ld.line, ld.col,
                      f"training DataLoader '{ld.label}' does not shuffle "
                      f"({'shuffle=False' if shuffle is not None else 'shuffle defaults to False'})",
                      ld.label, {"loader": ld.label, "role": "train"})
        elif ld.role == Role.EVAL and shuffle_val:
            yield Hit("EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED", ld.line, ld.col,
                      f"evaluation DataLoader '{ld.label}' uses shuffle=True", ld.label,
                      {"loader": ld.label, "role": "eval"})
        if ld.role == Role.EVAL and literal(ld.kwargs.get("drop_last")) is True:
            yield Hit("DROP_LAST_EVAL_DATA", ld.line, ld.col,
                      f"evaluation DataLoader '{ld.label}' uses drop_last=True", ld.label, {"loader": ld.label})


def _num_workers(ld: LoaderCall, facts: ModuleFacts) -> int | None:
    node = ld.kwargs.get("num_workers")
    if node is None:
        return None
    val = literal(node, facts.constants)
    if isinstance(val, int):
        return val
    name = target_name(node)
    if name and name in facts.arg_defaults and isinstance(facts.arg_defaults[name], int):
        return int(facts.arg_defaults[name])
    if name in WORKER_ARGS:
        for alias in WORKER_ARGS:
            v = facts.arg_defaults.get(alias)
            if isinstance(v, int):
                return v
    return None


def _dataset_class(ld: LoaderCall, facts: ModuleFacts, classes: dict[str, ClassInfo]) -> ClassInfo | None:
    ds = ld.dataset
    call: ast.Call | None = None
    if isinstance(ds, ast.Call):
        call = ds
    elif ds is not None and target_name(ds) in facts.assigned_calls:
        call = facts.assigned_calls[target_name(ds)]  # type: ignore[index]
    if call is None:
        return None
    name = short(facts.imports.call_name(call))
    return classes.get(name)


def worker_seeding(facts: ModuleFacts, classes: dict[str, ClassInfo]) -> Iterator[Hit]:
    for ld in facts.loaders:
        if ld.has_star_kwargs or "worker_init_fn" in ld.kwargs:
            continue
        workers = _num_workers(ld, facts)
        if not workers or workers <= 0:
            continue
        cls = _dataset_class(ld, facts, classes)
        if cls is None:
            continue
        copied = {a: v for a, v in cls.instance_rngs.items() if a in cls.used_attrs}
        if copied:
            attr, (line, seeded) = sorted(copied.items())[0]
            yield Hit("UNSEEDED_DATALOADER_WORKERS", ld.line, ld.col,
                      f"{cls.name}.__init__ creates RNG self.{attr} (line {line}"
                      f"{', fixed seed' if seeded else ''}) that is copied into each of the {workers} workers, "
                      "so every worker draws the same 'random' augmentations",
                      f"{cls.name}.{attr}", {"dataset_class": cls.name, "rng_attribute": attr, "rng_line": line,
                                              "num_workers": workers, "seeded": seeded}, severity="HIGH")
        elif cls.global_rng_lines:
            yield Hit("UNSEEDED_DATALOADER_WORKERS", ld.line, ld.col,
                      f"{cls.name} uses global numpy/random RNG (line {cls.global_rng_lines[0]}) in {workers} "
                      "workers without worker_init_fn; results are not reproducible (and on torch < 1.9 "
                      "workers repeat the same numpy draws)",
                      cls.name, {"dataset_class": cls.name, "rng_lines": cls.global_rng_lines[:5],
                                 "num_workers": workers})


# ---- fit before split ------------------------------------------------------------------------
def fit_before_split(facts: ModuleFacts) -> Iterator[Hit]:
    for scope, events in facts.scopes.items():
        lineage: dict[str, set[str]] = {}
        estimators: dict[str, str] = {}
        cv_vars: set[str] = set()
        fitted: list[tuple[set[str], int, int, str]] = []  # (data roots, line, col, estimator)
        reported: set[int] = set()

        def roots(name: str | None, lineage: dict[str, set[str]] = lineage) -> set[str]:
            if not name:
                return set()
            out, todo = set(), [name]
            while todo:
                n = todo.pop()
                if n in out:
                    continue
                out.add(n)
                todo.extend(lineage.get(n, ()))
            return out

        for ev in events:
            d = ev.data
            if ev.kind == "estimator":
                for v in d["vars"]:
                    estimators[v] = d["qual"]
            elif ev.kind == "cv":
                cv_vars.update(d["vars"])
            elif ev.kind in ("fit", "fit_transform", "transform"):
                est = d["est_var"]
                qual = estimators.get(est) if est else d["est_qual"]
                from_curated = qual is not None and qual.startswith(
                    ("sklearn.preprocessing", "sklearn.impute", "sklearn.feature_extraction",
                     "sklearn.decomposition", "sklearn.feature_selection", "category_encoders")) \
                    and short(qual) not in LABEL_ENCODERS
                data_roots = roots(d["data"])
                if ev.kind in ("fit", "fit_transform") and from_curated and data_roots:
                    fitted.append((data_roots, ev.line, ev.col, short(qual)))
                for t in d["targets"]:
                    if d["data"]:
                        lineage.setdefault(t, set()).add(d["data"])
                    if ev.kind == "fit_transform" and from_curated:
                        lineage.setdefault(t, set()).add(f"<fit@{ev.line}>")
            elif ev.kind == "assign":
                for t in d["targets"]:
                    if t != d["source"]:
                        lineage.setdefault(t, set()).add(d["source"])
            elif ev.kind in ("split", "cv_split"):
                if ev.kind == "cv_split" and d["cv"] not in cv_vars:
                    continue
                split_roots: set[str] = set()
                for r in d["roots"]:
                    split_roots |= roots(r)
                for data_roots, line, col, est_name in fitted:
                    if line in reported or line > ev.line:
                        continue
                    if data_roots & split_roots or f"<fit@{line}>" in split_roots:
                        reported.add(line)
                        yield Hit("FIT_BEFORE_SPLIT", line, col,
                                  f"{est_name} is fitted on data that is split later (line {ev.line}), so "
                                  "evaluation rows influence the fitted statistics",
                                  f"{scope}:{est_name}", {"estimator": est_name, "split_line": ev.line,
                                                          "scope": scope})


# ---- target leakage --------------------------------------------------------------------------
_FEATURE_VAR = re.compile(r"^(x|X)(_?\w*)?$|feature|feat|inputs?$|predictors", re.I)


def target_leak(facts: ModuleFacts, target_columns: list[str]) -> Iterator[Hit]:
    for scope, events in facts.scopes.items():
        targets: dict[str, set[str]] = {}
        popped: dict[str, set[str]] = {}
        frame_alias: dict[str, str] = {}
        selections: list[tuple[str, Any]] = []
        for ev in events:
            d = ev.data
            if ev.kind == "target_sel" and d["var"].lower() in ("y", "target", "labels", "y_all", "y_full", "label",
                                                                 "targets", "y_train"):
                targets.setdefault(d["frame"], set()).add(d["column"])
            elif ev.kind == "target_pop":
                popped.setdefault(d["frame"], set()).add(d["column"])
                targets.setdefault(d["frame"], set()).add(d["column"])
            elif ev.kind == "frame_alias":
                frame_alias[d["var"]] = d["frame"]
                if _FEATURE_VAR.search(d["var"]):
                    selections.append(("alias", ev))
            elif ev.kind in ("feature_drop", "feature_sel") and _FEATURE_VAR.search(d["var"]):
                selections.append((ev.kind, ev))

        def frame_targets(frame: str, targets: dict[str, set[str]] = targets, popped: dict[str, set[str]] = popped,
                          frame_alias: dict[str, str] = frame_alias) -> set[str]:
            out = set(targets.get(frame, set())) | set(target_columns)
            src = frame_alias.get(frame)
            if src:
                out |= targets.get(src, set())
            return out - popped.get(frame, set())

        for kind, ev in selections:
            d = ev.data
            frame = d["frame"]
            tcols = frame_targets(frame)
            if kind == "feature_drop":
                missing = sorted(tcols - set(d["dropped"]))
                if missing and targets.get(frame):
                    yield Hit("TARGET_LEAK_FEATURE_COL", ev.line, ev.col,
                              f"'{d['var']}' drops {d['dropped']} from {frame} but keeps the target "
                              f"{missing[0]!r}", f"{scope}:{d['var']}",
                              {"features": d["var"], "frame": frame, "target": missing})
            elif kind == "feature_sel":
                leaked = sorted(tcols & set(d["columns"]))
                if leaked:
                    yield Hit("TARGET_LEAK_FEATURE_COL", ev.line, ev.col,
                              f"feature selection '{d['var']}' includes the target column {leaked[0]!r}",
                              f"{scope}:{d['var']}", {"features": d["var"], "target": leaked})
                else:
                    post = [c for c in d["columns"] if POST_OUTCOME.search(c)]
                    if post:
                        yield Hit("TARGET_LEAK_FEATURE_COL", ev.line, ev.col,
                                  f"feature selection '{d['var']}' includes column(s) that look recorded after the "
                                  f"outcome: {', '.join(post)}", f"{scope}:{d['var']}:post",
                                  {"features": d["var"], "post_outcome_columns": post}, severity="WARN")
            elif kind == "alias" and targets.get(frame) and tcols:
                yield Hit("TARGET_LEAK_FEATURE_COL", ev.line, ev.col,
                          f"'{d['var']}' is the whole frame {frame}, which still contains the target "
                          f"{sorted(tcols)[0]!r}", f"{scope}:{d['var']}", {"features": d["var"], "target": sorted(tcols)})


def role_name(role: Role | None) -> str:
    return role.value if role else "unknown"


__all__ = ["Hit", "fit_before_split", "norm_drift", "random_aug_in_eval", "role_of_name", "shuffle_rules",
           "target_leak", "worker_seeding"]
