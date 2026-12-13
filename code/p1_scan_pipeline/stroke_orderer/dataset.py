"""
build_dataset: TabletWords -> OrderingSamples (+ a list of failures).

Slow part of the whole project is this step (skeleton + labelling per word),
so it can run on several cores and caches every word to disk. The cache is
keyed by the word's points AND all settings, so changing any setting rebuilds
automatically. Delete the cache folder any time; nothing in it is original data.

On macOS multiprocessing starts fresh processes ("spawn"), so call this from
inside `if __name__ == "__main__":` in your script.
"""
from __future__ import annotations

import hashlib
import pickle
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from p1_scan_pipeline.baseline_estimator import _densest_value

from .labeler import LabelConfig
from .pieces import SkeletonPieceExtractor
from .render import RenderConfig
from .sample import (AugmentConfig, BuildFailure, OrderingSample,
                     build_sample, estimate_baseline_default)
from .tablet.loader import TabletWord


@dataclass(frozen=True)
class BuildSettings:
    rcfg: RenderConfig = RenderConfig()
    lcfg: LabelConfig = LabelConfig()
    aug: Optional[AugmentConfig] = AugmentConfig()
    n_variants: int = 1            # 1 = clean only; 4 = clean + 3 augmented
    seed: int = 0
    prune_mm: float = 0.2
    connector_mm: float = 0.50
    spur_mm: float = 0.5
    extractor: str = "hybrid"
    baseline_group_size: int = 20       # aggregate baseline in chunks of ~20 words
    baseline_min_group_size: int = 8    # every word shares a baseline with >= 7 other words


CACHE_VERSION = "10"     # bump whenever labeling / extraction / baseline / domain-alignment changes


def _chunk_indices(n: int, group_size: int, min_group_size: int) -> list[list[int]]:
    """Split 0..n-1 into chunks of `group_size`, merging any small tail (< min_group_size)
    into the previous chunk so every word shares its baseline with at least (min_group_size - 1) others."""
    if n <= 0:
        return []
    if n <= group_size:
        return [list(range(n))]
    chunks = [list(range(i, min(i + group_size, n))) for i in range(0, n, group_size)]
    if len(chunks) >= 2 and len(chunks[-1]) < min_group_size:
        chunks[-2].extend(chunks[-1])
        chunks.pop()
    return chunks


def compute_group_baselines(
    words: list[TabletWord],
    group_size: int = 20,
    min_group_size: int = 8,
    bin_mm: float = 0.3,
) -> list[Optional[float]]:
    """Pool letter-bottom turning points across groups of ~20 tablet words (same calibration_id)
    so every word gets a stable multi-word baseline while still tracking gradual session drift."""
    by_cal: dict[str, list[int]] = {}
    for idx, w in enumerate(words):
        by_cal.setdefault(w.calibration_id, []).append(idx)

    baselines: list[Optional[float]] = [None] * len(words)
    for cal_indices in by_cal.values():
        for local_chunk in _chunk_indices(len(cal_indices), group_size, min_group_size):
            word_indices = [cal_indices[k] for k in local_chunk]
            bottoms: list[float] = []
            for wi in word_indices:
                for st in words[wi].strokes:
                    ys = st.points[:, 1]
                    for j in range(1, len(ys) - 1):
                        if ys[j] >= ys[j - 1] and ys[j] > ys[j + 1]:
                            bottoms.append(float(ys[j]))
            if len(bottoms) >= 8:
                by = _densest_value(np.asarray(bottoms, dtype=float), bin_px=bin_mm)
                for wi in word_indices:
                    baselines[wi] = float(by)
    return baselines


def _key(word: TabletWord, st: BuildSettings, baseline_y: Optional[float]) -> str:
    h = hashlib.sha1()
    h.update(CACHE_VERSION.encode())
    h.update(repr(st).encode())
    if baseline_y is not None:
        h.update(f"by={baseline_y:.4f}".encode())
    for s in word.strokes:
        h.update(np.ascontiguousarray(s.points).tobytes())
    return f"{word.word_id}_{h.hexdigest()[:16]}.pkl"


def _build_word(args):
    word, st, baseline_fn, baseline_y, cache_dir = args
    path = Path(cache_dir) / _key(word, st, baseline_y) if cache_dir else None
    if path is not None and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)

    extractor = SkeletonPieceExtractor(st.rcfg.px_per_mm, st.prune_mm, st.connector_mm, st.spur_mm,
                                       extractor=st.extractor)
    out = []
    for v in range(st.n_variants):
        rng = np.random.default_rng([st.seed, v, zlib.crc32(word.word_id.encode())])
        out.append(build_sample(word, st.rcfg, st.lcfg, extractor, baseline_fn,
                                st.aug, rng, variant=v, baseline_y_mm=baseline_y))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(out, f)
        tmp.replace(path)
    return out


def build_dataset(
    words: list[TabletWord],
    settings: BuildSettings = BuildSettings(),
    baseline_fn: Optional[Callable[[np.ndarray], float]] = None,
    cache_dir=None,
    num_workers: int = 0,
) -> tuple[list[OrderingSample], list[BuildFailure]]:
    """baseline_fn must be a top-level function (so it can be sent to worker processes)."""
    group_baselines = (
        [None] * len(words) if baseline_fn is not None
        else compute_group_baselines(words, settings.baseline_group_size, settings.baseline_min_group_size)
    )
    jobs = [(w, settings, baseline_fn, by, cache_dir) for w, by in zip(words, group_baselines)]
    if num_workers and num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            results = list(ex.map(_build_word, jobs, chunksize=4))
    else:
        results = [_build_word(j) for j in jobs]

    samples, failures = [], []
    for r in results:
        for item in r:
            (samples if isinstance(item, OrderingSample) else failures).append(item)
    return samples, failures


def failure_summary(failures: list[BuildFailure]) -> dict:
    """How many words/variants were dropped and why (always report this number)."""
    codes: dict[str, int] = {}
    for f in failures:
        for fl in f.flags:
            if fl.severity == "hard":
                codes[fl.code] = codes.get(fl.code, 0) + 1
        if not f.flags:
            codes[f.reason] = codes.get(f.reason, 0) + 1
    return {"n_failed": len(failures), "by_code": codes}
