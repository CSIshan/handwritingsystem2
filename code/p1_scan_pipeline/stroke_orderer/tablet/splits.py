"""
make_splits -- train/test split that never changes once made.

Rules:
  - Grouped by word TEXT (case-insensitive): the same word never lands on
    both sides, so augmented copies and re-recordings can't leak.
  - Assignment comes from a hash of (seed, text), so new words added later
    get a stable answer and old words never move.
  - The result is saved to splits.json. On the next call the saved file is
    checked: if the settings differ or an old word would move, it raises.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .loader import TabletWord


def assign_split(text: str, test_fraction: float, seed: int) -> str:
    key = f"{seed}:{text.strip().lower()}".encode("utf-8")
    bucket = int(hashlib.sha256(key).hexdigest()[:8], 16) / 0x100000000
    return "test" if bucket < test_fraction else "train"


def make_splits(
    words: list[TabletWord],
    test_fraction: float = 0.15,
    seed: int = 0,
    path=None,
) -> dict[str, str]:
    """Returns {word_id: "train" | "test"}; writes/validates `path` if given."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")

    result = {w.word_id: assign_split(w.text, test_fraction, seed) for w in words}
    if path is None:
        return result

    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("seed") != seed or saved.get("test_fraction") != test_fraction:
            raise ValueError(
                f"{path} was made with seed={saved.get('seed')}, "
                f"test_fraction={saved.get('test_fraction')}; refusing to change it"
            )
        old = saved.get("assignments", {})
        for wid, split in old.items():
            if wid in result and result[wid] != split:
                raise ValueError(f"word {wid} would move from {split} to {result[wid]}")
        merged = dict(old)
        merged.update(result)
    else:
        merged = dict(result)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"seed": seed, "test_fraction": test_fraction, "assignments": merged},
                   indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return result
