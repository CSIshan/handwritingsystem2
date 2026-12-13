"""
order_words -- put the most informative words first.

Greedy coverage: each word is worth the number of NEW things it brings:
  - letter pairs (including word start/end markers)     weight 1
  - letters that are tricky to order (t f i j k x ...)  weight 2
  - double letters (tt, ll, ...)                         weight 3
So the first ~300 words (the pilot) cover as much as possible.
Lazy greedy with a heap: scores only go down, so this is fast for 3000 words.
"""
from __future__ import annotations

import heapq

HARD_LETTERS = "tfijkxgypqdbhm"


def _items(word: str) -> dict[str, int]:
    w = word.strip().lower()
    items: dict[str, int] = {}
    padded = "^" + w + "$"
    for a, b in zip(padded, padded[1:]):
        items[f"bi:{a}{b}"] = 1
    for ch in set(w):
        if ch in HARD_LETTERS:
            items[f"hard:{ch}"] = 2
    for a, b in zip(w, w[1:]):
        if a == b:
            items[f"dbl:{a}"] = 3
    return items


def order_words(candidates: list[str]) -> list[str]:
    """Returns the same words (exact duplicates removed; case is kept), best coverage first."""
    seen = set()
    words = []
    for c in candidates:
        key = c.strip()
        if key and key not in seen:
            seen.add(key)
            words.append(key)

    items = [_items(w) for w in words]
    covered: set[str] = set()

    def score(i: int) -> int:
        return sum(wt for k, wt in items[i].items() if k not in covered)

    # heap entries: (-score, length, index)  -> best score, then shorter word
    heap = [(-score(i), len(words[i]), i) for i in range(len(words))]
    heapq.heapify(heap)

    ordered: list[str] = []
    while heap:
        neg, ln, i = heapq.heappop(heap)
        fresh = score(i)
        if fresh != -neg:                      # stale: re-insert with the true score
            heapq.heappush(heap, (-fresh, ln, i))
            continue
        ordered.append(words[i])
        covered.update(items[i].keys())
    return ordered
