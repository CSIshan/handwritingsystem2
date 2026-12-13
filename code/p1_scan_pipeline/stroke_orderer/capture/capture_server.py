"""
Local capture helper (runs on YOUR Mac only, nothing is hosted).

    python -m p1_scan_pipeline.stroke_orderer.capture.capture_server \
        --words dataset/tablet/words.txt --out dataset/tablet/raw

Then open http://localhost:8765 in Brave/Chrome at 100% zoom.

What it does:
  GET  /                serves capture_page.html
  GET  /api/state       word list (with done flags), current calibration
  POST /api/calibration saves the mm-per-pixel calibration
  POST /api/word        validates one accepted word, appends it as ONE line to
                        session_<time>.jsonl, flushes and fsyncs to disk

Safety:
  - binds to 127.0.0.1 only (not reachable from other machines)
  - every accepted word is on disk before the page moves to the next word
  - old lines are never rewritten
  - every record is checked with the same parse_record() the loader uses
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..tablet.loader import TabletFormatError, parse_record

SCHEMA_VERSION = 1
MAX_BODY_BYTES = 8 * 1024 * 1024
PAGE_PATH = Path(__file__).with_name("capture_page.html")


def word_id_for(text: str) -> str:
    """Stable id from the word itself, so reordering or editing the list never mixes up recordings."""
    return "w_" + hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:10]


def read_word_list(path) -> list[dict]:
    """One word per line; blank lines and # comments ignored; exact duplicates removed.
    Case counts: "Hello" and "hello" are different handwriting and are both kept."""
    words, seen = [], set()
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():     # -sig: ignore a BOM
        text = line.strip()
        if not text or text.startswith("#") or text in seen:
            continue
        seen.add(text)
        words.append({"id": word_id_for(text), "text": text})
    return words


class CaptureState:
    def __init__(self, words: list[dict], out_dir, calibration_path=None):
        self.words = words
        self.by_id = {w["id"]: w for w in words}
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.calibration_path = Path(calibration_path) if calibration_path \
            else self.out_dir.parent / "calibration.json"
        base_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id, n = base_id, 1
        while (self.out_dir / f"session_{self.session_id}.jsonl").exists():
            n += 1                                   # never reuse a session file
            self.session_id = f"{base_id}_{n}"
        self.session_path = self.out_dir / f"session_{self.session_id}.jsonl"
        self.lock = threading.Lock()
        self.done = self._scan_done()

    def _scan_done(self) -> set:
        done = set()
        for f in sorted(self.out_dir.glob("session_*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    done.add(json.loads(line)["word_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
        return done

    def calibration(self):
        if not self.calibration_path.exists():
            return None
        try:
            return json.loads(self.calibration_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def save_calibration(self, body: dict) -> dict:
        try:
            mm_x = float(body["mm_per_px_x"])
            mm_y = float(body["mm_per_px_y"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("mm_per_px_x and mm_per_px_y are required numbers")
        if not (0.01 < mm_x < 5 and 0.01 < mm_y < 5):
            raise ValueError(f"scale looks wrong (x={mm_x}, y={mm_y} mm per px)")
        cal = {
            "id": "cal_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"),
            "mm_per_px_x": mm_x,
            "mm_per_px_y": mm_y,
            "method": str(body.get("method", "ruler-lines")),
            "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
            "device_pixel_ratio": body.get("device_pixel_ratio"),
            "screen_w": body.get("screen_w"),
            "screen_h": body.get("screen_h"),
        }
        if body.get("comfortable_height_mm") is not None:
            try:
                comf = float(body["comfortable_height_mm"])
                target = float(body.get("target_height_mm", 8.0))
            except (TypeError, ValueError):
                raise ValueError("comfortable_height_mm and target_height_mm must be numbers")
            if not (2.0 <= comf <= 60.0 and 2.0 <= target <= 30.0):
                raise ValueError(f"size calibration out of range (comfortable={comf}, target={target} mm)")
            cal["comfortable_height_mm"] = comf
            cal["target_height_mm"] = target
            cal["size_scale"] = target / comf
        tmp = self.calibration_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cal, indent=2), encoding="utf-8")
        os.replace(tmp, self.calibration_path)          # atomic replace
        return cal

    def state(self) -> dict:
        return {
            "session_id": self.session_id,
            "words": [{"id": w["id"], "text": w["text"], "done": w["id"] in self.done}
                      for w in self.words],
            "calibration": self.calibration(),
        }

    def accept_word(self, body: dict, user_agent: str = "") -> dict:
        word_id = body.get("word_id")
        if word_id not in self.by_id:
            raise ValueError(f"unknown word_id {word_id!r}")
        cal = self.calibration()
        if cal is None:
            raise ValueError("no calibration saved yet")

        strokes = body.get("strokes")
        record = {
            "schema_version": SCHEMA_VERSION,
            "word_id": word_id,
            "text": self.by_id[word_id]["text"],
            "session_id": self.session_id,
            "captured_at": dt.datetime.now().isoformat(timespec="seconds"),
            "attempt": int(body.get("attempt", 1)),
            "device": {"name": "Wacom Intuos", "user_agent": user_agent},
            "calibration": cal,
            "strokes": strokes,
        }
        word = parse_record(record)                    # structure check, raises TabletFormatError
        if not word.strokes:
            raise ValueError("word has no strokes")

        gaps = []
        for s in word.strokes:
            if s.n_points >= 2:
                d = [g for g in (s.points[1:, 2] - s.points[:-1, 2]).tolist() if g > 0]
                gaps.extend(d)
        record["capture_stats"] = {
            "n_strokes": len(word.strokes),
            "n_points": int(sum(s.n_points for s in word.strokes)),
            "median_gap_ms": float(statistics.median(gaps)) if gaps else None,
        }

        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self.lock:
            if word_id in self.done:
                raise ValueError(f"{word_id} is already saved")
            with open(self.session_path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self.done.add(word_id)
        return {"ok": True, "saved": len(self.done), "total": len(self.words)}

    def undo_last(self) -> dict:
        """Remove the most recently saved word (current session first, else latest non-empty session)."""
        with self.lock:
            candidates = []
            if self.session_path.exists():
                candidates.append(self.session_path)
            for f in sorted(self.out_dir.glob("session_*.jsonl"), reverse=True):
                if f != self.session_path:
                    candidates.append(f)

            target_file = None
            kept_lines = None
            popped_line = None
            for f in candidates:
                raw_lines = [l for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
                if raw_lines:
                    target_file = f
                    kept_lines = raw_lines[:-1]
                    popped_line = raw_lines[-1]
                    break

            if target_file is None or popped_line is None:
                raise ValueError("no saved words to undo")

            rec = json.loads(popped_line)
            word_id = rec.get("word_id", "")
            text = rec.get("text", "")

            tmp = target_file.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                if kept_lines:
                    f.write("\n".join(kept_lines) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target_file)

            self.done = self._scan_done()
        return {
            "ok": True,
            "word_id": word_id,
            "text": text,
            "saved": len(self.done),
            "total": len(self.words),
        }


def make_handler(state: CaptureState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):          # keep the terminal quiet
            pass

        def _send(self, code: int, payload, content_type="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_BODY_BYTES:
                raise ValueError("bad request size")
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._send(200, state.state())
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            try:
                body = self._read_json()
                if self.path == "/api/calibration":
                    self._send(200, {"ok": True, "calibration": state.save_calibration(body)})
                elif self.path == "/api/word":
                    self._send(200, state.accept_word(body, self.headers.get("User-Agent", "")))
                elif self.path == "/api/undo":
                    self._send(200, state.undo_last())
                else:
                    self._send(404, {"ok": False, "error": "not found"})
            except (ValueError, TabletFormatError, json.JSONDecodeError) as e:
                self._send(400, {"ok": False, "error": str(e)})
            except Exception as e:                    # never crash the session
                self._send(500, {"ok": False, "error": f"server error: {e}"})
    return Handler


def serve(words_path, out_dir, port=8765):
    words = read_word_list(words_path)
    if not words:
        raise SystemExit(f"No words found in {words_path}")
    state = CaptureState(words, out_dir)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    except OSError as e:
        raise SystemExit(f"Cannot start on port {port}: {e}. Is an old capture server still running? "
                         f"Close it, or use --port {port + 1}.")
    print(f"{len(words)} words, {len(state.done)} already done")
    print(f"Saving to {state.session_path}")
    print(f"Open http://localhost:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


def main():
    ap = argparse.ArgumentParser(description="Local tablet capture helper")
    ap.add_argument("--words", required=True, help="text file, one word per line")
    ap.add_argument("--out", default="dataset/tablet/raw", help="folder for session_*.jsonl")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    serve(args.words, args.out, args.port)


if __name__ == "__main__":
    main()
