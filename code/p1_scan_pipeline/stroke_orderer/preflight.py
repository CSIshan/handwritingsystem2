"""
Pre-flight: run this before recording or training.

    python run_stroke_orderer.py preflight            # CPU checks
    python run_stroke_orderer.py preflight --device mps   # also test the Apple GPU

Every check prints PASS / WARN / FAIL with what to do about it. Exit code is
non-zero if anything FAILED. A WARN never blocks work (for example the Apple
GPU being unusable only means "use the CPU", which is the default anyway).
"""
from __future__ import annotations

import importlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


def _check_python():
    v = sys.version_info
    if v < (3, 10):
        return FAIL, f"Python {v.major}.{v.minor} found; need 3.10 or newer (curve_fitter already needs it)"
    return PASS, f"Python {v.major}.{v.minor}.{v.micro}"


def _check_packages():
    missing, versions = [], []
    for name in ("numpy", "scipy", "skimage", "cv2", "torch"):
        try:
            m = importlib.import_module(name)
            versions.append(f"{name} {getattr(m, '__version__', '?')}")
        except Exception as e:                                    # noqa: BLE001
            missing.append(f"{name} ({type(e).__name__})")
    if missing:
        pip = {"skimage": "scikit-image", "cv2": "opencv-python"}
        names = " ".join(pip.get(m.split()[0], m.split()[0]) for m in missing)
        return FAIL, f"missing: {', '.join(missing)}.  Fix: pip install {names}"
    return PASS, ", ".join(versions)


def _check_curve_fitter():
    try:
        cf = importlib.import_module("p1_scan_pipeline.curve_fitter")
    except Exception as e:                                        # noqa: BLE001
        return FAIL, f"cannot import p1_scan_pipeline.curve_fitter: {type(e).__name__}: {e}. Run from your repo root."
    need = ["ZhangSuenExtractor", "prune_spurs", "_find_branch_and_endpoints", "_split_into_segments"]
    gone = [n for n in need if not hasattr(cf, n)]
    if gone:
        return FAIL, f"curve_fitter no longer has {gone}; pieces.py depends on them"
    return PASS, "curve_fitter functions found"


def _check_converter():
    import numpy as np
    from .dataset import BuildSettings, build_dataset, failure_summary
    from .synthetic import make_synthetic_words
    words = make_synthetic_words(6, seed=1)
    samples, fails = build_dataset(words, BuildSettings(n_variants=2))
    if len(samples) < 10:
        return FAIL, f"only {len(samples)}/12 synthetic samples built: {failure_summary(fails)}"
    pieces = [len(s.pieces) for s in samples]
    return PASS, f"{len(samples)}/12 synthetic samples, {int(np.mean(pieces))} pieces per word on average"


def _check_model(device: str):
    import torch
    from .beam import beam_decode
    from .dataset import BuildSettings, build_dataset
    from .features import prepare
    from .model import OrderingModel, ordering_loss
    from .synthetic import make_synthetic_words
    from .torch_data import collate_batch
    samples, _ = build_dataset(make_synthetic_words(4, seed=2), BuildSettings(n_variants=1))
    preps = [prepare(s) for s in samples]
    torch.manual_seed(0)
    model = OrderingModel().to(device)
    batch = collate_batch(preps, device)
    loss = ordering_loss(model(batch), batch["target"])
    loss.backward()
    if not torch.isfinite(loss):
        return FAIL, f"loss is not finite on {device}"
    res = beam_decode(model, preps[0], beam=3, device=device)
    if res is None:
        return FAIL, f"beam search returned nothing on {device}"
    return PASS, f"forward, backward and beam search work on {device}"


def _check_cuda():
    import torch
    if not torch.cuda.is_available():
        return WARN, "NVIDIA GPU (cuda) not available here (normal on Mac/CPU-only)"
    try:
        import numpy as np
        from .dataset import BuildSettings, build_dataset
        from .features import prepare
        from .model import OrderingModel
        from .synthetic import make_synthetic_words
        from .torch_data import collate_batch
        samples, _ = build_dataset(make_synthetic_words(4, seed=3), BuildSettings(n_variants=1))
        preps = [prepare(s) for s in samples]
        torch.manual_seed(0)
        cpu_model = OrderingModel(encoder_type="rnn").eval()
        gpu_model = OrderingModel(encoder_type="rnn").eval()
        gpu_model.load_state_dict(cpu_model.state_dict())
        gpu_model.to("cuda")
        with torch.no_grad():
            a = cpu_model(collate_batch(preps, "cpu")).numpy()
            b = gpu_model(collate_batch(preps, "cuda")).cpu().numpy()
        valid = a > -1e8
        diff = float(np.abs(a[valid] - b[valid]).max())
        gpu_name = torch.cuda.get_device_name(0)
        if diff > 1e-2:
            return WARN, f"cuda ({gpu_name}) differs from CPU by {diff:.4f}; prefer --device cpu"
        return PASS, f"cuda ({gpu_name}) matches CPU (max diff {diff:.1e})"
    except Exception as e:                                        # noqa: BLE001
        return WARN, f"cuda failed ({type(e).__name__}: {e}); use --device cpu"


def _check_mps():
    import torch
    if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return WARN, "Apple GPU (mps) not available here (normal on Windows/Linux)"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import numpy as np
        from .dataset import BuildSettings, build_dataset
        from .features import prepare
        from .model import OrderingModel
        from .synthetic import make_synthetic_words
        from .torch_data import collate_batch
        samples, _ = build_dataset(make_synthetic_words(4, seed=3), BuildSettings(n_variants=1))
        preps = [prepare(s) for s in samples]
        torch.manual_seed(0)
        cpu_model = OrderingModel().eval()
        mps_model = OrderingModel().eval()
        mps_model.load_state_dict(cpu_model.state_dict())
        mps_model.to("mps")
        with torch.no_grad():
            a = cpu_model(collate_batch(preps, "cpu")).numpy()
            b = mps_model(collate_batch(preps, "mps")).cpu().numpy()
        valid = a > -1e8
        diff = float(np.abs(a[valid] - b[valid]).max())
        if diff > 1e-2:
            return WARN, f"mps works but differs from CPU by {diff:.4f}; prefer --device cpu"
        return PASS, f"mps matches CPU (max difference {diff:.1e}); you may use --device mps"
    except Exception as e:                                        # noqa: BLE001
        return WARN, f"mps failed ({type(e).__name__}: {e}); use the CPU (default)"


def _check_spawn_workers():
    """macOS starts worker processes with 'spawn'; test that exact mode."""
    script = (
        "import multiprocessing as mp\n"
        "from p1_scan_pipeline.stroke_orderer.synthetic import make_synthetic_words\n"
        "from p1_scan_pipeline.stroke_orderer.dataset import build_dataset, BuildSettings\n"
        "if __name__ == '__main__':\n"
        "    mp.set_start_method('spawn', force=True)\n"
        "    s, f = build_dataset(make_synthetic_words(4, seed=1), BuildSettings(n_variants=1), num_workers=2)\n"
        "    print('OK', len(s), len(f))\n"
    )
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "spawn_check.py"
        path.write_text(script, encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        try:
            out = subprocess.run([sys.executable, str(path)], capture_output=True, text=True,
                                 timeout=180, env=env, cwd=os.getcwd())
        except subprocess.TimeoutExpired:
            return FAIL, "worker processes timed out; use --workers 0 (single core)"
    if out.returncode != 0 or "OK 4 0" not in out.stdout:
        return FAIL, "worker processes failed; use --workers 0. " + (out.stderr.strip().splitlines() or [""])[-1]
    return PASS, "multi-core dataset build works in spawn mode"


def _check_capture_roundtrip():
    from .capture.capture_server import CaptureState, make_handler, read_word_list, word_id_for
    from .tablet.loader import load_all
    from .tablet.validate import has_errors, validate_word
    with tempfile.TemporaryDirectory() as d:
        words = Path(d) / "w.txt"
        words.write_text("hello\nworld\n")
        state = CaptureState(read_word_list(words), Path(d) / "raw")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(path, body):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST")
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read())
        try:
            page = urllib.request.urlopen(base + "/").read()
            if b"Handwriting capture" not in page:
                return FAIL, "capture page is not served"
            post("/api/calibration", {"mm_per_px_x": 0.1, "mm_per_px_y": 0.1,
                                      "device_pixel_ratio": 2, "screen_w": 1470, "screen_h": 956})
            import math
            pts = [[i * 5.0, 30.0 * math.sin(i / 6.0), i * 16.7, 0.3] for i in range(60)]
            post("/api/word", {"word_id": word_id_for("hello"), "attempt": 1, "strokes": [pts]})
        finally:
            httpd.shutdown()
            httpd.server_close()
        loaded, issues = load_all(Path(d) / "raw")
        problems = [i.code for i in validate_word(loaded[0])] if loaded else []
        if issues or len(loaded) != 1 or has_errors(validate_word(loaded[0])):
            return FAIL, f"saved word did not load/validate: load issues={issues}, validation={problems}"
    return PASS, "capture helper saves a word that loads and validates"


def _check_disk(raw_dir: Path):
    try:
        raw_dir.mkdir(parents=True, exist_ok=True)
        probe = raw_dir / ".write_test"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
    except OSError as e:
        return FAIL, f"cannot write to {raw_dir}: {e}"
    free_gb = None
    try:
        import shutil
        free_gb = shutil.disk_usage(raw_dir).free / 1e9
    except OSError:
        pass
    if free_gb is not None and free_gb < 2:
        return WARN, f"{raw_dir} is writable but only {free_gb:.1f} GB free"
    return PASS, f"{raw_dir} is writable"


def _check_port(port: int):
    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return WARN, f"port {port} is already in use (an old capture server running?). Use --port."
    return PASS, f"port {port} is free"


def run_preflight(device: str = "cpu", raw_dir="dataset/tablet/raw", port: int = 8765, out=print) -> bool:
    checks = [
        ("python", _check_python),
        ("packages", _check_packages),
        ("curve_fitter import", _check_curve_fitter),
        ("converter on synthetic words", _check_converter),
        (f"model + beam search ({device})", lambda: _check_model(device)),
        ("nvidia gpu (cuda)", _check_cuda),
        ("apple gpu (mps)", _check_mps),
        ("multi-core build (spawn)", _check_spawn_workers),
        ("capture helper round trip", _check_capture_roundtrip),
        ("data folder writable", lambda: _check_disk(Path(raw_dir))),
        ("capture port", lambda: _check_port(port)),
    ]
    all_ok = True
    for name, fn in checks:
        t = time.time()
        try:
            status, detail = fn()
        except Exception as e:                                    # noqa: BLE001
            status, detail = FAIL, f"{type(e).__name__}: {e}"
        if status == FAIL:
            all_ok = False
        out(f"[{status}] {name:<34} {detail}  ({time.time() - t:.1f}s)")
        if name == "packages" and status == FAIL:
            out("       cannot continue until the packages are installed")
            return False
    out("\nALL REQUIRED CHECKS PASSED" if all_ok else "\nSOMETHING FAILED: fix the FAIL lines above first")
    return all_ok
