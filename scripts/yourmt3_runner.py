# yourmt3_runner.py - command-line YourMT3+ transcription (audio -> MIDI).
#
# LICENSE: GPL-3.0-or-later.
# This file imports and links the YourMT3 code (https://github.com/mimbres/YourMT3,
# GPL-3.0), so it is distributed under the GNU General Public License v3.0.
# It must only be executed with the isolated YourMT3 environment
# (external/yourmt3/.venv). The main melody-gen program never imports this file;
# it only starts it as a subprocess.
#
# Usage:
#   python yourmt3_runner.py --input song.wav --output song.mid
#                            [--checkpoint "YPTF.MoE+Multi (noPS)"] [--device cuda|mps|cpu]
#
# stdout: only machine-readable lines ("PROGRESS <0..1>", "OUTPUT <path>", "NOTES <n>").
# stderr: logs / diagnostics; the last line on failure starts with "ERROR:".
# Exit codes: 0 ok, 2 bad arguments/input, 3 install/environment problem,
#             4 transcription failure.
from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

EXIT_OK = 0
EXIT_BAD_INPUT = 2
EXIT_ENV = 3
EXIT_FAIL = 4

PROJECT = "2024"
DEFAULT_CHECKPOINT = "YPTF.MoE+Multi (noPS)"
SUPPORTED_AUDIO = {".wav", ".mp3", ".flac", ".ogg"}
MAX_AUDIO_SECONDS = 60 * 60  # refuse inputs longer than 1 hour

_PTF_MOE = [
    "-tk",
    "mc13_full_plus_256",
    "-dec",
    "multi-t5",
    "-nl",
    "26",
    "-enc",
    "perceiver-tf",
    "-sqr",
    "1",
    "-ff",
    "moe",
    "-wf",
    "4",
    "-nmoe",
    "8",
    "-kmoe",
    "2",
    "-act",
    "silu",
    "-epe",
    "rope",
    "-rp",
    "1",
    "-ac",
    "spec",
    "-hop",
    "300",
    "-atc",
    "1",
]

# Same presets as app.py of the HF Space mimbres/YourMT3 (pinned revision, see setup_yourmt3.py).
# name -> (experiment id, checkpoint file, extra args)
CHECKPOINTS: dict[str, tuple[str, str, list[str]]] = {
    "YMT3+": ("notask_all_cross_v6_xk2_amp0811_gm_ext_plus_nops_b72", "model.ckpt", []),
    "YPTF+Single (noPS)": (
        "ptf_all_cross_rebal5_mirst_xk2_edr005_attend_c_full_plus_b100",
        "model.ckpt",
        ["-enc", "perceiver-tf", "-ac", "spec", "-hop", "300", "-atc", "1"],
    ),
    "YPTF+Multi (PS)": (
        "mc13_256_all_cross_v6_xk5_amp0811_edr005_attend_c_full_plus_2psn_nl26_sb_b26r_800k",
        "model.ckpt",
        [
            "-tk",
            "mc13_full_plus_256",
            "-dec",
            "multi-t5",
            "-nl",
            "26",
            "-enc",
            "perceiver-tf",
            "-ac",
            "spec",
            "-hop",
            "300",
            "-atc",
            "1",
        ],
    ),
    "YPTF.MoE+Multi (noPS)": (
        "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops",
        "last.ckpt",
        _PTF_MOE,
    ),
    "YPTF.MoE+Multi (PS)": (
        "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2",
        "model.ckpt",
        _PTF_MOE,
    ),
}


class RunnerError(Exception):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def progress(value: float) -> None:
    print(f"PROGRESS {max(0.0, min(1.0, value)):.3f}", flush=True)


def checkpoint_path(weights: Path, name: str) -> Path:
    """Checkpoint location; same layout as the HF model repo mimbres/YourMT3 (logs/2024/...)."""
    exp_id, ckpt_file, _ = CHECKPOINTS[name]
    return weights / "logs" / PROJECT / exp_id / "checkpoints" / ckpt_file


def find_weights(explicit: str | None, home: Path) -> Path:
    """Weights root: --weights-dir > $YOURMT3_WEIGHTS > <project>/models/yourmt3 > <home>/amt."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.environ.get("YOURMT3_WEIGHTS"):
        return Path(os.environ["YOURMT3_WEIGHTS"]).expanduser().resolve()
    project_models = home.parent.parent / "models" / "yourmt3"
    if project_models.is_dir():
        return project_models.resolve()
    return home / "amt"  # layout of the HF Space itself (amt/logs/2024/...)


def find_home(explicit: str | None) -> Path:
    """Locate the YourMT3 install dir (the one containing amt/src)."""
    here = Path(__file__).resolve().parent
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    elif os.environ.get("YOURMT3_HOME"):
        candidates.append(Path(os.environ["YOURMT3_HOME"]))
    else:
        candidates += [here, here.parent / "external" / "yourmt3"]
    for c in candidates:
        if (c / "amt" / "src" / "model" / "ymt3.py").is_file() and (
            c / "model_helper.py"
        ).is_file():
            return c.resolve()
    raise RunnerError(
        "YourMT3 install not found; looked in: " + ", ".join(str(c) for c in candidates), EXIT_ENV
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YourMT3+ audio-to-MIDI transcription (GPL-3.0)")
    p.add_argument("--input", required=True, help="audio file (wav/mp3/flac/ogg)")
    p.add_argument("--output", required=True, help="output .mid path")
    p.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        choices=sorted(CHECKPOINTS),
        help=f'model preset (default: "{DEFAULT_CHECKPOINT}")',
    )
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    p.add_argument("--batch-size", type=int, default=8, help="segments per batch (default 8)")
    p.add_argument(
        "--home", default=None, help="YourMT3 install dir (default: auto / $YOURMT3_HOME)"
    )
    p.add_argument(
        "--weights-dir",
        default=None,
        help="dir containing logs/2024/<exp>/checkpoints (default: <project>/models/yourmt3)",
    )
    return p.parse_args(argv)


def validate_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    inp = Path(args.input).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    if not inp.is_file():
        raise RunnerError(f"input file not found: {inp}", EXIT_BAD_INPUT)
    if inp.suffix.lower() not in SUPPORTED_AUDIO:
        raise RunnerError(
            f"unsupported audio type {inp.suffix!r}; use one of {sorted(SUPPORTED_AUDIO)}",
            EXIT_BAD_INPUT,
        )
    if inp.stat().st_size == 0:
        raise RunnerError(f"input file is empty: {inp}", EXIT_BAD_INPUT)
    if out.suffix.lower() not in {".mid", ".midi"}:
        raise RunnerError("output must end with .mid or .midi", EXIT_BAD_INPUT)
    if not 1 <= args.batch_size <= 64:
        raise RunnerError("--batch-size must be between 1 and 64", EXIT_BAD_INPUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    return inp, out


def read_audio(path: Path):
    """Decode audio with soundfile (bundled libsndfile: wav/flac/ogg/mp3) -> (mono float32, sr)."""
    import numpy as np
    import soundfile as sf

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as e:  # soundfile raises LibsndfileError / RuntimeError
        raise RunnerError(f"cannot decode audio file {path.name}: {e}", EXIT_BAD_INPUT) from e
    if data.size == 0 or sr <= 0:
        raise RunnerError(f"audio file has no samples: {path.name}", EXIT_BAD_INPUT)
    duration = data.shape[0] / sr
    if duration > MAX_AUDIO_SECONDS:
        raise RunnerError(
            f"audio too long ({duration:.0f}s > {MAX_AUDIO_SECONDS}s)", EXIT_BAD_INPUT
        )
    if not np.isfinite(data).all():
        raise RunnerError("audio contains NaN/Inf samples", EXIT_BAD_INPUT)
    return data.mean(axis=1), sr


def run(args: argparse.Namespace) -> int:
    inp, out = validate_paths(args)
    home = find_home(args.home)
    weights = find_weights(args.weights_dir, home)
    ckpt = checkpoint_path(weights, args.checkpoint)
    if not ckpt.is_file():
        raise RunnerError(f'checkpoint for "{args.checkpoint}" is not downloaded: {ckpt}', EXIT_ENV)

    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_SILENT", "true")
    sys.path.insert(0, str(home / "amt" / "src"))
    sys.path.insert(0, str(home))
    os.chdir(home)  # upstream creates/uses some paths relative to cwd

    mono, in_sr = read_audio(inp)  # validate input before the slow model load
    duration = len(mono) / in_sr

    import torch
    import torchaudio

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RunnerError("CUDA GPU not available to PyTorch (use --device cpu)", EXIT_ENV)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RunnerError("Apple GPU (MPS) not available to PyTorch (use --device cpu)", EXIT_ENV)
    device = torch.device(args.device)
    progress(0.02)

    t0 = time.perf_counter()
    exp_id, ckpt_file, extra = CHECKPOINTS[args.checkpoint]
    # precision only configures the (unused) Lightning Trainer; fp16 is invalid on CPU.
    precision = "16" if args.device == "cuda" else "32"
    model_args = [f"{exp_id}@{ckpt_file}", "-p", PROJECT, *extra, "-pr", precision]
    with contextlib.redirect_stdout(sys.stderr):  # keep stdout for PROGRESS lines
        import config.config as ymt3_config  # YourMT3 code (GPL-3.0)
        import model_helper  # YourMT3 Space helper (GPL-3.0 code)

        # upstream looks for <save_dir>/<project>/<exp>/checkpoints/<file>; point it at our weights
        ymt3_config.shared_cfg["WANDB"]["save_dir"] = str(weights / "logs")
        from utils.audio import slice_padded_array
        from utils.event2note import merge_zipped_note_events_and_ties_to_notes
        from utils.note2event import mix_notes
        from utils.utils import write_model_output_as_midi

        model = model_helper.load_model_checkpoint(args=model_args, device="cpu")
        model.to(device)
    t_load = time.perf_counter() - t0
    log(f"model loaded in {t_load:.1f}s on {device}")
    progress(0.15)

    sr = model.audio_cfg["sample_rate"]
    seg_len = model.audio_cfg["input_frames"]
    audio = torch.from_numpy(mono).unsqueeze(0)  # (1, n)
    if in_sr != sr:
        audio = torchaudio.functional.resample(audio, in_sr, sr)
    segments = slice_padded_array(audio.numpy(), seg_len, seg_len)
    segments = torch.from_numpy(segments.astype("float32")).to(device).unsqueeze(1)  # (n, 1, seg)
    n_items = segments.shape[0]
    log(f"audio {duration:.1f}s -> {n_items} segments")
    progress(0.2)

    t1 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pred_token_arr = []
    bsz = args.batch_size
    with torch.inference_mode():
        for i in range(0, n_items, bsz):
            preds, _ = model.inference_file(bsz=bsz, audio_segments=segments[i : i + bsz])
            pred_token_arr.extend(preds)
            progress(0.2 + 0.7 * min(i + bsz, n_items) / n_items)
    t_inf = time.perf_counter() - t1
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2**20
        log(f"inference {t_inf:.2f}s, peak CUDA memory allocated {peak:.0f} MiB")
    else:
        log(f"inference {t_inf:.2f}s")

    # Post-processing (same as model_helper.transcribe in the Space)
    start_secs = [seg_len * i / sr for i in range(n_items)]
    notes_per_channel = []
    for ch in range(model.task_manager.num_decoding_channels):
        arr_ch = [arr[:, ch, :] for arr in pred_token_arr]
        zipped, _, _ = model.task_manager.detokenize_list_batches(
            arr_ch, start_secs, return_events=True
        )
        notes_ch, _ = merge_zipped_note_events_and_ties_to_notes(zipped)
        notes_per_channel.append(notes_ch)
    notes = mix_notes(notes_per_channel)

    with tempfile.TemporaryDirectory(prefix="yourmt3_") as tmp:
        with contextlib.redirect_stdout(sys.stderr):
            write_model_output_as_midi(notes, tmp, "out", model.midi_output_inverse_vocab)
        produced = Path(tmp) / "model_output" / "out.mid"
        if not produced.is_file() or produced.stat().st_size == 0:
            raise RunnerError("model produced no MIDI file", EXIT_FAIL)
        shutil.copyfile(produced, out)
    progress(1.0)
    print(f"NOTES {len(notes)}", flush=True)
    print(f"OUTPUT {out}", flush=True)
    log(f"done: {len(notes)} notes -> {out} (load {t_load:.1f}s, inference {t_inf:.1f}s)")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except RunnerError as e:
        log(f"ERROR: {e}")
        return e.code
    except Exception as e:  # noqa: BLE001 - top-level boundary: log traceback, report one line
        traceback.print_exc(file=sys.stderr)
        msg = str(e).splitlines()[0] if str(e) else ""
        if "out of memory" in str(e).lower():
            log(
                f"ERROR: GPU out of memory ({type(e).__name__}); try --batch-size 1 or --device cpu"
            )
        else:
            log(f"ERROR: transcription failed: {type(e).__name__}: {msg}")
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
