"""Fit a Studio prompt pair on native ACE audio states. JSON on stdin."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from particle_sliders import calibration, joint2, joint2_audio as audio
from particle_sliders.export_v2 import EXPORT_V2, RAW, export_weights, verify_receipt, write_receipt
from particle_sliders.lifecycle import SessionConfig, read_packet
from safetensors.torch import load_file, save_file

from . import CREDIT, MODEL, assets, native
from .merge import METHOD, identity, validate_receipt
from .response import BACKEND, SETTINGS, teachers


def settings(operation):
    hp = operation.get("hyperparams") or {}
    if operation.get("base_model") != MODEL or hp.get("training_formulation") != joint2.PROFILE:
        raise ValueError("ACE requires its joint2 native training recipe")
    for name, expected in {**SETTINGS, "lr": SETTINGS["learning_rate"], "rank": 16, "alpha": 8}.items():
        value = hp.get(name, expected)
        if type(value) not in (float, int) or not math.isclose(value, expected, rel_tol=1e-12):
            raise ValueError(f"ACE requires {name}={expected}")
    if hp.get("adapter_type", "particle") != "particle" or hp.get("precision", "bf16") != "bf16":
        raise ValueError("ACE requires native BF16 particle training")
    steps, seed = hp.get("steps", 1600), hp.get("seed", 7)
    if type(steps) is not int or not 1 <= steps <= 10000 or type(seed) is not int or not 0 <= seed < 2**63 - 100:
        raise ValueError("Invalid ACE step budget or training seed")
    context = (operation.get("neutral_prompt") or "").strip()
    baseline, target = (operation[key].strip() for key in ("negative_prompt", "positive_prompt"))
    if not baseline or not target or baseline == target:
        raise ValueError("Supply distinct baseline and target captions")
    pair = [f"{context} {text}".strip() for text in (baseline, target)]
    for text in pair:
        native.options({"prompt": text})
    return steps, seed, pair


def atomic_json(path, content):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(content, sort_keys=True, allow_nan=False))
    pending.replace(path)


def song_plans(directory, root, device, pair, seed):
    """Re-use the exact LM continuation on restart, including the holdout."""
    scenes = [dict(prompt=pair[0], duration_sec=4, seed=seed + i) for i in range(3)]
    key = dict(revision=assets.REVISION, scenes=scenes, pair=pair)
    path = directory / "plans.json"
    if not path.exists():
        songs = native.plan(root, device, scenes)
        atomic_json(path, dict(key=key, songs=songs))
    record = json.loads(path.read_text())
    if record["key"] != key or len(record["songs"]) != len(scenes):
        raise ValueError("Saved plans belong to another ACE fit")
    return record["songs"]


@torch.no_grad()
def tune(host, held_out):
    """Calibrate on a disjoint plan at matched solver times, without updating weights.

    A score of zero reproduces the baseline distance and one reaches the
    teacher. This is a numerical response check, not a listening judgment.
    """
    sweep = []
    for alpha in (0.125, 0.25, 0.5, 1., 2., 4.):
        gains = []
        for row in held_out:
            response = host.sample(row, scale=alpha)
            before = torch.linalg.vector_norm(row.target - row.neutral)
            after = torch.linalg.vector_norm(row.target - response)
            gain = float(1 - after / before)
            if not math.isfinite(gain):
                raise ValueError("Nonfinite ACE calibration response")
            gains.append(gain)
        sweep.append([alpha, sum(gains) / len(gains)])
    alpha, gain = max(sweep, key=lambda point: point[1])
    return calibration.calibrate(alpha, method=METHOD, gain=gain, sweep=sweep,
                                 intact=None, confirmation="not-run", metric="relative-hidden-l2-gain")


def notices():
    """Keep the license, notice and attribution with every downloadable slider."""
    texts = {name: Path(__file__).with_name(name).read_text(encoding="utf-8")
               for name in ("NOTICE", "LICENSE-ACE-MUSIC", "LICENSE-APACHE-2.0.txt")}
    return {
        **texts,
        "README.md": "Based on [ACE Music](https://acemusic.ai) v1 Flash. "
                     "This particle slider adds learned projections to the native DiT.",
    }


def export(run, raw, ready, fields):
    audio.write_slider(run, raw, MODEL)
    record = calibration.with_calibration(audio.read_record(raw), fields)
    save_file(load_file(raw), ready, metadata={
        "audio_slider": json.dumps(record, sort_keys=True), **notices(),
    })


def fit(request, root, device):
    steps, seed, pair = settings(request["operation"])
    output = Path(request["output_dir"])
    directory = output / "run"
    directory.mkdir(parents=True, exist_ok=True)
    full = directory / "training.pt"
    adapter = directory / "slider.safetensors"
    manifest = directory / "training.json"
    completed = json.loads(manifest.read_text()) if manifest.is_file() else None
    if manifest.exists() and (not isinstance(completed, dict) or not full.is_file()):
        raise ValueError("Completed ACE training requires its receipt and FULL checkpoint")
    if completed is not None and "export_v2" in completed:
        proof = verify_receipt(adapter)
        if completed["export_v2"] != proof or proof.get("training_sha256") != assets.digest(full):
            raise ValueError("Saved ACE export receipt changed")

    def progress(phase, step=0):
        # Private status for Studio's heartbeat. Only training.pt can resume a fit.
        atomic_json(directory / "progress.json", dict(phase=phase, step=step, total_steps=steps))

    progress("planning")
    songs = song_plans(directory, root, device, pair, seed)
    progress("teachers")
    dit = native.load_dit(root, device)
    panels = [teachers(dit, song, *pair) for song in songs]
    # From here the trainable projections need only the frozen DiT backbone.
    # All encoded caption and lyric tensors are already part of the rows.
    model = dit.model
    del dit
    native.release(device)
    rows = [row for panel in panels[:-1] for row in panel]
    groups = [i for i, panel in enumerate(panels[:-1]) for _ in panel]
    saved = read_packet(full) if full.is_file() else None
    # A pre-v2 FULL is tied to its original configuration and unmodified RAW.
    policy = EXPORT_V2 if saved is None else saved["manifest"]["config"]["options"].get("export_policy", RAW)
    if policy not in (EXPORT_V2, RAW):
        raise ValueError("Unknown ACE export policy")
    config = SessionConfig(
        MODEL, "studio-ace-dit-v1", device=str(device), revision=assets.REVISION,
        steps=steps, seed=seed, batch=2, formulation=joint2.PROFILE,
        pg_source_profile=audio.SOURCE, penalty_input_domain="continuous",
        base_precision="bfloat16", pair=pair, plans_sha256=assets.digest(directory / "plans.json"),
        **({"export_policy": policy} if policy == EXPORT_V2 else {}),
    )
    with BACKEND.open(config, model=model, rows=rows) as run:
        if saved is not None:
            run.restore(saved)
            del saved
        progress("fitting", run.game.completed_steps)
        for stop in sorted({(steps * i + 3) // 4 for i in range(1, 5)}):
            if run.game.completed_steps < stop:
                metrics = run.train(stop_after=stop, on_step=lambda m: progress("fitting", m["step"]))
                run.checkpoint(full)
                print(json.dumps({k: metrics[k] for k in ("step", "g_loss", "d_loss")}), file=sys.stderr)
        progress("calibrating", steps)
        if completed is not None:
            # A completed retry must return the exact file already used for serving and distillation.
            if completed["config"] != config.as_dict():
                raise ValueError("Saved ACE training configuration changed")
            identity(adapter, MODEL)
            validate_receipt({"audio_slider": json.dumps(audio.read_record(adapter))}, completed, assets.digest(adapter))
        else:
            with TemporaryDirectory(dir=directory) as temp:
                raw = Path(temp) / "raw.safetensors"
                ready = Path(temp) / adapter.name
                with export_weights(run.game, policy=policy, groups=groups) as proof:
                    fields = tune(run.game.backend, panels[-1])
                    export(run, raw, ready, fields)
                record = audio.read_record(ready)
                identity(ready, MODEL)
                body = dict(
                    model=MODEL, base=native.IDENTITY, steps=steps, weights="raw", config=config.as_dict(),
                    formulation=joint2.PROFILE, shared_formulation=run.game.signature["formulation"],
                    pg_version=record["pg_version"], pg_sources_sha256=record["pg_sources_sha256"],
                    training_hyperparams=SETTINGS, calibration=fields, adapter_sha256=assets.digest(ready),
                    final_metrics=run.last_metrics, preset=joint2.PRESET,
                    attribution=CREDIT, license_url=f"https://huggingface.co/{assets.LOCK['model']}/blob/{assets.REVISION}/LICENSE",
                )
                if policy == EXPORT_V2:
                    write_receipt(ready, dict(proof, training_sha256=assets.digest(full)))
                    body["export_v2"] = verify_receipt(ready)
                validate_receipt({"audio_slider": json.dumps(record)}, body, body["adapter_sha256"])
                ready.replace(adapter)
                if policy == EXPORT_V2:
                    Path(str(ready) + ".export-v2.json").replace(str(adapter) + ".export-v2.json")
                atomic_json(manifest, body)
        progress("exported", steps)
    return dict(adapter=str(adapter.relative_to(output)), manifest=str(manifest.relative_to(output)),
                format="particle", polarity="unipolar")


def main():
    if any(arg == "--vibe" or arg.startswith("--vibe=") for arg in sys.argv[1:]):
        from .vibe import main as train_vibe
        return train_vibe()
    parser = argparse.ArgumentParser(description=__doc__, epilog="Train one brief with ace-vibe-train --vibe TEXT --model-dir PATH --out PATH. " + CREDIT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        root, device = assets.runtime(request, probe=args.check)
        audio.check_engine()
        if args.check:
            from .sample import check
            check()
            result = dict(ready=True, training_formulation=joint2.PROFILE, particlegan=joint2.PG_VERSION)
        else:
            result = fit(request, root, device)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
