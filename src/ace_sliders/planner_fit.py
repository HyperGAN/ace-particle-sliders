"""Durable ACE planner training within the native music selection and replay workflow."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe.music_native import NativeMusicHost, check_native_sampler, verify_checkpoint
from particle_sliders_vibe.music_workflow import pin, ref_file

from . import MODEL, assets, native, planner, planner_targets, planner_training


def save_step(directory, fit, profile):
    step = fit.step
    parent = directory / "fit"
    folder = parent / f"{step:05d}"
    with TemporaryDirectory(dir=parent, prefix=".update-") as tmp:
        staging = Path(tmp)
        raw = staging / "adapter.safetensors"
        full = staging / "training.pt"
        planner.write_raw(raw, fit.net, step, profile["config_sha256"])
        torch.save(
            dict(
                network=fit.net.state_dict(),
                optimizer=fit.optimizer.state_dict(),
                rng=fit.rng.get_state(),
                step=step,
                training=profile,
            ),
            full,
        )

        def ref(path):
            return dict(pin(directory, path), path=str((folder / path.name).relative_to(directory)))

        write_json(staging / "receipt.json", dict(step=step, raw=ref(raw), full=ref(full), training=profile))
        staging.rename(folder)


def checkpoint(directory, step, profile):
    entry = verify_checkpoint(directory, step, profile)
    if (
        entry["raw"]["path"] != f"fit/{step:05d}/adapter.safetensors"
        or entry["full"]["path"] != f"fit/{step:05d}/training.pt"
    ):
        raise ValueError("Unexpected ACE planner checkpoint path")
    return entry


def restore(directory, fit, entry):
    saved = torch.load(ref_file(directory, entry["full"]), weights_only=True, map_location="cpu")
    if saved["step"] != entry["step"] or saved["training"] != entry["training"]:
        raise ValueError("ACE planner checkpoint differs from its receipt")
    fit.net.load_state_dict(saved["network"], strict=True)
    fit.optimizer.load_state_dict(saved["optimizer"])
    fit.rng.set_state(saved["rng"])
    fit.step = saved["step"]


def train(directory, options, rows, steps, seed, progress):
    parent = directory / "fit"
    parent.mkdir(exist_ok=True)
    config = parent / "config.json"
    stops = sorted({(steps * i + 3) // 4 for i in range(1, 5)})
    existing = [n for n in stops if (parent / f"{n:05d}").exists()]
    if existing != stops[: len(existing)]:
        raise ValueError("Missing a previously committed ACE planner checkpoint")
    expected = dict(
        formulation=planner.FORMULATION,
        base=planner.IDENTITY,
        recipe=planner.RECIPE,
        steps=steps,
        seed=seed,
        inputs_sha256=file_digest(directory / "fit-inputs.json"),
        rows_sha256=digest(rows),
    )
    if not existing and not config.exists():
        write_json(config, expected)
    if read_json(config) != expected:
        raise ValueError("ACE planner fit configuration changed")
    profile = dict(formulation=planner.FORMULATION, config_sha256=file_digest(config))
    if existing:
        planner_targets.verify_targets(directory, rows)
        profile["targets_sha256"] = file_digest(directory / "fit-targets.json")
    recorded = [checkpoint(directory, n, profile) for n in existing]
    if len(existing) < len(stops):
        if existing:
            progress("fit", f"Trained {existing[-1]} of {steps} updates")
        root, device = assets.runtime(dict(model=MODEL, options=options))
        banks = planner_targets.frozen_banks(directory, root, device, rows, progress)
        profile["targets_sha256"] = file_digest(directory / "fit-targets.json")
        if not existing:
            progress("fit", f"Trained 0 of {steps} updates")
        fit = planner_training.Fit(planner_training.projection(root, device), banks, steps, seed)
        if recorded:
            restore(directory, fit, recorded[-1])
        for stop in stops[len(existing) :]:
            while fit.step < stop:
                fit.update()
                if fit.step % 20 == 0 and fit.step != stop:
                    progress("fit", f"Trained {fit.step} of {steps} updates")
            save_step(directory, fit, profile)
            recorded.append(checkpoint(directory, stop, profile))
            progress("fit", f"Trained {stop} of {steps} updates")
    return [dict(entry["raw"], step=entry["step"]) for entry in recorded]


class PlannerHost(NativeMusicHost):
    def fit(self, root, rows, steps, seed, progress):
        try:
            return train(root, self.sample_options, rows, steps, seed, progress)
        finally:
            native.release(torch.device(self.sample_options["device"]))


def host(options, *, check):
    options = dict(options)
    if options.pop("formulation") != planner.FORMULATION or set(options) - {"model_dir", "device"}:
        raise ValueError("Invalid ACE planner runtime options")
    sample = dict(
        model_dir=str(Path(options["model_dir"]).resolve(strict=True)), device=options.get("device", "cuda:0")
    )
    module = "ace_sliders.planner_sample"
    if check:
        check_native_sampler(module, MODEL, sample)
    files = (
        "model-lock.json",
        "native.py",
        "planner.py",
        "planner_sample.py",
        "planner_targets.py",
        "planner_training.py",
        "planner_prompts.py",
        "planner_fit.py",
    )
    identity = dict(
        revision=assets.REVISION,
        response=planner.IDENTITY,
        formulation=planner.FORMULATION,
        recipe=planner.RECIPE,
        native_export="calibrated-audio-v1",
        sources_sha256={name: file_digest(Path(__file__).with_name(name)) for name in files},
    )
    return PlannerHost(
        MODEL, MODEL, module, sample, sample, identity, None, planner_targets.teacher_rows, history=True
    )
