"""Durable ACE planner training within the native music selection and replay workflow."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from particle_sliders.export_v2 import EXPORT_V2, example_weights
from particle_sliders.isolation import CalibrationExample, extract_up_sites
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe.music_native import NativeMusicHost, check_native_sampler, verify_checkpoint
from particle_sliders_vibe.music_workflow import pin, ref_file
from particle_sliders_vibe.weight_export import bind

from . import MODEL, assets, native, planner, planner_targets, planner_training


def plan_examples(net, banks):
    """One matched response per song, keeping both histories and their variants together."""
    examples = []
    for group, bank in enumerate(banks):
        neutral, target = [], []
        for take in (0, 1):
            prefix = f"plan.{take}."
            for suffix in ("0", "variant"):
                # Bound the number of positions per history, including its opening.
                source = bank[prefix + suffix]
                indices = torch.linspace(0, len(source) - 1, min(len(source), 32)).round().long()
                neutral.append(source[indices])
                target.append(bank[prefix + "1"][indices])
        x = torch.cat(neutral).to(net.particles.device)
        y = torch.cat(target).to(net.particles.device)
        examples.append(CalibrationExample(
            group, x, y, lambda x=x: net.edit(x, planner.RECIPE["plan_gain"]),
        ))
    return examples


def save_step(directory, fit, profile, *, export_banks=None):
    step = fit.step
    parent = directory / "fit"
    folder = parent / f"{step:05d}"
    with TemporaryDirectory(dir=parent, prefix=".update-") as tmp:
        staging = Path(tmp)
        raw = staging / "adapter.safetensors"
        full = staging / "training.pt"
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

        receipt = dict(step=step, full=ref(full), training=profile)
        if export_banks is None:
            planner.write_raw(raw, fit.net, step, profile["config_sha256"])
        else:
            # Playback edits only the planning head. Music-code supervision is auxiliary.
            sites = extract_up_sites(fit.net.branches["plan"])
            with example_weights(fit.net, plan_examples(fit.net, export_banks), sites=sites) as proof:
                planner.write_raw(raw, fit.net, step, profile["config_sha256"])
            receipt["export_v2"] = bind(raw, dict(proof, training_sha256=receipt["full"]["sha256"]))
        receipt["raw"] = ref(raw)
        write_json(staging / "receipt.json", receipt)
        staging.rename(folder)


def checkpoint(directory, step, profile, *, export_policy=None):
    entry = verify_checkpoint(directory, step, profile, export_policy=export_policy)
    if (
        entry["raw"]["path"] != f"fit/{step:05d}/adapter.safetensors"
        or entry["full"]["path"] != f"fit/{step:05d}/training.pt"
    ):
        raise ValueError("Unexpected ACE planner checkpoint path")
    if export_policy and entry["export_v2"].get("training_sha256") != entry["full"]["sha256"]:
        raise ValueError("ACE planner export belongs to another checkpoint")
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
    current = dict(expected, export_policy=EXPORT_V2)
    if not existing and not config.exists():
        write_json(config, current)
    saved = read_json(config)
    if saved not in (expected, current):
        raise ValueError("ACE planner fit configuration changed")

    def policy(step):
        return saved.get("export_policy") if step == steps else None

    profile = dict(formulation=planner.FORMULATION, config_sha256=file_digest(config))
    if existing:
        planner_targets.verify_targets(directory, rows)
        profile["targets_sha256"] = file_digest(directory / "fit-targets.json")
    recorded = [checkpoint(directory, n, profile, export_policy=policy(n)) for n in existing]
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
            save_step(directory, fit, profile, export_banks=banks if policy(stop) else None)
            recorded.append(checkpoint(directory, stop, profile, export_policy=policy(stop)))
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
