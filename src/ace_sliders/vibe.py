"""Teach an audible ACE Music direction from one brief and judged native songs."""

from pathlib import Path

from particle_sliders import joint2, joint2_audio as audio
from particle_sliders_vibe import file_digest
from particle_sliders_vibe.music_native import NativeMusicHost, check_native_sampler, write_candidate

from . import MODEL, assets, native
from .response import BACKEND, TAPS, teachers
from .train import notices


def teacher_rows(selected):
    """Contrast the two heard DiT captions at the same points on each judged trajectory."""
    rows = []
    for row in selected:
        case = row["case"]
        songs = [clip.get("semantic") for clip in (row["neutral"], row["winner"]["positive"])]
        for song in songs:
            if (not isinstance(song, dict) or song.get("seed") != case["seed"]
                    or not song.get("music_tokens") or not song.get("condition", {}).get("caption")):
                raise ValueError("Selected ACE song is missing its matched native plan")
        neutral, positive = [song["condition"]["caption"] for song in songs]
        if neutral == positive:
            raise ValueError("The two judged ACE plans have identical DiT captions")
        for song in songs:
            rows.append(dict(song=song, neutral=neutral, positive=positive))
    return rows


def open_fit(config):
    options = config.options
    root, device = assets.runtime(dict(model=MODEL, options={
        key: options[key] for key in ("model_dir", "device")
    }))
    dit = native.load_dit(root, device)
    pairs = [pair for row in options["rows"]
             for pair in teachers(dit, row["song"], row["neutral"], row["positive"])]
    model = dit.model
    del dit
    native.release(device)
    return BACKEND.open(config, model=model, rows=pairs)


def export(run, path):
    write_candidate(run, path, MODEL, metadata=notices())


def host(options, *, check=False):
    from . import planner
    if options.get("formulation") == planner.FORMULATION:
        from .planner_fit import host as planner_host
        return planner_host(options, check=check)
    options = dict(options)
    if options.pop("formulation", joint2.PROFILE) != joint2.PROFILE:
        raise ValueError("ACE Music Vibe requires the native joint2 profile")
    if set(options) - {"model_dir", "device"}:
        raise ValueError("Unexpected ACE Music Vibe runtime option")
    sample = dict(model_dir=str(Path(options["model_dir"]).resolve(strict=True)),
                  device=options.get("device", "cuda:0"))
    if check:
        audio.check_engine()
        check_native_sampler("ace_sliders.sample", MODEL, sample)
    fit = dict(sample, revision=assets.REVISION, batch=2, formulation=joint2.PROFILE,
               pg_source_profile=audio.SOURCE, penalty_input_domain="continuous", base_precision="bfloat16")
    identity = dict(revision=assets.REVISION, response=native.IDENTITY, taps=list(TAPS),
                    asset_lock_sha256=file_digest(Path(__file__).with_name("model-lock.json")),
                    sampler_sha256=file_digest(Path(__file__).with_name("sample.py")),
                    planner_sha256=file_digest(Path(native.__file__)))
    return NativeMusicHost(MODEL, MODEL, "ace_sliders.sample", sample, fit, identity,
                           audio.check_engine, teacher_rows, history=True, open_fit=open_fit, export=export)


def main():
    from particle_sliders_vibe.music_cli import product_main
    return product_main(MODEL)


if __name__ == "__main__":
    main()
