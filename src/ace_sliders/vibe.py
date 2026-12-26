"""Teach an audible ACE Music direction from one brief and judged native songs."""

from pathlib import Path

from particle_sliders import joint2, joint2_audio as audio
from particle_sliders_vibe import digest, file_digest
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


def previous_planner_products(current):
    """Recognize the exact pre-Export-v2 fitter and its three earlier playback loaders."""
    from . import planner

    files = current.get("sources_sha256", {})
    if (current.get("formulation") != planner.FORMULATION or current.get("id") != MODEL
            or current.get("revision") != assets.REVISION or current.get("response") != planner.IDENTITY
            or current.get("recipe") != planner.RECIPE or current.get("native_export") != "calibrated-audio-v1"
            or current.get("sampler") != "ace_sliders.planner_sample"
            or digest(files) != "40f438c72c475984465588c8ae2e33e492bf6070f9bdfdf242432290d5286d50"
            or files["planner.py"] != "d0be336cea37e17b5313e58382011a7ec0dfe7e8d74721da1ea07175f7599ae7"
            or any(file_digest(Path(__file__).with_name(name)) != sha for name, sha in files.items())):
        return ()
    files = {**files, "planner_fit.py": "03d5f94a4e764dea5da449f174647ce6e7e055e3e032ecb7148adbe312f5ddd6"}
    if digest(files) != "0151bb62520618e2e8680daf8fb6c13617a2464ed73bddc2efefc6e8df9540f3":
        return ()
    products = [dict(current, sources_sha256=files)]
    for loader, manifest in (
        ("9d6d7e3e63ad6a3959a2d50d3e7997e1ec8ff5a144d69d7bd719c46687302ca1",
         "6d243a75c9f5f0b3005a010e9b6fa967b7d94a155a8578bdf67199895272958b"),
        ("9db20cb821b040c23b586363c1b024a06dd876064cfcea2376644452ef270017",
         "c11524d97f011de3bb60482d25a4d8b787c104bbd18b0a5f64ac27dd28f4c8fc"),
        ("f7c2906a85fc159f1f59d8d57a65e4743d7d02c58c6ad05e996cb6088bdbe8e4",
         "8169ab94c59c9fd18e95ac3245a1093c4e80e5b65a7b3e644df78ae9eed8f4bf"),
    ):
        earlier = {**files, "planner.py": loader}
        if digest(earlier) != manifest:
            return ()
        products.append(dict(current, sources_sha256=earlier))
    return tuple(products)


def host(options, *, check=False):
    from . import planner
    if options.get("formulation") == planner.FORMULATION:
        from .planner_fit import host as planner_host
        result = planner_host(options, check=check)
        previous = previous_planner_products(result.identity)
        result.previous_fit_identity = previous[0] if previous else None
        result.previous_identities = previous[1:]
        return result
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
