"""Keep private sizing evidence tied to the real ACE renderer and teacher plan."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from ace_sliders import MODEL, assets, merge, native
from ace_sliders.response import SETTINGS

DOCS = Path(__file__).resolve().parents[1] / "docs"


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def read(name):
    data = json.loads((DOCS / name).read_text())
    assert data["schema"] == "particle-slider-modal-boxes-v1"
    assert list(data["profiles"]) == [MODEL]
    return data["profiles"][MODEL]


@pytest.mark.parametrize(("filename", "memory", "verification"), [
    ("modal-boxes.json", 3072, "hashed-image-and-local-metadata"),
    ("modal-boxes-cost.json", 6144, "hashed-image-and-local-files"),
])
def test_short_music_fit_and_generation(filename, memory, verification):
    entry = read(filename)
    box, job, measured = (entry[k] for k in ("box", "workload", "measurement"))
    assert box == {"gpu": "A10", "cpu": .5 if memory == 3072 else 1, "memory": memory}
    assert job["checkpoint_sha256"] == digest(assets.FILES)
    assert job["model_revision"] == assets.REVISION
    assert job["verification"] == verification
    assert job["targets"] == len(native.TARGETS) == 24
    assert job["formulation"] == "particle-joint2-r16-v1"
    assert job["updates"] == 8 and job["batch_size"] == 2
    assert job["rates"] == SETTINGS
    assert job["training_plans"] == 3 and job["training_scenes"] == 2
    panel = json.loads((DOCS / "modal-prompts.json").read_text())
    assert job["panel_sha256"] == digest(panel)
    assert len(set(panel["teach"])) == 2 and panel["seed"] == job["seed"]
    assert not set(panel["teach"]).intersection(p for p, _ in panel["held"])
    seeds = {s for _, s in panel["held"]}
    assert len(seeds) == 2
    assert not seeds.intersection(range(job["seed"], job["seed"] + 3))
    playback = job["sampling"]
    assert playback["pairs"] == len(panel["held"]) == 2
    assert playback["adapter"] == "particle" and playback["strength"] == 1
    assert playback["calibration"] == merge.METHOD
    assert playback["plan_per_prompt"] and playback["release_before_decode"]
    assert playback["unloaded_controls"] == 1
    assert playback["decoder_sha256"] == assets.FILES["decoder/weights.safetensors"]
    assert playback["steps"] == job["sampling_steps"] == 15
    assert playback["solver"] == "ab3" and playback["cfg"] == 1
    assert playback["duration_ms"] == 4000
    assert playback["semantic_tokens"] == job["size"] == 100
    assert playback["sample_rate_hz"] == 48000 and playback["channels"] == 2
    assert measured["profile_sha256"] == digest(dict(model=MODEL, box=box, workload=job))
    assert measured["schema"] == "particle-slider-paired-measurement-v1"
    assert len(bytes.fromhex(measured["adapter_sha256"])) == 32
    assert measured["calibrated_alpha"] == 4
    assert measured["launcher_to_first_seconds"] == pytest.approx(
        measured["first_update_seconds"] + measured["app_setup_seconds"], abs=.0011
    )
    assert 0 < measured["app_usd"] < 1
    assert measured["backprop_timer"] == "optimizer"
    assert measured["worker_hour_usd"] == {3072: 1.03765, 6144: 1.0853}[memory]
    phases = measured["phases"]
    assert set(phases) == {"training", "setup", "control", "attached"}
    assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in phases.values())
    assert 0 < measured["backprop_seconds"] < phases["training"]["seconds"]
    assert sum(p["seconds"] for p in phases.values()) <= measured["worker_seconds"] + .01


def test_cost_and_size_are_separate_runs():
    small = read("modal-boxes.json")["measurement"]
    cheap = read("modal-boxes-cost.json")["measurement"]
    assert small["held_plans_sha256"] == cheap["held_plans_sha256"]
    assert small["adapter_sha256"] != cheap["adapter_sha256"]
    assert small["profile_sha256"] != cheap["profile_sha256"]
    assert cheap["app_usd"] < small["app_usd"]


def test_half_core_request_covers_optimizer_and_five_decoded_samples():
    entry = read("modal-boxes.json")
    evidence = entry["evidence"]
    assert evidence["screen"] == "audio_inconclusive"
    assert evidence["attached_samples"] == evidence["changed"] == 2
    assert evidence["neutral_checks"] == 1
    m = entry["measurement"]
    replay = sum(m["phases"][arm]["seconds"] for arm in ("control", "attached"))
    assert replay == pytest.approx(evidence["replay_s"], abs=.001)
    price = (m["backprop_seconds"] + replay) * m["worker_hour_usd"] / 3600
    assert price == pytest.approx(evidence["fit_replay_worker_usd"], abs=1e-6)
    assert 0 < price <= m["app_usd"]
