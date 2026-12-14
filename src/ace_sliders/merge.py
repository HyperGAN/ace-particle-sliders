"""An exact, signed union of native ACE adapters with one dose per source."""

from contextlib import contextmanager
import json
import re

from particle_slider_merging.union import open_rack, write_union
from particle_sliders import calibration as dose, joint2, joint2_audio as audio
from particle_sliders.engine import PG_SOURCES_SHA256
from particle_sliders_vibe.music_workflow import PREVIEW_METHOD, preview_alpha
from safetensors import safe_open
import torch

from . import MODEL, assets, planner
from .native import IDENTITY, TARGETS, projections

METHOD = "held-out-dit-response-v1"
PLANNER_UNION = "exact_ace_planner_union"
# These releases use the same adapter geometry. Each RAW still belongs to
# the engine release that produced it, even inside a stored exact union.
RAW_SOURCES = {
    "0.18.0": "2ff2bf68b151afe1c44821eee467d5e0050d9f89bb109563bae6ffa9aefb8ea4",
    joint2.PG_VERSION: PG_SOURCES_SHA256,
}


def is_planner(path):
    """Inspect an expanded leaf. Its native loader still validates the full file."""
    key, record = dose.read_record(path)
    return key == "audio_slider" and record.get("format") == planner.FORMAT


def _record(header):
    record = json.loads(header.get("audio_slider", "{}"))
    if (not isinstance(record, dict) or record.get("format") != audio.FORMAT
            or record.get("model") != MODEL or record.get("base") != IDENTITY
            or record.get("targets") != list(TARGETS)
            or not isinstance(record.get("pg_version"), str)
            or record["pg_version"] not in RAW_SOURCES
            or record.get("pg_sources_sha256") != RAW_SOURCES[record["pg_version"]]
            or record.get("formulation") != joint2.geometry(pg_version=record["pg_version"])
            or type(record.get("completed_steps")) is not int or record["completed_steps"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", str(record.get("init_receipt_sha256")))):
        raise ValueError("Expected an ACE Music V1 Flash joint2 RAW adapter")
    calibration = dose.validate(record)
    detail = calibration["alpha_detail"]
    if detail["method"] == PREVIEW_METHOD:
        preview_alpha(calibration)
    elif detail.get("method") == "music-development-search":
        # Both panels must be intact. Their scores measure a signed difference.
        gains = (detail.get("gain"), detail.get("confirmation_gain"))
        if (detail.get("intact") is not True or detail["confirmation"] != "passed"
                or not all(type(gain) in (float, int) and -1 <= gain <= 1 for gain in gains)
                or calibration["alpha"] not in (0.25, 0.5, 0.75, 1.0)):
            raise ValueError("Expected confirmed ACE Music Vibe calibration")
    elif detail.get("method") != METHOD:
        raise ValueError("Missing or invalid ACE calibration")
    if (calibration["alpha"] > 4
            or [calibration["alpha"], detail["gain"]] not in detail["sweep"]):
        raise ValueError("Missing or invalid ACE calibration")
    return record, calibration


def validate_receipt(header, manifest, sha256):
    """Studio ties the exact trained file to the separately published fit record."""
    record, calibration = _record(header)
    if record["pg_version"] != joint2.PG_VERSION:
        raise ValueError("Fresh ACE training requires the current ParticleGAN release")
    expected = dict(
        model=MODEL, base=IDENTITY, steps=record["completed_steps"], weights="raw",
        formulation=joint2.PROFILE, shared_formulation=record["formulation"],
        pg_version=record["pg_version"], pg_sources_sha256=record["pg_sources_sha256"],
        calibration=calibration, adapter_sha256=sha256,
    )
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("ACE RAW and Studio training receipt differ")


def identity(path, model):
    if model != MODEL:
        raise ValueError("ACE adapters can only be used with ACE Music V1 Flash")
    # Build the expected schema without materializing the checkpoint on the merge worker.
    with torch.device("meta"):
        targets = {name: torch.nn.Linear(*shape, bias=False).requires_grad_(False)
                   for name, shape in TARGETS.items()}
        slider = audio.AudioSlider(targets)
        expected = slider.state_dict()
        slider.close()
    with safe_open(str(path), framework="pt", device="cpu") as file:
        record, _ = _record(file.metadata() or {})
        if set(file.keys()) != expected.keys():
            raise ValueError("Incomplete ACE adapter")
        for key, value in expected.items():
            part = file.get_slice(key)
            if (tuple(part.get_shape()) != value.shape or part.get_dtype() != "F32"
                    or not file.get_tensor(key).isfinite().all()):
                raise ValueError(f"Invalid ACE adapter tensor {key}")
    return {k: record[k] for k in ("format", "model", "base", "targets", "formulation", "pg_version")}


def _renderer_version(previous, record):
    version = record["pg_version"]
    if previous is not None and previous != version:
        raise ValueError("Cannot combine ACE renderer adapters from different ParticleGAN releases")
    return version


def merge(request):
    if request.get("model") != MODEL or request.get("options"):
        raise ValueError("ACE exact merge requires its canonical model and no fitting options")
    has_planner = False
    renderer_version = None

    def validate(path, model):
        nonlocal has_planner, renderer_version
        if is_planner(path):
            planner.load(path, "cpu")
            has_planner = True
        else:
            renderer_version = _renderer_version(renderer_version, identity(path, model))
        # The two stages have different tensor layouts but belong to the same
        # locked checkpoint. Never compare or average their parameters.
        return {"model": model, "revision": assets.REVISION}

    result = write_union(request, validate=validate)
    if has_planner:
        result["method"] = PLANNER_UNION
    return result


@contextmanager
def rack(model, adapter, strength):
    if not adapter or not strength:
        yield
        return
    with open_rack([(adapter, strength)], model=MODEL) as leaves:
        with renderer_rack(model, leaves):
            yield


@contextmanager
def renderer_rack(model, leaves):
    if not leaves:
        yield
        return
    targets = projections(model)
    weighted = []
    renderer_version = None
    for path, weight in leaves:
        with safe_open(str(path), framework="pt", device="cpu") as file:
            record, calibration = _record(file.metadata() or {})
        renderer_version = _renderer_version(renderer_version, record)
        weighted.append((path, dose.effective_dose(weight, calibration["alpha"])))
    # AudioSlider records the previous forward and unwinds in reverse order.
    # Each source contributes its own delta computed on the same input.
    def load(path):
        return audio.load_slider(path, targets, MODEL, IDENTITY)

    with audio.studio_rack(weighted, load) as scaled, scaled(1.0):
        yield
