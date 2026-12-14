"""ACE Flash planner adapter. The renderer, lyrics and token sampler stay native."""

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from particle_sliders import calibration, joint2
from particle_sliders_vibe.music_workflow import PREVIEW_METHOD, preview_alpha

from . import MODEL, assets

FORMULATION = "ace-planner-r16-v1"
MUSIC_ONLY_RUBRIC = "ordered-audio-json-v2"
FORMAT = "ace-music-planner-particle-v1"
WIDTH = 2048
STAGES = ("plan", "music")
IDENTITY = {
    "revision": assets.REVISION,
    "loop_depth": 2,
    "hidden_size": WIDTH,
    "surface": "ace-flash-loop2-normalized-lm-output-v1",
}
# The two training branches share a bank and mixing network. Only the plan branch
# participates in playback. The native LM then writes the actual music codes.
RECIPE = {
    "optimizer": "adamw",
    "learning_rate": 0.0015,
    "betas": [0.9, 0.99],
    "weight_decay": 0.01,
    "gradient_clip": 1.0,
    "batch_size": 64,
    "objective": "matched-prefix-distillation-v1",
    "top_k": 96,
    "observed_weight": 0.2,
    "hidden_weight": 0.25,
    "noise": [0.05, 0.15],
    "rank": 16,
    "alpha": 8,
    "particles": [256, 4],
    "plan_gain": 2.0,
    "music_gain": 0.0,
}
DOSES = (0.25, 0.5, 0.75, 1.0)


def finite(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


class PlannerSlider(nn.Module):
    def __init__(self, scales, device):
        super().__init__()
        if (
            joint2.RANK != RECIPE["rank"]
            or joint2.ALPHA != RECIPE["alpha"]
            or [joint2.PARTICLES, joint2.PARTICLE_DIM] != RECIPE["particles"]
        ):
            raise ValueError("Unexpected ACE planner particle geometry")
        if (
            not isinstance(scales, (tuple, list))
            or len(scales) != 2
            or not all(finite(v, 1e-6, 1e6) for v in scales)
        ):
            raise ValueError("Invalid ACE planner training scales")
        self.scales = tuple(scales)
        self.particles = joint2.shared_particles(device=device)
        self.net = joint2.shared_net(device=device)
        self.branches = nn.ModuleDict(
            {stage: joint2.SharedNetBranch(WIDTH, WIDTH, self.net).to(device) for stage in STAGES}
        )

    def shift(self, x, stage):
        return self.branches[stage](x.float(), self.particles)

    def edit(self, hidden, amount):
        scale = self.scales[0]
        shift = self.shift(hidden.float() / scale, "plan")
        return (hidden.float() + shift * (amount * scale)).to(hidden.dtype)


@contextmanager
def attach(lm, slider, strength):
    """Scope the pre-head edit to text planning. Zero bypasses the hook entirely."""
    if type(strength) not in (float, int) or not math.isfinite(strength):
        raise ValueError("Expected a finite ACE planner strength")
    amount = strength * RECIPE["plan_gain"]
    if not math.isfinite(amount):
        raise ValueError("Non-finite ACE planner dose")
    if slider is None or amount == 0:
        yield
        return
    if lm.loop_depth != IDENTITY["loop_depth"] or not hasattr(lm, "runner"):
        raise ValueError("ACE planner sliders require the native two-pass CUDA planner")
    runner = lm.runner
    original = runner.logits
    had_override = "logits" in vars(runner)

    def logits(hidden):
        # With ABC disabled only the plan has an unrestricted vocabulary.
        if runner.vocabulary is None:
            hidden = slider.edit(hidden, amount)
        return original(hidden)

    runner.logits = logits
    try:
        yield
    finally:
        if had_override:
            runner.logits = original
        else:
            del runner.logits


def _digest(state):
    h = hashlib.sha256()
    for key, t in sorted(state.items()):
        h.update(key.encode() + b"\0")
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def write_raw(path, net, completed, config_hash):
    from .train import notices

    values = {name: t.detach().cpu().contiguous() for name, t in net.state_dict().items()}
    if any(t.dtype != torch.float32 or not t.isfinite().all() for t in values.values()):
        raise ValueError("Expected finite float32 planner weights")
    record = dict(
        format=FORMAT,
        model=MODEL,
        base=IDENTITY,
        formulation=FORMULATION,
        recipe=RECIPE,
        scales=net.scales,
        completed_steps=completed,
        config_sha256=config_hash,
        tensor_sha256=_digest(values),
    )
    meta = notices()
    note = "The rank-16 planner adapter changes the song arrangement before music token generation."
    meta["NOTICE"] = meta["NOTICE"].partition("The Sliders adapter")[0] + note + "\n"
    meta["README.md"] = "Based on [ACE Music](https://acemusic.ai) v1 Flash. " + note
    save_file(
        values,
        str(path),
        metadata={
            **meta,
            "audio_slider": json.dumps(record, sort_keys=True, allow_nan=False),
        },
    )


def _confirmed(detail):
    """Check every new panel against its original scores, including lyric measurements."""
    music_only = detail.get("audio_rubric") == MUSIC_ONLY_RUBRIC
    if "audio_rubric" in detail and not music_only:
        return False
    if not music_only and detail["confirmation"] == "passed":
        return "listening_review" not in detail
    review = detail.get("listening_review")
    if not isinstance(review, list) or not 2 <= len(review) <= 8:
        return False
    gains, flags = [], []
    for pair in review:
        if not isinstance(pair, dict) or set(pair) != {"off", "on"}:
            return False
        for scores in pair.values():
            if (not isinstance(scores, dict) or set(scores) != {"effect", "broken", "words_changed"}
                    or not all(finite(v, 0, 1) for v in scores.values())):
                return False
        off, on = pair["off"], pair["on"]
        if off["broken"] > 0.25 or off["effect"] > 0.35 or (not music_only and off["words_changed"] > 0.35):
            return False
        flags.append(on["broken"] <= 0.25 and (music_only or on["words_changed"] <= 0.35))
        gains.append(on["effect"] - off["effect"])
    return (calibration.confirmation_status(flags) == detail["confirmation"]
            and detail.get("confirmation_gain") == fmean(gains))


def _alpha(record, candidate):
    if candidate:
        if "alpha" in record or "alpha_detail" in record:
            raise ValueError("Planner comparisons require an uncalibrated checkpoint")
        return 1.0
    fields = calibration.validate(record)
    detail = fields["alpha_detail"]
    if detail["method"] == PREVIEW_METHOD:
        return preview_alpha(fields)
    sweep = detail["sweep"]
    if (
        detail["method"] != "music-development-search"
        or not _confirmed(detail)
        or detail["intact"] is not True
        or not finite(detail.get("confirmation_gain"), -1, 1)
        or not finite(detail.get("gain"), -1, 1)
        or len(sweep) != len(DOSES)
        or any(a != dose or (v is not None and not finite(v, -1, 1)) for (a, v), dose in zip(sweep, DOSES))
    ):
        raise ValueError("Expected a full ACE strength search and verified listening scores")
    eligible = [(v, -a) for a, v in sweep if v is not None]
    if not eligible or max(eligible) != (detail["gain"], -fields["alpha"]):
        raise ValueError("ACE planner calibration disagrees with the development sweep")
    return fields["alpha"]


def load(path, device, *, candidate=False):
    """Reject renderer weights and unverified research files, including at strength zero."""
    path = Path(path)
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Oversized ACE planner adapter")
    key, record = calibration.read_record(path)
    if (
        key != "audio_slider"
        or record.get("format") != FORMAT
        or record.get("model") != MODEL
        or record.get("formulation") != FORMULATION
        or record.get("base") != IDENTITY
        or record.get("recipe") != RECIPE
        or type(record.get("completed_steps")) is not int
        or not 1 <= record["completed_steps"] <= 10000
        or not re.fullmatch("[0-9a-f]{64}", str(record.get("config_sha256")))
    ):
        raise ValueError("Incompatible ACE Music V1 Flash planner adapter")
    alpha = _alpha(record, candidate)
    net = PlannerSlider(record.get("scales"), "cpu")
    expected = net.state_dict()
    values = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if set(f.keys()) != set(expected):
            raise ValueError("Incomplete ACE planner adapter")
        for name, ref in expected.items():
            entry = f.get_slice(name)
            if tuple(entry.get_shape()) != ref.shape or entry.get_dtype() != "F32":
                raise ValueError("Unexpected ACE planner geometry or precision")
            t = f.get_tensor(name)
            if not t.isfinite().all():
                raise ValueError("Non-finite ACE planner weights")
            values[name] = t
    if _digest(values) != record.get("tensor_sha256"):
        raise ValueError("ACE planner tensor checksum mismatch")
    net.load_state_dict(values, strict=True)
    return net.eval().requires_grad_(False).to(device), alpha, record
