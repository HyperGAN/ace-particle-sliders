"""ACE Music V1 Flash on the shared particle-slider sample + merge core.

``AceSampler`` (``ace-music-v1-flash``) plugs the product's native render path
into ``particle_sliders.sampling``. Core resolves the sliders (platform ids,
local files, cached digests), combines repeats and expands saved unions, so
every leaf arrives with its caller strength and its searched alpha.

ACE has two kinds of slider, and one rack may hold both:

* planner sliders (``ace-music-planner-particle-v1``) steer the language
  model's song plan through one logits hook (``merge_sample.PlannerRack``);
* renderer sliders (joint2 RAW) edit the DiT's full-attention projections
  (``merge.renderer_rack``).

Both native racks re-read and re-check each slider's calibration record and
apply ``effective_dose = strength x alpha`` themselves, exactly as the site's
playback does. So this module hands them each leaf at its strength, and each
leaf plays at ``leaf.dose``. The composition is therefore ``rack``: no merge
is needed to play several sliders, and a saved exact union plays exactly like
the rack it came from.

The render runs in this process: plan, DiT, then decoder, each loaded and
released in turn, so nothing stays resident between songs. The checkpoint is
verified once, on the first render.

The header checks below import neither torch nor the ACE runtime, so agents
and the site can describe and validate sliders without a GPU environment.
"""

from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import struct

from particle_sliders import calibration
from particle_sliders.sampling import RequestError, Sampler, SamplerInfo

from . import MODEL, assets

REVISION = assets.REVISION
# tests/test_sampler.py checks these against native.py, planner.py and core
# whenever torch is installed.
RENDERER_FORMAT = "particle-sliders/audio-joint2-raw-v1"  # particle_sliders.joint2_audio.FORMAT
LAYERS = (3, 7, 11, 15, 19, 23)
WIDTHS = {"q_proj": 4096, "k_proj": 512, "v_proj": 512, "o_proj": 2048}
TARGETS = {
    f"transformer.layers.{index}.self_attn.{name}": (2048, width)
    for index in LAYERS for name, width in WIDTHS.items()
}
RENDERER_IDENTITY = {
    "revision": REVISION,
    "surface": "dit-full-attention-qkvo-v1",
    "response": "dit-final-audio-mean-v1",
    "hidden_size": 2048,
    "layers": list(LAYERS),
}
PLANNER_FORMAT = "ace-music-planner-particle-v1"
PLANNER_FORMULATION = "ace-planner-r16-v1"
PLANNER_IDENTITY = {
    "revision": REVISION,
    "loop_depth": 2,
    "hidden_size": 2048,
    "surface": "ace-flash-loop2-normalized-lm-output-v1",
}
PLANNER_RECIPE = {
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
PLANNER_MAX_BYTES = 8 * 1024 * 1024
MAX_HEADER = 100 * 1024 * 1024
OUTPUTS = ("mp3", "flac", "wav")
SAMPLE_RATE = 48000

COMFY_NOTE = ("No native ComfyUI Apply hook: ACE sliders patch ACE's own planner and DiT modules. "
              "In ComfyUI, use the shared 'Particle Slider Sample' node, which renders through "
              "this sampler inside ComfyUI's Python.")


def read_header(path):
    """The safetensors JSON header of ``path`` (tensors are never read)."""
    with Path(path).open("rb") as stream:
        head = stream.read(8)
        if len(head) != 8:
            raise ValueError("not a safetensors file")
        size = struct.unpack("<Q", head)[0]
        if not 0 < size <= MAX_HEADER:
            raise ValueError("not a safetensors file")
        header = json.loads(stream.read(size))
    if not isinstance(header, dict):
        raise ValueError("not a safetensors file")
    return header


def _record(header):
    try:
        record = json.loads((header.get("__metadata__") or {})["audio_slider"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("not an ACE slider (no audio_slider record)") from None
    if not isinstance(record, dict):
        raise ValueError("not an ACE slider (no audio_slider record)")
    return record


def _tensors(header):
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensors:
        raise ValueError("adapter holds no tensors")
    for name, entry in tensors.items():
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if (not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
                or entry.get("dtype") != "F32"):
            raise ValueError(f"ACE adapter tensor {name} is not FP32")
    return tensors


def _steps(record, most=None):
    steps = record.get("completed_steps")
    if type(steps) is not int or steps < 1 or (most and steps > most):
        raise ValueError("adapter is not a completed fit")


def validate_renderer(record, tensors):
    """A DiT joint2 RAW adapter (merge._record and merge.identity, header part)."""
    if record.get("base") != RENDERER_IDENTITY or record.get("targets") != list(TARGETS):
        raise ValueError("renderer slider is for another ACE DiT surface")
    if not record.get("formulation"):  # the runtime checks it against core's joint2 geometry
        raise ValueError("renderer slider records no formulation")
    _steps(record)
    for target, (width_in, width_out) in TARGETS.items():
        key = "adapters." + target.replace(".", "-")
        down = tensors.get(key + ".down.weight", {}).get("shape")
        up = tensors.get(key + ".up.weight", {}).get("shape")
        if (not down or not up or len(down) != 2 or len(up) != 2 or down[1] != width_in
                or up[0] != width_out or down[0] != up[1] or down[0] < 1):
            raise ValueError(f"renderer slider is missing the branch for {target}")
    return "renderer"


def validate_planner(path, record, tensors):
    """A language-model planner adapter (planner.load, header part)."""
    if Path(path).stat().st_size > PLANNER_MAX_BYTES:
        raise ValueError("oversized ACE planner adapter")
    if (record.get("formulation") != PLANNER_FORMULATION or record.get("base") != PLANNER_IDENTITY
            or record.get("recipe") != PLANNER_RECIPE):
        raise ValueError("planner slider is for another ACE planner surface")
    _steps(record, 10000)
    return "planner"


def slider_kind(path):
    """``"planner"`` or ``"renderer"`` from the header alone; raise for anything else."""
    header = read_header(path)
    record = _record(header)
    tensors = _tensors(header)
    if record.get("model") != MODEL:
        raise ValueError(f"slider was trained on {record.get('model')!r}, not {MODEL}")
    if record.get("format") == PLANNER_FORMAT:
        kind = validate_planner(path, record, tensors)
    elif record.get("format") == RENDERER_FORMAT:
        kind = validate_renderer(record, tensors)
    else:
        raise ValueError(f"unsupported ACE slider format {record.get('format')!r}")
    # The native loaders refuse a slider without a searched alpha.
    calibration.validate(record)
    return kind


def _native(name):
    """Import one torch-backed ACE module on first use."""
    return importlib.import_module(f"{__package__}.{name}")


class AceSampler(Sampler):
    info = SamplerInfo(
        model=MODEL, name="ACE Music V1 Flash", modality="audio", outputs=OUTPUTS,
        composition="rack", aliases=("ace", "ace-music", "ace-flash"), merge_modes=("exact",),
        options={
            "lyrics": {"type": "string", "default": "", "help": "Song lyrics; instrumental when empty"},
            "duration_sec": {"type": "number", "default": 30.0, "help": "Seconds of music, 0.08 to 600"},
            "format": {"type": "string", "default": "mp3", "enum": list(OUTPUTS)},
        },
        adapter_formats=(PLANNER_FORMAT, RENDERER_FORMAT, "particle-slider-native-union-v1"),
        comfyui="plugin",
        links={
            "code": "https://github.com/HyperGAN/ace-particle-sliders",
            "sampler": "https://github.com/HyperGAN/ace-particle-sliders/blob/main/src/ace_sliders/sampler.py",
            "service": "https://github.com/255BITS/ace-music-sampler",
            "model": "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash",
            "upstream": "https://acemusic.ai",
            "sliders": "https://sliders.ntcai.xyz",
            "comfyui": "particle_sliders.sampling.comfy:ParticleSliderSample",
        },
        notes=(
            "Dose = strength x the slider's searched alpha; strength 1.0 is the calibrated best. "
            "Only calibrated sliders play.",
            "Planner sliders steer the song plan and renderer sliders edit the DiT. One rack may mix "
            "both; each leaf plays at its own dose, so several sliders need no merge.",
            "Merges are exact unions only; a saved union plays exactly like its rack.",
            "The planner needs BF16 CUDA. Set the checkpoint with ACE_MUSIC_MODEL_DIR and the "
            "device with ACE_MUSIC_DEVICE (default cuda:0). The checkpoint is hash-verified on the "
            "first render; nothing stays resident between songs.",
            COMFY_NOTE,
        ),
    )

    def __init__(self, model_dir=None, device=None, *, full_verify=True):
        self.model_dir = model_dir
        self.device = device
        # False keeps assets.runtime's light probe (sizes and small files) for
        # a host whose checkpoint was fully hashed when it was installed.
        self.full_verify = full_verify
        self._runtime = None

    def runtime(self):
        """Verify the pinned checkpoint and device once: ``(root, torch.device)``."""
        if self._runtime is None:
            model_dir = self.model_dir or os.environ.get("ACE_MUSIC_MODEL_DIR")
            if not model_dir:
                raise RequestError("set ACE_MUSIC_MODEL_DIR to the ACE Music V1 Flash checkpoint")
            device = self.device or os.environ.get("ACE_MUSIC_DEVICE", "cuda:0")
            self._runtime = assets.runtime(
                {"model": MODEL, "options": {"model_dir": str(Path(model_dir).expanduser()), "device": device}},
                probe=not self.full_verify)
        return self._runtime

    def scene(self, request):
        options = dict(request.options)
        unknown = set(options) - set(self.info.options)
        if unknown:
            raise RequestError(f"{MODEL} has no option {', '.join(sorted(unknown))}")
        if request.negative_prompt:
            raise RequestError("ACE Music takes a caption and lyrics only, no negative prompt")
        lyrics = options.get("lyrics", "")
        duration = options.get("duration_sec", self.info.options["duration_sec"]["default"])
        if not isinstance(lyrics, str):
            raise RequestError("lyrics must be text")
        if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                or not math.isfinite(duration) or not 0.08 <= duration <= 600):
            raise RequestError("duration_sec must be between 0.08 and 600 seconds")
        return {"prompt": request.prompt, "lyrics": lyrics, "seed": request.seed,
                "duration_sec": duration}

    def validate_adapter(self, path, model):
        if model != MODEL:
            raise ValueError(f"ACE adapters can only be used with {MODEL}, not {model}")
        slider_kind(path)
        # Planner and renderer sliders have different layouts but belong to the
        # same locked checkpoint (merge.merge): one cohort for exact unions.
        return {"model": MODEL, "revision": REVISION}

    def split(self, rack):
        """``(planners, renderers)`` as ``[(path, strength)]`` for the native racks."""
        planners, renderers = [], []
        for leaf in rack:
            if not leaf.calibrated:
                raise RequestError(f"{leaf.label or leaf.path.name} has no searched alpha; "
                                   "ACE plays calibrated sliders only")
            kind = slider_kind(leaf.path)
            # The native racks apply this leaf's alpha: it plays at leaf.dose.
            (planners if kind == "planner" else renderers).append((str(leaf.path), leaf.strength))
        return planners, renderers

    def render(self, request, rack, output):
        scene = self.scene(request)
        output = Path(output)
        if output.suffix[1:].lower() not in OUTPUTS:
            raise RequestError(f"{MODEL} writes {', '.join(OUTPUTS)}")
        planners, renderers = self.split(rack)
        native, merge, merge_sample = _native("native"), _native("merge"), _native("merge_sample")
        root, device = self.runtime()
        if planners:
            song = merge_sample._plan(root, device, native.options(scene), planners, 1.0)
            native.release(device)
        else:
            song, = native.plan(root, device, [scene])
        dit = native.load_dit(root, device)
        try:
            with merge.renderer_rack(dit.model, renderers):
                latent = native.generate(dit, song)
        finally:
            del dit
        native.release(device)
        frames = native.decode(root, device, latent, output)
        route = "+".join(name for name, part in (("planner", planners), ("renderer", renderers)) if part)
        return {"nsfw_level": "safe", "frames": frames, "sample_rate": SAMPLE_RATE,
                "duration_sec": frames / SAMPLE_RATE, "route": route or "base",
                "formulation": PLANNER_FORMULATION if planners else None}

    def unload(self):
        if self._runtime is not None:
            _native("native").release(self._runtime[1])

    def health(self):
        return {"model": MODEL, "status": "ok", "resident": False,
                "checkpoint_verified": self._runtime is not None}
