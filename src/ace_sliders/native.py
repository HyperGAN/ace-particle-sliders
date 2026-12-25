"""Run the upstream Flash planner, DiT and decoder in sequence."""

import gc
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .assets import REVISION

LAYERS = (3, 7, 11, 15, 19, 23)
WIDTHS = {"q_proj": 4096, "k_proj": 512, "v_proj": 512, "o_proj": 2048}
TARGETS = {
    f"transformer.layers.{index}.self_attn.{name}": (2048, width)
    for index in LAYERS for name, width in WIDTHS.items()
}
IDENTITY = {
    "revision": REVISION,
    "surface": "dit-full-attention-qkvo-v1",
    "response": "dit-final-audio-mean-v1",
    "hidden_size": 2048,
    "layers": list(LAYERS),
}


def projections(model):
    """The other 18 layers use gated linear attention with fused QKV."""
    from torch import nn

    targets = {}
    for name, shape in TARGETS.items():
        module = model.get_submodule(name)
        if not isinstance(module, nn.Linear) or (module.in_features, module.out_features) != shape:
            raise ValueError(f"Unexpected ACE DiT attention geometry at {name}")
        targets[name] = module
    return targets


def release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def options(scene):
    from acemusic.options import validate_options

    seed = scene.get("seed", 0)
    duration = scene.get("duration_sec", 30)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Expected a nonnegative 64-bit music seed")
    if type(duration) not in (float, int) or not math.isfinite(duration) or not 0.08 <= duration <= 600:
        raise ValueError("Expected 0.08 to 600 seconds of music")
    if not isinstance(scene.get("prompt"), str) or not isinstance(scene.get("lyrics", ""), str):
        raise ValueError("Music prompt and lyrics must be text")
    return validate_options(dict(
        caption=scene["prompt"], lyrics=scene.get("lyrics", ""), seed=seed,
        duration=duration, abc=False, music=True, streaming=False,
        sampler="ab3", steps=15, cfg_scale=1,
    ))


def _transformers_cache(module, args, kwargs):
    # The pinned ACE planner uses "cache". Transformers 5.20 otherwise accepts
    # it as an unused kwarg and allocates a fresh cache for every decoded token.
    if "cache" in kwargs:
        kwargs["past_key_values"] = kwargs.pop("cache")
    return args, kwargs


def plan(root, device, scenes):
    """Collect the native LM's final checkpoint. No service or remote endpoint."""
    requests = [options(scene) for scene in scenes]
    if device.type == "cuda":
        from acemusic.backend.pytorch.lm_nanovllm import AceMusicFlashNanoVLLMLM

        lm = AceMusicFlashNanoVLLMLM(root / "lm", device=device, dtype="bfloat16")
    else:
        from acemusic.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM

        # Expand the BF16 weights once for CPUs without native BF16 arithmetic.
        lm = AceMusicFlashTransformersLM(root / "lm", device=device, dtype="float32")
        lm.model.register_forward_pre_hook(_transformers_cache, with_kwargs=True)
    plans = []
    try:
        with TemporaryDirectory() as directory:
            for request in requests:
                state = None

                def observe(event, **data):
                    nonlocal state
                    if event == "checkpoint":
                        state = data["state"]
                    elif event == "stage_end":
                        print(f"ACE {data['stage']} finished in {data['seconds']:.1f}s"
                              f" ({data['tokens']} tokens)", file=sys.stderr, flush=True)

                result = lm.run(
                    {"options": request, "cancel": str(Path(directory) / "cancel")}, observe
                )
                if (result["status"] != "complete" or not state or not state.get("lm_complete")
                        or not state.get("music_tokens") or not state.get("condition")):
                    raise RuntimeError("ACE language model did not finish the song plan")
                plans.append(dict(
                    music_tokens=state["music_tokens"], condition=state["condition"],
                    seed=request["seed"],
                ))
    finally:
        lm.close()
        del lm
        release(device)
    return plans


def load_dit(root, device):
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT

    dit = AceMusicFlashDiT(root / "dit", device)
    projections(dit.model)
    return dit


def generate(dit, song):
    """Use the released whole-song route and its 15-interval AB3 solver."""
    latent, _ = dit.generate(
        song["music_tokens"], song["condition"], torch.empty((0, 128)),
        seed=song["seed"], steps=15, sampler="ab3", full_context=True,
    )
    if latent.shape != (len(song["music_tokens"]), 128) or not latent.isfinite().all():
        raise ValueError("ACE returned invalid audio latents")
    return latent


def decode(root, device, latent, output):
    from acemusic.audio_output import FORMATS, write_audio
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
    import numpy as np
    import soundfile as sf

    kind = output.suffix[1:].lower()
    if kind not in FORMATS:
        raise ValueError("Choose a WAV, FLAC or MP3 output")
    decoder = AceMusicFlashAudioDecoder(root / "decoder", device)
    pcm = decoder.decode(latent).float().cpu().numpy()
    if (pcm.shape != (len(latent) * 1920, 2) or not np.isfinite(pcm).all()
            or not np.any(pcm)):
        raise ValueError("ACE returned invalid or silent stereo audio")
    with TemporaryDirectory(dir=output.parent) as staging:
        path = Path(staging) / output.name
        write_audio(pcm, path, kind)
        info = sf.info(path)
        if info.samplerate != 48000 or info.channels != 2 or not info.frames:
            raise ValueError("ACE audio could not be encoded as 48 kHz stereo")
        path.replace(output)
    return len(pcm)
