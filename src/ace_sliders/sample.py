"""Render one song from a Studio JSON request on stdin."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys

from . import CREDIT
from .assets import runtime


def check():
    import soundfile as sf
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic.backend.pytorch.lm_nanovllm import AceMusicFlashNanoVLLMLM
    from acemusic.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM
    from .merge import rack

    if not all(map(callable, (AceMusicFlashAudioDecoder, AceMusicFlashDiT,
                              AceMusicFlashTransformersLM, AceMusicFlashNanoVLLMLM, rack))) or "MP3" not in sf.available_formats():
        raise RuntimeError("ACE Music needs its native modules and an MP3 encoder")


def render(request, root, device):
    from . import native
    from .merge import rack

    scene = request["scene"]
    strength = request.get("strength", 1.0)
    if type(strength) not in (float, int) or not math.isfinite(strength):
        raise ValueError("Expected a finite ACE slider strength")
    output = Path(request["output"])
    song, = native.plan(root, device, [scene])
    dit = native.load_dit(root, device)
    with rack(dit.model, request.get("adapter"), strength):
        latent = native.generate(dit, song)
    del dit
    native.release(device)
    frames = native.decode(root, device, latent, output)
    return dict(output=str(output), nsfw_level="safe", frames=frames, sample_rate=48000,
                duration_sec=frames / 48000, seed=song["seed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=CREDIT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        root, device = runtime(request, probe=args.check)
        check()
        result = {"ready": True} if args.check else render(request, root, device)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
