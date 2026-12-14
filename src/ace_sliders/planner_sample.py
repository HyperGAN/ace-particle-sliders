"""Private ACE music Vibe sampling with a learned pre-head planning residual."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from . import CREDIT, assets, native, planner


def open_lm(root, device):
    from acemusic.backend.pytorch.lm_nanovllm import AceMusicFlashNanoVLLMLM

    if device.type != "cuda":
        raise ValueError("The ACE planner adapter requires BF16 CUDA")
    return AceMusicFlashNanoVLLMLM(root / "lm", device=device, dtype="bfloat16")


def chat(caption, lyrics):
    from acemusic.lm import contract

    user = contract.prepare_user_prompt(caption, lyrics)
    return contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")


@torch.inference_mode()
def plan(lm, options, slider, strength, *, capture=False):
    checkpoint = None

    def observe(event, **data):
        nonlocal checkpoint
        if event == "checkpoint":
            checkpoint = data["state"]

    with TemporaryDirectory() as folder, planner.attach(lm, slider, strength):
        job = {"options": options, "cancel": str(Path(folder) / "cancel")}
        result = lm.run(job, observe)
    if (
        result.get("status") != "complete"
        or not checkpoint
        or not checkpoint.get("lm_complete")
        or not checkpoint.get("music_tokens")
        or not checkpoint.get("condition")
    ):
        raise ValueError("ACE did not finish the song plan")
    song = dict(
        music_tokens=checkpoint["music_tokens"], condition=checkpoint["condition"], seed=options["seed"]
    )
    if song["condition"].get("lyrics") != options["lyrics"]:
        raise ValueError("ACE song plan dropped the requested lyrics")
    if capture:
        # Preserve the exact accepted plan text. Reconstructing it from parsed
        # fields or drawing it a second time could train on a different song.
        text = checkpoint["plan"]
        prefix = chat(options["caption"], options["lyrics"])
        if not text or lm.encode(prefix + text + "\n\n") != checkpoint["prefix"]:
            raise ValueError("ACE music history differs from its planning prefix")
        song["plan_text"] = text
    return song


def render(request, root, device):
    strength = request.get("strength", 1.0)
    if type(strength) not in (int, float) or not math.isfinite(strength):
        raise ValueError("Expected a finite ACE slider strength")
    options = native.options(request["scene"])
    output = Path(request["output"])
    adapter = request.get("adapter")
    candidate = request.get("music_candidate") is True
    if candidate and (request.get("strict_music_vibe") is not True or not adapter):
        raise ValueError("Only a music Vibe strength comparison may load a RAW planner")
    capture = request.get("semantic_history") is True
    net = None
    alpha = 1.0
    if adapter:
        net, alpha, _ = planner.load(adapter, device, candidate=candidate)
    lm = open_lm(root, device)
    try:
        song = plan(lm, options, net, strength * alpha, capture=capture)
    finally:
        lm.close()
    del lm, net
    native.release(device)
    dit = native.load_dit(root, device)
    latent = native.generate(dit, song)
    del dit
    native.release(device)
    frames = native.decode(root, device, latent, output)
    return dict(
        output=str(output),
        nsfw_level="safe",
        frames=frames,
        sample_rate=48000,
        duration_sec=frames / 48000,
        seed=song["seed"],
        formulation=planner.FORMULATION,
        **({"semantic_history": song} if capture else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=CREDIT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        root, device = assets.runtime(request, probe=args.check)
        if args.check:
            from .sample import check

            check()
            if device.type != "cuda":
                raise ValueError("The ACE planner adapter requires BF16 CUDA")
            planner.PlannerSlider([1.0, 1.0], "cpu")
            result = {"ready": True, "formulation": planner.FORMULATION}
        else:
            result = render(request, root, device)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
