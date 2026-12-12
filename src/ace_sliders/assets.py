"""Pin the complete native BF16 path, including the loop injection mode."""

import hashlib
import json
from pathlib import Path

from . import MODEL

LOCK = json.loads(Path(__file__).with_name("model-lock.json").read_text())
REVISION = LOCK["revision"]
# The native planner uses neither the speculative drafter nor
# a quantized LM. It loads every safetensors shard in lm/, so reject extras.
WEIGHTS = {
    name: size
    for component in ("lm", "dit", "decoder")
    for name, size in LOCK["components"][component]["weights"].items()
}
FILES = {
    name: sha
    for name, sha in (LOCK["files_sha256"] | LOCK["weights_sha256"]).items()
    if name == "config.json" or name.startswith(("lm/", "dit/", "decoder/"))
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, *, full=True):
    root = Path(root).resolve(strict=True)
    if {p.name for p in (root / "lm").glob("*.safetensors")} != {"model.safetensors"}:
        raise ValueError("Expected exactly the pinned BF16 LM checkpoint")
    if (root / "lm/loop/initial_state.safetensors").exists():
        raise ValueError("Unexpected ACE loop state override")
    for name, expected in FILES.items():
        path = root / name
        if name in WEIGHTS and path.stat().st_size != WEIGHTS[name]:
            raise ValueError(f"Incomplete ACE weights: {name}")
        if (full or name not in WEIGHTS) and digest(path) != expected:
            raise ValueError(f"Wrong ACE checkpoint file: {name}")
    return root


def download(root):
    from huggingface_hub import snapshot_download

    snapshot_download(
        LOCK["model"], revision=REVISION, local_dir=root,
        allow_patterns=[*FILES, "LICENSE", "LICENSE-APACHE-2.0.txt"],
    )
    return verify(root)


def runtime(request, *, probe=False):
    """Keep all user text in the request. Only operator options select paths."""
    import os
    import torch

    if request.get("model") != MODEL:
        raise ValueError(f"Expected {MODEL}")
    options = request["options"]
    if set(options) - {"model_dir", "device"}:
        raise ValueError("Unknown ACE Music runtime option")
    device = torch.device(options.get("device", "cuda:0"))
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError("ACE Music requires a visible CUDA device")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("ACE Music requires BF16 support")
    elif device.type != "cpu":
        raise ValueError("Choose a CUDA device or CPU for ACE Music")
    # Pinned architecture and eager native modules for routed projections.
    os.environ.update(ACEMUSIC_LOOP_DEPTH="2", ACEMUSIC_COMPILE="0",
                      ACEMUSIC_NANOVLLM_BITS="16", ACEMUSIC_LOW_VRAM="0", ACEMUSIC_ENCODER_BITS="0", HF_HUB_OFFLINE="1")
    return verify(options["model_dir"], full=not probe), device
