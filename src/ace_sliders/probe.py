"""Fast Studio boot probe. The job itself rehashes every weight before loading."""

import argparse
from importlib.metadata import version
from importlib.util import find_spec
import json
import sys

from . import CREDIT, assets


def probe(request):
    import soundfile
    from safetensors import safe_open

    root, _ = assets.runtime(request, probe=True)
    for name in ("acemusic.backend.pytorch.dit", "acemusic.backend.pytorch.audio_decoder",
                 "acemusic.backend.pytorch.lm_transformers", "acemusic.backend.pytorch.lm_nanovllm",
                 "particle_sliders.joint2_audio",
                 "particle_slider_merging.union", "ace_sliders.sample", "ace_sliders.train"):
        if find_spec(name) is None:
            raise ImportError(f"Missing {name}")
    for package, expected in (("transformers", "5.20.0"), ("particlegan", "0.18.0"),
                              ("particle-sliders-core", "0.18.0"), ("torch", "2.13.0")):
        if version(package).split("+")[0] != expected:
            raise RuntimeError(f"Expected {package} {expected}")
    if "MP3" not in soundfile.available_formats():
        raise RuntimeError("Studio requires MP3 output")
    from .native import TARGETS
    for name in assets.WEIGHTS:
        with safe_open(str(root / name), framework="pt", device="cpu") as f:
            if not f.keys():
                raise ValueError(f"Empty checkpoint at {name}")
            if name == "dit/weights.safetensors":
                for site, (inputs, outputs) in TARGETS.items():
                    tensor = f.get_slice(f"model.{site}.weight")
                    if tensor.get_shape() != [outputs, inputs] or tensor.get_dtype() != "BF16":
                        raise ValueError(f"Wrong ACE projection at {site}")
    return dict(ready=True, training_formulation="particle-joint2-r16-v1", particlegan=version("particlegan"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=CREDIT)
    parser.parse_args()
    print(json.dumps(probe(json.load(sys.stdin))))


if __name__ == "__main__":
    main()
