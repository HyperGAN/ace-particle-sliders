"""Play a private ACE planner union, optionally with renderer sliders."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from particle_slider_merging.union import open_union, strength
from particle_sliders import calibration

from . import MODEL, assets, merge, native, planner, planner_sample


class PlannerRack:
    """One logits hook, with independent residuals on the same unedited input."""

    def __init__(self, leaves, device):
        self.sources = []
        for path, weight in leaves:
            net, alpha, _ = planner.load(path, device)
            self.sources.append((net, strength(calibration.effective_dose(weight, alpha))))
        if not self.sources:
            raise ValueError("Expected a merged ACE planner slider")

    def edit(self, hidden, amount):
        # Accumulate the signed edits in FP32 before a single cast back to
        # the host precision. Chaining hooks would edit each router's input.
        source = hidden.float()
        delta = 0
        for net, weight in self.sources:
            scale = net.scales[0]
            delta = delta + net.shift(source / scale, "plan") * (amount * weight * scale)
        return (source + delta).to(hidden.dtype)


def _plan(root, device, options, planners, amount):
    rack = PlannerRack(planners, device)
    lm = planner_sample.open_lm(root, device)
    try:
        return planner_sample.plan(lm, options, rack, amount)
    finally:
        lm.close()


def render(request, root, device):
    if request.get("music_candidate") or request.get("semantic_history"):
        raise ValueError("Use individual ACE checkpoints for training comparisons")
    amount = strength(request.get("strength", 1.0))
    options = native.options(request["scene"])
    output = Path(request["output"])
    with open_union(request["adapter"], model=MODEL) as leaves:
        planners, renderers = [], []
        for path, weight in leaves:
            if merge.is_planner(path):
                planners.append((path, weight))
            elif amount:
                renderers.append((path, strength(weight * amount)))
        song = _plan(root, device, options, planners, amount)
        native.release(device)
        dit = native.load_dit(root, device)
        with merge.renderer_rack(dit.model, renderers):
            latent = native.generate(dit, song)
        del dit
    native.release(device)
    frames = native.decode(root, device, latent, output)
    return dict(
        output=str(output), nsfw_level="safe", frames=frames, sample_rate=48000,
        duration_sec=frames / 48000, seed=song["seed"], formulation=planner.FORMULATION,
        merge_method=merge.PLANNER_UNION,
    )


def main():
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        result = render(request, *assets.runtime(request))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
