"""Signed residuals, native calibration, OFF, and the two independent ACE stages."""

from types import SimpleNamespace

import pytest
import torch
from particle_slider_merging.task import merge as merge_task
from particle_slider_merging.union import open_union
from particle_sliders import calibration
from safetensors.torch import load_file, save_file

from ace_sliders import MODEL, merge, merge_sample, native, planner, planner_sample


def trained(tmp_path, name, alpha, scale):
    net = planner.PlannerSlider([scale, 1.0], "cpu")
    with torch.no_grad():
        net.branches.plan.up.weight.normal_(std=0.1)
    raw = tmp_path / f"{name}-raw.safetensors"
    planner.write_raw(raw, net, 42, "a" * 64)
    fields = calibration.calibrate(
        alpha, method="music-development-search", gain=0.5, intact=True,
        confirmation="passed", confirmation_gain=0.1,
        sweep=[[d, 0.5 if d == alpha else 0.0] for d in planner.DOSES],
    )
    return calibration.stamp(raw, tmp_path / f"{name}.safetensors", fields), net


@torch.no_grad()
def test_signed_union_replays_same_input_independent_calibrations_and_nested_strengths(tmp_path):
    torch.manual_seed(101)
    a, first = trained(tmp_path, "first", 0.25, 0.7)
    b, second = trained(tmp_path, "second", 0.75, 1.4)
    dest = tmp_path / "pair.safetensors"
    receipt = merge_task(MODEL, [(a, 1.5), (b, -0.5)], dest)
    assert receipt["method"] == merge.PLANNER_UNION and receipt["leaf_count"] == 2
    nested = tmp_path / "nested.safetensors"
    result = merge_task(MODEL, [(dest, -0.5), (a, 0.25)], nested)
    assert result["leaf_count"] == 3 and result["unique_files"] == 2
    x = torch.randn(4, planner.WIDTH)
    for path, weights in [(dest, (1.5, -0.5)), (nested, (-0.5, 0.25))]:
        with open_union(path, model=MODEL) as leaves:
            net = merge_sample.PlannerRack(leaves, "cpu")
        for amount in (0, -0.75, 1.0, 2.0):
            expected = x.clone()
            for slider, alpha, weight in zip([first, second], [0.25, 0.75], weights):
                expected += slider.edit(x, amount * weight * alpha) - x
            actual = net.edit(x, amount)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            assert torch.equal(x, actual) == (amount == 0)
        assert net.edit(x.bfloat16(), 1.0).dtype == torch.bfloat16


def test_planner_union_rejects_unreviewed_and_tampered_inputs(tmp_path):
    a, _ = trained(tmp_path, "first", 0.25, 1.0)
    forged = tmp_path / "forged.safetensors"
    tensors = load_file(a)
    tensors["particles"].add_(1)
    save_file(tensors, forged, metadata=calibration.read_header(a)["__metadata__"])
    for invalid in [tmp_path / "first-raw.safetensors", forged]:
        out = tmp_path / "bad.safetensors"
        with pytest.raises(ValueError):
            merge_task(MODEL, [(a, 1), (invalid, 0.5)], out)
        assert not out.exists()


def test_merged_sampler_runs_one_plan_and_releases_the_hook_before_render(tmp_path, monkeypatch):
    a, _ = trained(tmp_path, "first", 0.25, 1.0)
    b, _ = trained(tmp_path, "second", 0.5, 1.0)
    dest = tmp_path / "mix.safetensors"
    merge_task(MODEL, [(a, 1.0), (b, 0.5)], dest)
    hidden = torch.randn(1, planner.WIDTH)
    events = []

    class Runner:
        vocabulary = None

        def logits(self, x):
            return x

    runner = Runner()

    def run(job, observe):
        events.append("plan")
        assert not torch.equal(runner.logits(hidden), hidden)
        runner.vocabulary = [1]
        assert runner.logits(hidden) is hidden
        observe("checkpoint", state=dict(lm_complete=True, music_tokens=[1], condition=dict(lyrics="Hello")))
        return {"status": "complete"}

    lm = SimpleNamespace(loop_depth=2, runner=runner, run=run, close=lambda: events.append("close"))
    monkeypatch.setattr(planner_sample, "open_lm", lambda *_: lm)
    monkeypatch.setattr(native, "options", lambda scene: scene)
    monkeypatch.setattr(native, "load_dit", lambda *_: SimpleNamespace(model=object()))
    monkeypatch.setattr(native, "generate", lambda dit, song: events.append("render"))
    monkeypatch.setattr(native, "decode", lambda *_: 48000)
    request = dict(adapter=dest, output=tmp_path / "music.mp3", strength=0.5, scene=dict(lyrics="Hello", seed=4))
    receipt = merge_sample.render(request, tmp_path, torch.device("cpu"))
    assert events == ["plan", "close", "render"] and "logits" not in vars(runner)
    assert receipt["formulation"] == planner.FORMULATION and receipt["merge_method"] == merge.PLANNER_UNION
    with pytest.raises(ValueError):
        merge_sample.render(dict(request, music_candidate=True), tmp_path, torch.device("cpu"))
