"""CPU checks for the ACE sampler on the shared core (no torch, no GPU).

The torch modules (``native``, ``merge``, ``merge_sample``) are replaced by
fakes that apply each slider's own alpha, as the real racks do. Everything
before them is real: slider resolution, union expansion, calibration, header
checks and the split into planner and renderer racks.

These tests need ``particle_sliders.sampling`` (core 105b6804 or later). The
product still pins core 9700a8ef, which predates it, so CI skips them until
the pin moves.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tomllib
import types

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
pytest.importorskip("particle_slider_merging")
pytest.importorskip("particle_sliders.sampling")
from safetensors.numpy import save_file  # noqa: E402

from particle_sliders.calibration import calibrate, load_calibration  # noqa: E402
from particle_sliders.sampling import RequestError, registry  # noqa: E402
from particle_sliders.sampling.hub import Hub  # noqa: E402
from particle_sliders.sampling.runner import Runner  # noqa: E402

from ace_sliders import assets, sampler as ace  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def renderer_slider(path, value=1.0, *, alpha=1.0, model=ace.MODEL, base=None, drop=None, dtype=np.float32):
    record = dict(format=ace.RENDERER_FORMAT, model=model, base=base or ace.RENDERER_IDENTITY,
                  targets=list(ace.TARGETS), formulation="joint2-geometry", completed_steps=1600)
    if alpha is not None:
        record.update(calibrate(alpha, method="held-out-dit-response-v1"))
    tensors = {"particles": np.full((4, 2), value, np.float32)}
    for target, (width_in, width_out) in ace.TARGETS.items():
        key = "adapters." + target.replace(".", "-")
        tensors[key + ".down.weight"] = np.full((1, width_in), value, dtype)
        tensors[key + ".up.weight"] = np.zeros((width_out, 1), np.float32)
    if drop:
        del tensors[drop]
    save_file(tensors, str(path), metadata={"audio_slider": json.dumps(record, sort_keys=True)})
    return path


def planner_slider(path, value=1.0, *, alpha=1.0, recipe=None):
    record = dict(format=ace.PLANNER_FORMAT, model=ace.MODEL, formulation=ace.PLANNER_FORMULATION,
                  base=ace.PLANNER_IDENTITY, recipe=recipe or ace.PLANNER_RECIPE, completed_steps=400)
    if alpha is not None:
        record.update(calibrate(alpha, method="music-development-search"))
    save_file({"plan.weight": np.full((4, 4), value, np.float32)}, str(path),
              metadata={"audio_slider": json.dumps(record, sort_keys=True)})
    return path


class Native:
    """Fakes of ace_sliders.native, merge and merge_sample. Doses = strength x own alpha."""

    def __init__(self):
        self.calls = []

    @staticmethod
    def doses(leaves, amount=1.0):
        return sorted((Path(p).name, round(w * amount * load_calibration(p).alpha, 9)) for p, w in leaves)

    def modules(self):
        native = types.SimpleNamespace(
            options=lambda scene: {"caption": scene["prompt"], "lyrics": scene.get("lyrics", ""),
                                   "seed": scene["seed"], "duration": scene["duration_sec"]},
            plan=lambda root, device, scenes: self.plan(scenes),
            release=lambda device: self.calls.append(("release", device)),
            load_dit=lambda root, device: types.SimpleNamespace(model="dit"),
            generate=lambda dit, song: {"latent": song},
            decode=self.decode,
        )
        merge = types.SimpleNamespace(renderer_rack=self.renderer_rack)
        merge_sample = types.SimpleNamespace(_plan=self.planner_plan)
        return {"ace_sliders.native": native, "ace_sliders.merge": merge,
                "ace_sliders.merge_sample": merge_sample}

    def plan(self, scenes):
        (scene,) = scenes
        self.calls.append(("plan", scene))
        return [{"seed": scene["seed"], "route": "native"}]

    def planner_plan(self, root, device, options, planners, amount):
        self.calls.append(("planner", options, self.doses(planners, amount)))
        return {"seed": options["seed"], "route": "planner"}

    @contextmanager
    def renderer_rack(self, model, leaves):
        self.calls.append(("renderer", self.doses(leaves)))
        yield

    def decode(self, root, device, latent, output):
        Path(output).write_bytes(b"ID3 fake")
        self.calls.append(("decode", latent["latent"]["route"], Path(output).suffix))
        return 96000

    def kinds(self):
        return [call[0] for call in self.calls]

    def first(self, kind):
        return next(call for call in self.calls if call[0] == kind)


@pytest.fixture
def native(monkeypatch, tmp_path):
    fake = Native()
    for name, module in fake.modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    runtime_calls = []

    def runtime(request, *, probe=False):
        runtime_calls.append(dict(request, probe=probe))
        return tmp_path / "ckpt", "cuda:0"

    monkeypatch.setattr(assets, "runtime", runtime)
    monkeypatch.setenv("ACE_MUSIC_MODEL_DIR", str(tmp_path / "ckpt"))
    fake.runtime_calls = runtime_calls
    return fake


@pytest.fixture
def runner(tmp_path):
    return Runner(ace.AceSampler(), output_dir=tmp_path / "out")


def request(*sliders, seed=7, **options):
    return {"schema": "particle-slider-sample-v1", "model": ace.MODEL, "prompt": "lofi piano, rain",
            "seed": seed, "sliders": list(sliders), "options": {"duration_sec": 12, **options}}


def test_entry_point_and_pins():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["entry-points"]["particle_sliders.samplers"] == {
        "ace-music-v1-flash": "ace_sliders.sampler:AceSampler"}
    # The legacy merge backend stays registered alongside the sampler.
    assert project["entry-points"]["particle_sliders.merge_backends"] == {
        "ace-music-v1-flash": "ace_sliders.merge:merge"}


def test_describe_through_the_registry_and_hub(monkeypatch):
    monkeypatch.setattr(registry, "_extra", {ace.MODEL: ace.AceSampler})
    (info,) = Hub(models=(ace.MODEL,)).describe()
    assert info["model"] == ace.MODEL and info["modality"] == "audio"
    assert info["composition"] == "rack" and info["merge_modes"] == ["exact"]
    assert info["outputs"] == ["mp3", "flac", "wav"] and info["comfyui"] == "plugin"
    assert info["links"]["code"] == "https://github.com/HyperGAN/ace-particle-sliders"
    assert info["links"]["service"] == "https://github.com/255BITS/ace-music-sampler"
    assert info["links"]["model"] == "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"
    assert any("Particle Slider Sample" in note for note in info["notes"])
    assert registry.open_sampler("ace").info.model == ace.MODEL


def test_header_validation(tmp_path):
    sampler = ace.AceSampler()
    cohort = {"model": ace.MODEL, "revision": assets.REVISION}
    assert sampler.validate_adapter(renderer_slider(tmp_path / "r.safetensors"), ace.MODEL) == cohort
    # Planner and renderer sliders share one cohort: an exact union may mix them.
    assert sampler.validate_adapter(planner_slider(tmp_path / "p.safetensors"), ace.MODEL) == cohort
    assert ace.slider_kind(tmp_path / "p.safetensors") == "planner"
    with pytest.raises(ValueError, match="only be used with"):
        sampler.validate_adapter(tmp_path / "r.safetensors", "yue2-3b")
    cases = {
        "trained on": renderer_slider(tmp_path / "m.safetensors", model="yue2-3b"),
        "another ACE DiT": renderer_slider(tmp_path / "b.safetensors", base={"revision": "old"}),
        "missing the branch": renderer_slider(
            tmp_path / "d.safetensors", drop="adapters.transformer-layers-3-self_attn-q_proj.up.weight"),
        "FP32": renderer_slider(tmp_path / "h.safetensors", dtype=np.float16),
        "alpha": renderer_slider(tmp_path / "u.safetensors", alpha=None),
        "another ACE planner": planner_slider(tmp_path / "q.safetensors", recipe={"rank": 8}),
    }
    for message, path in cases.items():
        with pytest.raises(ValueError, match=message):
            sampler.validate_adapter(path, ace.MODEL)
    (tmp_path / "junk.safetensors").write_bytes(b"not a header")
    with pytest.raises(ValueError):
        sampler.validate_adapter(tmp_path / "junk.safetensors", ace.MODEL)
    save_file({"w": np.zeros(2, np.float32)}, str(tmp_path / "bare.safetensors"))
    with pytest.raises(ValueError, match="no audio_slider"):
        sampler.validate_adapter(tmp_path / "bare.safetensors", ace.MODEL)


def test_base_render_uses_the_native_planner(runner, native):
    receipt = runner.sample(request())
    assert native.first("plan")[1] == {"prompt": "lofi piano, rain", "lyrics": "", "seed": 7, "duration_sec": 12}
    assert native.first("renderer") == ("renderer", [])
    assert native.first("decode") == ("decode", "native", ".mp3")
    assert receipt["route"] == "base" and receipt["rack"] == [] and receipt["duration_sec"] == 2.0
    assert receipt["sample_rate"] == 48000 and Path(receipt["output"]).is_file()


def test_renderer_slider_plays_at_strength_times_alpha(runner, native, tmp_path):
    slider = renderer_slider(tmp_path / "r.safetensors", alpha=0.5)
    receipt = runner.sample(request(f"{slider}:2", format="flac"))
    assert native.first("renderer") == ("renderer", [("r.safetensors", 1.0)])
    assert "planner" not in native.kinds() and receipt["route"] == "renderer"
    assert receipt["rack"][0]["dose"] == 1.0 and native.first("decode")[2] == ".flac"


def test_mixed_rack_doses_reach_both_native_racks(runner, native, tmp_path):
    p = planner_slider(tmp_path / "p.safetensors", alpha=0.75)
    r = renderer_slider(tmp_path / "r.safetensors", alpha=2.0)
    receipt = runner.sample(request(f"{p}:2", f"{r}:-0.5", lyrics="[verse]\nla"))
    planner = native.first("planner")
    assert planner[2] == [("p.safetensors", 1.5)] and planner[1]["lyrics"] == "[verse]\nla"
    assert native.first("renderer") == ("renderer", [("r.safetensors", -1.0)])
    assert native.kinds() == ["planner", "release", "renderer", "release", "decode"]
    assert receipt["route"] == "planner+renderer" and receipt["formulation"] == ace.PLANNER_FORMULATION
    assert sorted(leaf["dose"] for leaf in receipt["rack"]) == [-1.0, 1.5]


def test_saved_exact_merge_plays_like_its_rack(runner, native, tmp_path):
    p = planner_slider(tmp_path / "p.safetensors", alpha=0.75)
    r = renderer_slider(tmp_path / "r.safetensors", alpha=2.0)
    merged = runner.merge([f"{p}:2", f"{r}:-0.5"])
    assert merged["mode"] == "exact" and merged["leaf_count"] == 2
    runner.sample(request(f"{merged['output']}:1"))
    assert native.first("planner")[2] == [("p.safetensors", 1.5)]
    assert native.first("renderer") == ("renderer", [("r.safetensors", -1.0)])
    native.calls.clear()
    runner.sample(request(f"{merged['output']}:0.5", seed=8))
    assert native.first("planner")[2] == [("p.safetensors", 0.75)]
    assert native.first("renderer") == ("renderer", [("r.safetensors", -0.5)])


def test_merge_refuses_a_foreign_slider(runner, tmp_path):
    a = renderer_slider(tmp_path / "a.safetensors")
    other = renderer_slider(tmp_path / "o.safetensors", base={"revision": "old"})
    with pytest.raises((ValueError, RequestError), match="another ACE DiT"):
        runner.merge([str(a), str(other)])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_uncalibrated_sliders_are_refused(runner, native, tmp_path):
    legacy = renderer_slider(tmp_path / "l.safetensors", alpha=None)
    with pytest.raises(RequestError, match="calibrated sliders only"):
        runner.sample(request(str(legacy)))
    assert "renderer" not in native.kinds()


def test_bad_requests_are_refused_before_loading(runner, native):
    for bad in ({"tempo": 3}, {"duration_sec": 0}, {"duration_sec": 601}, {"lyrics": 4}, {"format": "ogg"}):
        with pytest.raises(RequestError):
            runner.sample({**request(), "options": bad})
    with pytest.raises(RequestError):
        runner.sample({**request(), "negative_prompt": "drums"})
    assert native.calls == [] and native.runtime_calls == []


def test_checkpoint_is_verified_once_from_the_environment(runner, native, monkeypatch, tmp_path):
    monkeypatch.setenv("ACE_MUSIC_DEVICE", "cuda:1")
    runner.sample(request())
    runner.sample(request(seed=8))
    assert native.runtime_calls == [{"model": ace.MODEL, "probe": False, "options": {
        "model_dir": str(tmp_path / "ckpt"), "device": "cuda:1"}}]
    light = ace.AceSampler(model_dir=tmp_path / "m", device="cpu", full_verify=False)
    light.runtime()
    assert native.runtime_calls[-1]["probe"] is True
    monkeypatch.delenv("ACE_MUSIC_MODEL_DIR")
    with pytest.raises(RequestError, match="ACE_MUSIC_MODEL_DIR"):
        ace.AceSampler().runtime()
    assert ace.AceSampler(model_dir="/m", device="cpu").model_dir == "/m"


def test_torch_constants_match_the_native_modules():
    pytest.importorskip("torch")
    from particle_sliders import joint2_audio

    from ace_sliders import native, planner

    assert ace.RENDERER_FORMAT == joint2_audio.FORMAT
    assert ace.TARGETS == native.TARGETS and ace.RENDERER_IDENTITY == native.IDENTITY
    assert (ace.PLANNER_FORMAT, ace.PLANNER_FORMULATION) == (planner.FORMAT, planner.FORMULATION)
    assert ace.PLANNER_IDENTITY == planner.IDENTITY and ace.PLANNER_RECIPE == planner.RECIPE
