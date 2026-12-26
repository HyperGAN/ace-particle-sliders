"""Exercise the real slider, trainer, resume and serving paths on a tiny frozen tower."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file
from particle_slider_merging.task import merge as merge_task
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from particle_sliders.lifecycle import SessionConfig, read_packet

from ace_sliders import MODEL, assets, merge, native, train
from ace_sliders.response import Pair, audio_hidden


@torch.inference_mode()
def test_transformers_planner_retains_the_prefix_during_decode():
    from transformers import DynamicCache, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=100, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, intermediate_size=32, max_position_embeddings=128,
        layer_types=["full_attention", "full_attention"],
    )
    model = Qwen3_5ForCausalLM(config).eval()
    model.register_forward_pre_hook(native._transformers_cache, with_kwargs=True)
    full = torch.tensor([[1, 2, 3, 4, 5]])
    expected = model(input_ids=full, use_cache=False, logits_to_keep=1).logits
    cache = DynamicCache(config=config)
    model(input_ids=full[:, :-1], cache=cache, use_cache=True, logits_to_keep=1)
    assert cache.get_seq_length() == 4
    decoded = model(input_ids=full[:, -1:], cache=cache, use_cache=True, logits_to_keep=1)
    assert decoded.past_key_values is cache and cache.get_seq_length() == 5
    torch.testing.assert_close(decoded.logits, expected)


def operation(**changes):
    return dict(
        base_model=MODEL, negative_prompt="dry electric guitar", positive_prompt="jazz piano",
        neutral_prompt="a quiet groove",
        hyperparams=dict(training_formulation="particle-joint2-r16-v1", steps=2, seed=5, **changes),
    )


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(16, 2048, bias=False)

    def forward(self, x, *, audio_start):
        return self.projection(x)


class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = Tower()
        self.eval().requires_grad_(False)

    def forward(self, x):
        return self.transformer(x, audio_start=1)


@pytest.fixture
def small(monkeypatch):
    torch.manual_seed(5)
    model = Frozen()
    targets = {"transformer.projection": (16, 2048)}
    for module in (native, merge):
        monkeypatch.setattr(module, "TARGETS", targets)

    def plans(directory, *args):
        (directory / "plans.json").write_text("[0, 1, 2]")
        return range(3)

    def paired(dit, i, *_):
        x = torch.randn(1, 4, 16, generator=torch.Generator().manual_seed(12 + i))
        neutral = audio_hidden(model, (x,), 2)
        assert torch.equal(neutral, model(x)[:, 1:3].mean(1))
        return [Pair((x,), 2, audio_hidden(model, (x + 0.75,), 2), neutral)]

    monkeypatch.setattr(train, "song_plans", plans)
    monkeypatch.setattr(native, "load_dit", lambda *_: SimpleNamespace(model=model))
    monkeypatch.setattr(train, "teachers", paired)
    return model


def test_progress_follows_updates_and_resumes_from_the_checkpoint(small, tmp_path, monkeypatch):
    events = []
    write = train.atomic_json

    def record(path, content):
        write(path, content)
        if path.name == "progress.json":
            event = json.loads(path.read_text())
            assert event == dict(phase=event["phase"], step=event["step"], total_steps=2)
            events.append((event["phase"], event["step"]))

    monkeypatch.setattr(train, "atomic_json", record)
    request = {"output_dir": str(tmp_path), "operation": operation()}
    train.fit(request, tmp_path, torch.device("cpu"))
    assert events == [
        ("planning", 0), ("teachers", 0), ("fitting", 0), ("fitting", 1),
        ("fitting", 2), ("calibrating", 2), ("exported", 2),
    ]
    events.clear()
    (tmp_path / "run/progress.json").write_text('{"step": 999}')
    train.fit(request, tmp_path, torch.device("cpu"))
    assert events[2:] == [("fitting", 2), ("calibrating", 2), ("exported", 2)]


def test_train_resume_and_render(small, tmp_path, monkeypatch):
    sweeps = []
    tune = train.tune

    def inspect(host, held_out):
        assert len(held_out) == 1
        sweeps.append({name: value.clone() for name, value in host.slider.state_dict().items()})
        return tune(host, held_out)

    monkeypatch.setattr(train, "tune", inspect)
    request = dict(operation=operation(), output_dir=str(tmp_path))
    probe = torch.rand(1, 4, 16)
    original = small(probe)
    result = train.fit(request, tmp_path, torch.device("cpu"))
    assert result["format"] == "particle" and result["polarity"] == "unipolar"
    path = tmp_path / result["adapter"]
    receipt = json.loads((tmp_path / result["manifest"]).read_text())
    assert assets.digest(path) == receipt["adapter_sha256"]
    proof = verify_receipt(path)
    full = path.with_name("training.pt")
    assert receipt["export_v2"] == proof and proof["training_sha256"] == assets.digest(full)
    assert receipt["config"]["options"]["export_policy"] == proof["policy"] == EXPORT_V2
    assert proof["report"]["num_examples"] == proof["report"]["num_groups"] == 2
    weights = read_packet(full)["payload"]["game"]["network"]
    delivered = load_file(path)
    assert all(torch.equal(sweeps[0][key], value) for key, value in delivered.items())
    assert {key for key in weights if not torch.equal(weights[key], delivered[key])} == {
        "adapters.transformer-projection.up.weight",
    }
    with safe_open(path, framework="pt") as f:
        header = f.metadata()
    assert "TimeDomain" in header["NOTICE"] and "https://acemusic.ai" in header["README.md"]
    assert "Acceptable Use Policy" in header["LICENSE-ACE-MUSIC"]
    with pytest.raises(ValueError, match="receipt differ"):
        merge.validate_receipt(header, dict(receipt, steps=3), receipt["adapter_sha256"])
    with pytest.raises(ValueError, match="receipt differ"):
        merge.validate_receipt(header, receipt, "a" * 64)
    with pytest.raises(ValueError, match="export receipt"):
        merge.validate_receipt(header, dict(receipt, export_v2=dict(proof, sha256="0" * 64)), assets.digest(path))
    assert receipt["steps"] == 2 and receipt["calibration"]["alpha"] > 0
    # Previous ACE releases keep loading with their recorded geometry and receipt version.
    from particle_sliders import joint2
    for prior in ("0.18.0", "0.18.1", "0.19.0", "0.19.1", "0.20.0"):
        prior_formulation = joint2.geometry(pg_version=prior)
        previous = dict(json.loads(header["audio_slider"]), pg_version=prior, formulation=prior_formulation)
        previous_header = dict(header, audio_slider=json.dumps(previous))
        merge.validate_receipt(
            previous_header,
            dict(receipt, pg_version=prior, shared_formulation=prior_formulation),
            receipt["adapter_sha256"],
        )
        with pytest.raises(ValueError, match="receipt differ"):
            merge.validate_receipt(previous_header, receipt, receipt["adapter_sha256"])
    with pytest.raises(ValueError, match="joint2 RAW"):
        merge._record(dict(header, audio_slider=json.dumps(dict(json.loads(header["audio_slider"]), pg_version="0.17.0"))))
    assert merge.identity(path, MODEL)["base"] == native.IDENTITY
    with pytest.raises(ValueError):
        merge.identity(path, "another-model")
    with merge.rack(small, path, 0):
        assert torch.equal(original, small(probe))
    with merge.rack(small, path, 1):
        expected = small(probe)
        assert not torch.equal(original, expected)
    assert torch.equal(original, small(probe))
    # Two signed contributions acting on the same layer add to a single dose.
    other = tmp_path / "second.safetensors"
    other.write_bytes(path.read_bytes())
    fused = tmp_path / "union.safetensors"
    info = merge_task(MODEL, [(path, 1.5), (other, -0.5)], fused)
    assert info["method"] == "exact_native_union"
    with merge.rack(small, fused, 1):
        torch.testing.assert_close(expected, small(probe))
    assert torch.equal(original, small(probe))
    assert all(not p.requires_grad and p.grad is None for p in small.parameters())
    train.fit(request, tmp_path, torch.device("cpu"))
    assert len(sweeps) == 1 and verify_receipt(path) == proof
    with merge.rack(small, path, 1):
        assert torch.equal(expected, small(probe))
    original_full = full.read_bytes()
    full.write_bytes(original_full + b"changed")
    with pytest.raises(ValueError, match="export receipt"):
        train.fit(request, tmp_path, torch.device("cpu"))
    full.unlink()
    with pytest.raises(ValueError, match="FULL checkpoint"):
        train.fit(request, tmp_path, torch.device("cpu"))
    assert not full.exists() and len(sweeps) == 1
    full.write_bytes(original_full)
    path.with_suffix(".safetensors.export-v2.json").write_text(json.dumps(dict(proof, sha256="0" * 64)))
    with pytest.raises(ValueError, match="receipt"):
        train.fit(request, tmp_path, torch.device("cpu"))


def test_unmarked_ace_full_continues_without_new_export_provenance(small, tmp_path):
    directory = tmp_path / "run"
    directory.mkdir()
    device = torch.device("cpu")
    op = operation()
    steps, seed, pair = train.settings(op)
    songs = train.song_plans(directory, tmp_path, device, pair, seed)
    rows = [r for i in songs[:-1] for r in train.teachers(None, i, *pair)]
    config = SessionConfig(
        MODEL, "studio-ace-dit-v1", device=str(device), revision=assets.REVISION,
        steps=steps, seed=seed, batch=2, formulation=train.joint2.PROFILE,
        pg_source_profile=train.audio.SOURCE, penalty_input_domain="continuous",
        base_precision="bfloat16", pair=pair, plans_sha256=assets.digest(directory / "plans.json"),
    )
    full = directory / "training.pt"
    with train.BACKEND.open(config, model=small, rows=rows) as session:
        session.train(stop_after=1)
        session.checkpoint(full)
    result = train.fit(dict(operation=op, output_dir=str(tmp_path)), tmp_path, device)
    assert "export_v2" not in json.loads((tmp_path / result["manifest"]).read_text())
    raw = tmp_path / result["adapter"]
    assert not raw.with_suffix(".safetensors.export-v2.json").exists()
    original = read_packet(full)["payload"]["game"]["network"]
    assert all(torch.equal(original[k], v) for k, v in load_file(raw).items())


@pytest.mark.parametrize("change", [dict(rank=4), dict(lr=.01), dict(batch_size=3),
                                    dict(adapter_type="lora"), dict(precision="fp16")])
def test_reject_incompatible_recipe(change):
    with pytest.raises(ValueError):
        train.settings(operation(**change))


def test_locked_coverage():
    assert set(assets.WEIGHTS) <= assets.FILES.keys()
    assert "lm/loop/config.json" in assets.FILES
    assert len(native.TARGETS) == 24
    assert {int(name.split(".")[2]) for name in native.TARGETS} == set(native.LAYERS)


def test_verify_rejects_extra_shards_loop_state_and_corruption(tmp_path, monkeypatch):
    lm = tmp_path / "lm"
    loop = lm / "loop"
    loop.mkdir(parents=True)
    file = lm / "model.safetensors"
    file.write_bytes(b"weight")
    monkeypatch.setattr(assets, "FILES", {"lm/model.safetensors": assets.digest(file)})
    monkeypatch.setattr(assets, "WEIGHTS", {"lm/model.safetensors": 6})
    assert assets.verify(tmp_path) == tmp_path
    for extra in [lm / "other.safetensors", loop / "initial_state.safetensors"]:
        extra.touch()
        with pytest.raises(ValueError):
            assets.verify(tmp_path, full=False)
        extra.unlink()
    file.write_bytes(b"change")
    with pytest.raises(ValueError, match="Wrong ACE checkpoint"):
        assets.verify(tmp_path)
    file.write_bytes(b"short")
    with pytest.raises(ValueError, match="Incomplete ACE weights"):
        assets.verify(tmp_path, full=False)


def test_reject_wrong_model_or_runtime_options_before_loading():
    with pytest.raises(ValueError, match="Expected ace"):
        assets.runtime({"model": "yue2-3b"})
    with pytest.raises(ValueError, match="Unknown ACE"):
        assets.runtime({"model": MODEL, "options": {"revision": "main"}})
    with pytest.raises(ValueError):
        native.options({"prompt": "music", "duration_sec": float("nan")})
    with pytest.raises(ValueError):
        native.options({"prompt": "music", "seed": True})


def test_music_vibe_binds_heard_plans_and_exports_native_checkpoints(small, tmp_path, monkeypatch):
    from particle_sliders import calibration, joint2_audio
    from particle_sliders_vibe import write_json
    from ace_sliders import vibe

    def clip(caption, code):
        return {"semantic": dict(seed=27, music_tokens=[code], condition={"caption": caption})}

    selected = [dict(case={"seed": 27}, neutral=clip("plain guitar", 0),
                     winner=dict(positive=clip("brushed drums", 1)))]
    monkeypatch.setattr(assets, "runtime", lambda _: (tmp_path, torch.device("cpu")))
    recorded = []

    def prepare(dit, song, neutral, positive):
        recorded.append((song["music_tokens"][0], neutral, positive))
        return train.teachers(dit, song["music_tokens"][0], neutral, positive)

    monkeypatch.setattr(vibe, "teachers", prepare)
    host = vibe.host({"model_dir": str(tmp_path), "device": "cpu"})
    rows = host.rows(selected)
    write_json(tmp_path / "fit-inputs.json", {"rows": rows})
    events = []
    checkpoints = host.fit(tmp_path, rows, 2, 27, lambda *args: events.append(args))
    assert [row["step"] for row in checkpoints] == [1, 2]
    proof = verify_receipt(tmp_path / checkpoints[-1]["path"])
    assert proof["sha256"] == checkpoints[-1]["sha256"]
    assert proof["report"]["num_groups"] == 1
    assert recorded == [(0, "plain guitar", "brushed drums"), (1, "plain guitar", "brushed drums")]
    assert ("fit", "Trained 2 of 2 updates") in events
    raw = tmp_path / checkpoints[0]["path"]
    assert joint2_audio.read_record(raw)["completed_steps"] == 1
    with pytest.raises(ValueError, match="Calibrated alpha"):
        merge.identity(raw, MODEL)
    probe = torch.randn(1, 4, 16)
    for i, (alpha, gain, fresh) in enumerate([(0.5, 0.4, 0.2), (0.25, 0.0, 0.0), (0.75, -0.4, -0.1)]):
        fields = calibration.calibrate(alpha, method="music-development-search", gain=gain, sweep=[[alpha, gain]],
                                       intact=True, confirmation="passed", confirmation_gain=fresh)
        released = calibration.stamp(raw, tmp_path / f"release-{i}.safetensors", fields)
        assert merge.identity(released, MODEL)["model"] == MODEL
        with safe_open(str(released), framework="pt") as file:
            assert "LICENSE-ACE-MUSIC" in file.metadata()
            assert merge._record(file.metadata())[1] == fields
        with joint2_audio.load_slider(raw, native.projections(small), MODEL, native.IDENTITY) as slider:
            with slider.scaled(alpha):
                expected = small(probe)
        with merge.rack(small, released, 1.0):
            assert torch.equal(small(probe), expected)
    fields = calibration.calibrate(.5, method="music-development-only", gain=.3, intact=True,
                                   sweep=[[.25, 0], [.5, .3], [.75, .1], [1., None]])
    preview = calibration.stamp(raw, tmp_path / "preview.safetensors", fields)
    assert merge.identity(preview, MODEL)["model"] == MODEL
    with joint2_audio.load_slider(raw, native.projections(small), MODEL, native.IDENTITY) as slider:
        with slider.scaled(.5):
            expected = small(probe)
    with merge.rack(small, preview, 1.0):
        assert torch.equal(small(probe), expected)
    wrong = calibration.stamp(raw, tmp_path / "wrong.safetensors", dict(fields, alpha=.75))
    with pytest.raises(ValueError, match="best intact"):
        merge.identity(wrong, MODEL)
    assert host.fit(tmp_path, rows, 2, 27, lambda *_: None) == checkpoints
    assert len(recorded) == 2
    selected[0]["neutral"]["semantic"]["seed"] = 7
    with pytest.raises(ValueError, match="matched"):
        host.rows(selected)


@pytest.mark.parametrize("field, value", [
    ("confirmation", "failed"), ("confirmation", "mixed"), ("intact", False),
    ("gain", None), ("gain", False), ("gain", -1.01), ("gain", 1.01), ("gain", float("nan")),
    ("confirmation_gain", None), ("confirmation_gain", True), ("confirmation_gain", -1.01),
    ("confirmation_gain", 1.01), ("confirmation_gain", float("inf")), ("confirmation_gain", "0"),
    ("sweep", [[0.5, 0.2]]),
])
def test_music_vibe_rejects_invalid_or_unconfirmed_dose(field, value):
    from particle_sliders import calibration, joint2, joint2_audio
    fields = calibration.calibrate(0.5, method="music-development-search", gain=0.3, sweep=[[0.5, 0.3]],
                                   intact=True, confirmation="passed", confirmation_gain=-0.1)
    fields["alpha_detail"][field] = value
    if field == "gain":
        fields["alpha_detail"]["sweep"][0][1] = value
    record = dict(format=joint2_audio.FORMAT, model=MODEL, base=native.IDENTITY, targets=list(native.TARGETS),
                  pg_version=joint2.PG_VERSION, formulation=joint2.geometry(), completed_steps=2,
                  pg_sources_sha256="0" * 64, init_receipt_sha256="0" * 64, **fields)
    with pytest.raises(ValueError):
        merge._record({"audio_slider": json.dumps(record)})
