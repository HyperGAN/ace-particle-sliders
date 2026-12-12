"""Exercise the real slider, trainer, resume and serving paths on a tiny frozen tower."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors import safe_open
from particle_slider_merging.task import merge as merge_task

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


def test_train_resume_and_render(small, tmp_path):
    request = dict(operation=operation(), output_dir=str(tmp_path))
    probe = torch.rand(1, 4, 16)
    original = small(probe)
    result = train.fit(request, tmp_path, torch.device("cpu"))
    assert result["format"] == "particle" and result["polarity"] == "unipolar"
    path = tmp_path / result["adapter"]
    receipt = json.loads((tmp_path / result["manifest"]).read_text())
    assert assets.digest(path) == receipt["adapter_sha256"]
    with safe_open(path, framework="pt") as f:
        header = f.metadata()
    assert "TimeDomain" in header["NOTICE"] and "https://acemusic.ai" in header["README.md"]
    assert "Acceptable Use Policy" in header["LICENSE-ACE-MUSIC"]
    with pytest.raises(ValueError, match="receipt differ"):
        merge.validate_receipt(header, dict(receipt, steps=3), receipt["adapter_sha256"])
    with pytest.raises(ValueError, match="receipt differ"):
        merge.validate_receipt(header, receipt, "a" * 64)
    assert receipt["steps"] == 2 and receipt["calibration"]["alpha"] > 0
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
    with merge.rack(small, path, 1):
        assert torch.equal(expected, small(probe))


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
