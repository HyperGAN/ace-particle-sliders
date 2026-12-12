"""Exercise the real slider, trainer, resume and serving paths on a tiny frozen tower."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ace_sliders import MODEL, assets, merge, native, train
from ace_sliders.response import Pair, audio_hidden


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


def test_train_resume_and_render(small, tmp_path):
    request = dict(operation=operation(), output_dir=str(tmp_path))
    probe = torch.rand(1, 4, 16)
    original = small(probe)
    result = train.fit(request, tmp_path, torch.device("cpu"))
    assert result["format"] == "particle" and result["polarity"] == "unipolar"
    path = tmp_path / result["adapter"]
    receipt = json.loads((tmp_path / result["manifest"]).read_text())
    assert assets.digest(path) == receipt["adapter_sha256"]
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
