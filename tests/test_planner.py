"""Offline coverage of the planner host, editable stage, training and calibrated replay."""

import json
from types import SimpleNamespace

import pytest
import torch
from particle_sliders import calibration, joint2
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe.music_judge import MUSIC_ONLY_RUBRIC
from particle_sliders_vibe.music_workflow import intact, music_calibration, pin, select_music_strength
from safetensors.torch import load_file, save_file

from ace_sliders import assets, planner, planner_fit, planner_sample, planner_targets, planner_training, vibe


def test_explicit_planner_host_identifies_the_surface_and_renderer(tmp_path):
    options = dict(model_dir=tmp_path)
    host = vibe.host(dict(options, formulation=planner.FORMULATION))
    assert host.identity["formulation"] == planner.FORMULATION
    assert host.identity["recipe"] == planner.RECIPE
    assert host.sample_module == "ace_sliders.planner_sample" and host.history
    assert "formulation" not in host.sample_options
    assert host.identity["response"]["surface"] == "ace-flash-loop2-normalized-lm-output-v1"
    assert host.identity["native_export"] == "calibrated-audio-v1"
    assert [p["sources_sha256"]["planner.py"] for p in host.previous_identities] == [
        "9d6d7e3e63ad6a3959a2d50d3e7997e1ec8ff5a144d69d7bd719c46687302ca1",
        "9db20cb821b040c23b586363c1b024a06dd876064cfcea2376644452ef270017",
        "f7c2906a85fc159f1f59d8d57a65e4743d7d02c58c6ad05e996cb6088bdbe8e4",
    ]
    files = host.identity["sources_sha256"]
    previous = host.previous_fit_identity["sources_sha256"]
    assert digest(previous) == "0151bb62520618e2e8680daf8fb6c13617a2464ed73bddc2efefc6e8df9540f3"
    assert {name for name in files if previous[name] != files[name]} == {"planner_fit.py"}
    for prior in host.previous_identities:
        assert {key for key in prior if prior[key] != host.identity[key]} == {"sources_sha256"}
        assert {name for name in files if prior["sources_sha256"][name] != previous[name]} == {"planner.py"}
    for key in ("revision", "response", "recipe", "sampler", "native_export"):
        assert vibe.previous_planner_products({**host.identity, key: "changed"}) == ()
    for changed in files:
        assert vibe.previous_planner_products(dict(host.identity, sources_sha256={**files, changed:"0" * 64})) == ()
    assert vibe.host(options).identity["formulation"] == joint2.PROFILE
    assert vibe.host(options).sample_module == "ace_sliders.sample"
    with pytest.raises(ValueError):
        vibe.host(dict(options, formulation=planner.FORMULATION, learning_rate=0.1))


def test_only_the_native_planning_head_is_edited_and_the_override_is_always_removed():
    class Runner:
        vocabulary = None

        def logits(self, hidden):
            return hidden

    runner = Runner()
    lm = SimpleNamespace(loop_depth=2, runner=runner)
    slider = SimpleNamespace(edit=lambda x, amount: x + amount)
    with planner.attach(lm, slider, 0):
        assert "logits" not in vars(runner)
    with pytest.raises(RuntimeError):
        with planner.attach(lm, slider, -0.25):
            assert runner.logits(5) == 4.5
            runner.vocabulary = [4, 5]
            assert runner.logits(5) == 5
            raise RuntimeError("interrupted")
    assert "logits" not in vars(runner)
    for invalid in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError), planner.attach(lm, slider, invalid):
            pass


def test_native_history_is_checked_before_training():
    opts = dict(lyrics="Quiet words", seed=13, caption="lead guitar")
    text = "<think>\ncaption: dry guitar\n</think>"
    prefix = planner_sample.chat(opts["caption"], opts["lyrics"]) + text + "\n\n"
    state = dict(
        lm_complete=True,
        music_tokens=[11, 3],
        plan=text,
        prefix=list(prefix),
        condition=dict(lyrics=opts["lyrics"], caption="dry guitar"),
    )

    def run(job, observe):
        assert job["options"] == opts
        observe("checkpoint", state=state)
        return {"status": "complete"}

    lm = SimpleNamespace(run=run, encode=list)
    song = planner_sample.plan(lm, opts, None, 0, capture=True)
    assert song["plan_text"] == text
    assert "plan_text" not in planner_sample.plan(lm, opts, None, 0)
    clip = dict(semantic=song, sha256="a" * 64)
    other = dict(
        semantic=dict(song, plan_text="caption: piano", condition=dict(song["condition"], caption="piano")),
        sha256="b" * 64,
    )
    selected = [
        dict(
            case=dict(lyrics="Quiet words\n", seed=13, neutral="lead guitar"),
            neutral=clip,
            winner=dict(caption="keys", positive=other),
        )
    ]
    (row,) = planner_targets.teacher_rows(selected)
    assert row["lyrics"] == opts["lyrics"] and row["takes"][0]["plan"] == text
    state["prefix"] = []
    with pytest.raises(ValueError, match="prefix"):
        planner_sample.plan(lm, opts, None, 0, capture=True)
    song["condition"]["lyrics"] = "other words"
    with pytest.raises(ValueError, match="lyrics"):
        planner_sample.plan(lm, opts, None, 0)
    with pytest.raises(ValueError, match="history"):
        planner_targets.teacher_rows(selected)


def test_teacher_prefix_alignment_and_augmented_sources(monkeypatch):
    calls = []

    def states(runner, prefix, target):
        calls.append((prefix, target))
        return torch.zeros(len(target), 8)

    monkeypatch.setattr(planner_targets, "_states", states)
    lm = SimpleNamespace(first=100, last=105, encode=lambda text: list(text.encode()), runner=object())
    row = dict(
        lyrics="test",
        takes=[dict(caption="a", plan="1" * 55, codes=[1, 2]), dict(caption="b", plan="22", codes=[3, 4])],
        sources=["c", "d"],
    )
    bank = planner_targets.capture_pair(lm, row)
    assert len(calls) == 10 and calls[0][1] == calls[1][1] == [49] * 55
    assert calls[0][0] != calls[1][0] and len(calls[2][1]) == 48
    assert calls[-2][1] == calls[-1][1] == [103, 104]
    assert calls[-2][0] == list((planner_sample.chat("a", "test") + "1" * 55 + "\n\n").encode())
    _, extra = planner_targets.expand([bank])
    assert len(extra["plan.0.1"]) == len(extra["plan.0.0"]) == 48
    row["takes"][0]["codes"] = [7]
    with pytest.raises(ValueError, match="code"):
        planner_targets.capture_pair(lm, row)


def prepare_fit(folder, width):
    folder.mkdir()
    rows = [{"seed": 7}]
    write_json(folder / "fit-inputs.json", dict(rows=rows))
    rng = torch.Generator().manual_seed(11)
    arrays = {}
    for h in range(2):
        for stage in planner.STAGES:
            key = f"0.{stage}.{h}."
            source = torch.randn(12, width, generator=rng).bfloat16()
            arrays[key + "0"] = source
            arrays[key + "1"] = source + 0.5
            arrays[key + "target"] = torch.randint(100, (12,), generator=rng)
            if stage == "plan":
                arrays[key + "variant"] = source - 0.2
    path = folder / "fit-targets.safetensors"
    save_file(arrays, path)
    write_json(folder / "fit-targets.json", dict(rows_sha256=digest(rows), targets=pin(folder, path)))
    return rows


def test_interrupted_and_uninterrupted_training_agree_and_bind_inputs(tmp_path, monkeypatch):
    width = 32
    monkeypatch.setattr(planner, "WIDTH", width)
    monkeypatch.setattr(planner_training, "WIDTH", width)
    table = torch.randn(120, width, generator=torch.Generator().manual_seed(314)).bfloat16()
    monkeypatch.setattr(planner_training, "projection", lambda *_: table)
    monkeypatch.setattr(assets, "runtime", lambda _: (tmp_path, torch.device("cpu")))

    def interrupt(stage, message):
        if message == "Trained 2 of 4 updates":
            raise InterruptedError()

    a, b = tmp_path / "resumed", tmp_path / "fresh"
    rows = prepare_fit(a, width)
    prepare_fit(b, width)
    with pytest.raises(InterruptedError):
        planner_fit.train(a, {}, rows, 4, 7, interrupt)
    assert (a / "fit/00002/receipt.json").is_file()
    with pytest.raises(ValueError, match="configuration"):
        planner_fit.train(a, {}, rows, 4, 8, interrupt)
    result = planner_fit.train(a, {}, rows, 4, 7, lambda *_: None)
    fresh = planner_fit.train(b, {}, rows, 4, 7, lambda *_: None)
    assert [r["step"] for r in result] == [1, 2, 3, 4]
    assert planner_fit.train(a, {}, rows, 4, 7, lambda *_: pytest.fail("retrained")) == result
    left = load_file(a / result[-1]["path"])
    right = load_file(b / fresh[-1]["path"])
    assert all(torch.equal(value, right[key]) for key, value in left.items())
    assert left["branches.plan.up.weight"].abs().sum() > 0
    assert read_json(a / "fit/config.json")["export_policy"] == EXPORT_V2
    for snapshot in result:
        raw = a / snapshot["path"]
        full = raw.with_name("training.pt")
        weights = torch.load(full, weights_only=True, map_location="cpu")["network"]
        delivered = load_file(raw)
        changed = {key for key in weights if not torch.equal(delivered[key], weights[key])}
        receipt = read_json(raw.with_name("receipt.json"))
        if snapshot["step"] < 4:
            assert not changed and "export_v2" not in receipt
        else:
            proof = verify_receipt(raw)
            assert proof == receipt["export_v2"]
            assert proof["training_sha256"] == file_digest(full)
            assert proof["report"]["num_sites"] == proof["report"]["num_groups"] == 1
            assert changed == {"branches.plan.up.weight"}
    # Reopening an old fit without a policy must still write its original unadjusted RAW.
    legacy = tmp_path / "legacy"
    prepare_fit(legacy, width)
    old_config = read_json(a / "fit/config.json")
    del old_config["export_policy"]
    write_json(legacy / "fit/config.json", old_config)
    old = planner_fit.train(legacy, {}, rows, 4, 7, lambda *_: None)
    old_raw = legacy / old[-1]["path"]
    assert "export_v2" not in read_json(old_raw.with_name("receipt.json"))
    assert all(torch.equal(weights[k], v) for k, v in load_file(old_raw).items())
    # The verified receipt is required even on a retry with no remaining updates.
    sidecar = raw.with_suffix(".safetensors.export-v2.json")
    write_json(sidecar, dict(proof, sha256="0" * 64))
    with pytest.raises(ValueError, match="receipt"):
        planner_fit.train(a, {}, rows, 4, 7, interrupt)
    write_json(sidecar, proof)
    assert table.grad is None
    (a / "fit-targets.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="receipt"):
        planner_fit.train(a, {}, rows, 4, 7, interrupt)
    (b / "fit/00002").rename(b / "another")
    with pytest.raises(ValueError, match="Missing"):
        planner_fit.train(b, {}, rows, 4, 7, interrupt)


def test_planner_plays_the_best_development_strength_without_a_final_score(tmp_path):
    raw = tmp_path / "raw.safetensors"
    planner.write_raw(raw, planner.PlannerSlider([1., 1.], "cpu"), 1600, "a" * 64)
    fields = calibration.calibrate(.5, method="music-development-only", gain=.25, intact=True,
                                   sweep=[[.25, 0], [.5, .25], [.75, .25], [1., None]])
    path = calibration.stamp(raw, tmp_path / "preview.safetensors", fields)
    _, alpha, record = planner.load(path, "cpu")
    assert alpha == .5 and record["alpha_detail"]["confirmation"] == "not-run"
    assert "confirmation_gain" not in record["alpha_detail"]
    with pytest.raises(ValueError):
        planner.load(path, "cpu", candidate=True)
    for i, change in enumerate([dict(confirmation="passed"), dict(confirmation_gain=0),
                                dict(listening_review=[]), dict(sweep=[[.5, .25]]), dict(intact=False)]):
        metadata = dict(fields, alpha_detail=dict(fields["alpha_detail"], **change))
        invalid = calibration.stamp(raw, tmp_path / f"invalid-{i}.safetensors", metadata)
        with pytest.raises(ValueError):
            planner.load(invalid, "cpu")


@pytest.mark.parametrize("status", ["mixed", "failed"])
def test_scored_final_listening_can_warn_without_changing_alpha(tmp_path, status):
    raw = tmp_path / "raw.safetensors"
    planner.write_raw(raw, planner.PlannerSlider([1.0, 1.0], "cpu"), 1600, "a" * 64)
    baseline = dict(effect=0.25, broken=0.2, words_changed=0.30)
    on = dict(baseline, effect=0.75, words_changed=0.4)
    pairs = [dict(off=baseline, on=on), dict(off=baseline, on=baseline if status == "mixed" else on)]
    fields = calibration.calibrate(0.5, method="music-development-search", gain=0.25, intact=True,
                                   confirmation=status, confirmation_gain=0.25 if status == "mixed" else 0.5,
                                   listening_review=pairs, sweep=[[0.25, 0.0], [0.5, 0.25], [0.75, None], [1.0, None]])
    path = calibration.stamp(raw, tmp_path / "warned.safetensors", fields)
    _, alpha, record = planner.load(path, "cpu")
    assert alpha == 0.5 and record["alpha_detail"]["confirmation"] == status
    assert record["alpha_detail"]["listening_review"] == pairs
    for i, changes in enumerate([
        dict(confirmation="passed"), dict(confirmation="not-run"), dict(confirmation_gain=-0.5),
        dict(listening_review=pairs[:1]), dict(intact=False),
        dict(listening_review=[pairs[0], dict(pairs[1], on=dict(on, words_changed=None))]),
    ]):
        metadata = dict(fields, alpha_detail=dict(fields["alpha_detail"], **changes))
        invalid = calibration.stamp(raw, tmp_path / f"invalid-{i}.safetensors", metadata)
        with pytest.raises(ValueError):
            planner.load(invalid, "cpu")


@pytest.mark.parametrize("status,defects", [("passed", 0), ("mixed", 1), ("failed", 2)])
def test_music_only_checks_raw_measurements_and_uses_only_audio_for_flags(tmp_path, status, defects):
    raw = tmp_path / "raw.safetensors"
    planner.write_raw(raw, planner.PlannerSlider([1.0, 1.0], "cpu"), 1600, "a" * 64)
    baseline = dict(effect=0.25, broken=0.25, words_changed=1)
    pairs = [dict(off=baseline, on=dict(baseline, effect=0.5, broken=.26 if i < defects else .25))
             for i in range(2)]
    checkpoint = dict(step=1600, **pin(tmp_path, raw))
    trials = [
        dict(raw=checkpoint, strength=strength, mean_gain=gain,
             intact=intact(dict(baseline, effect=.25 + gain, broken=damage), MUSIC_ONLY_RUBRIC))
        for strength, gain, damage in [(.25, 0, .25), (.5, .25, .25), (.75, .5, .26), (1., .5, .3)]
    ]
    best = select_music_strength(checkpoint, trials)
    confirmation = dict(
        mean_gain=.25, intact=all(intact(p["on"], MUSIC_ONLY_RUBRIC) for p in pairs),
        pairs=[dict(off_reading=dict(scores=p["off"]), on_reading=dict(scores=p["on"])) for p in pairs],
    )
    fields = music_calibration(best, confirmation, trials, audio_rubric=MUSIC_ONLY_RUBRIC)
    path = calibration.stamp(raw, tmp_path / "scored.safetensors", fields)
    _, alpha, record = planner.load(path, "cpu")
    assert alpha == .5 and record["alpha_detail"]["listening_review"] == pairs
    assert record["alpha_detail"]["audio_rubric"] == "ordered-audio-json-v2"
    assert record["alpha_detail"]["confirmation"] == status
    assert record["alpha_detail"]["sweep"] == [[.25, 0], [.5, .25], [.75, None], [1., None]]
    for changes in [
        dict(confirmation="failed" if status == "passed" else "passed"),
        dict(confirmation_gain=.5), dict(audio_rubric="unknown"), dict(listening_review=None),
        dict(listening_review=[dict(pairs[0], off=dict(baseline, broken=.26)), pairs[1]]),
        dict(listening_review=[dict(pairs[0], off=dict(baseline, effect=.36)), pairs[1]]),
        dict(listening_review=[dict(pairs[0], off=dict(baseline, words_changed=1.01)), pairs[1]]),
    ]:
        assert not planner._confirmed(dict(fields["alpha_detail"], **changes))
    without_rubric = dict(fields["alpha_detail"])
    del without_rubric["audio_rubric"]
    assert not planner._confirmed(without_rubric)


def test_only_qualified_planner_weights_replay_and_ties_are_valid(tmp_path):
    raw = tmp_path / "raw.safetensors"
    slider = planner.PlannerSlider([1.0, 1.0], "cpu")
    planner.write_raw(raw, slider, 1600, "a" * 64)
    assert planner.load(raw, "cpu", candidate=True)[1] == 1.0
    with pytest.raises(ValueError):
        planner.load(raw, "cpu")

    def fields(alpha=0.5, confirmation="passed"):
        return calibration.calibrate(
            alpha,
            method="music-development-search",
            gain=0,
            intact=True,
            confirmation=confirmation,
            confirmation_gain=-0.1,
            sweep=[[0.25, None], [0.5, 0], [0.75, 0], [1.0, -0.1]],
        )

    path = calibration.stamp(raw, tmp_path / "serving.safetensors", fields())
    net, alpha, meta = planner.load(path, "cpu")
    assert alpha == 0.5 and meta["recipe"] == planner.RECIPE and not net.training
    assert not any(t.requires_grad for t in net.parameters())
    with pytest.raises(ValueError, match="uncalibrated"):
        planner.load(path, "cpu", candidate=True)
    for i, invalid in enumerate((fields(0.75), fields(confirmation="mixed"), fields(confirmation="failed"))):
        bad = calibration.stamp(raw, tmp_path / f"bad-{i}.safetensors", invalid)
        with pytest.raises(ValueError):
            planner.load(bad, "cpu")
    changed = load_file(path)
    changed["particles"] += 1
    forged = tmp_path / "modified.safetensors"
    save_file(changed, forged, metadata={"audio_slider": json.dumps(meta)})
    with pytest.raises(ValueError, match="checksum"):
        planner.load(forged, "cpu")
    save_file(changed, forged, metadata={"audio_slider": json.dumps(dict(meta, format="prototype"))})
    with pytest.raises(ValueError, match="Incompatible"):
        planner.load(forged, "cpu")
