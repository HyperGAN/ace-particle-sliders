"""Freeze matched next-token examples from the two arrangements the judge heard."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file
from particle_sliders_vibe import digest, read_json, write_json
from particle_sliders_vibe.music_workflow import pin, ref_file

from . import native, planner, planner_sample
from .planner_prompts import PROMPTS

EARLY = 48


def teacher_rows(selected):
    from acemusic.lm import contract

    rows = []
    for i, pair in enumerate(selected):
        case = pair["case"]
        # ACE strips surrounding whitespace when validating generation options.
        lyrics = case["lyrics"].strip()
        takes = []
        for caption, clip in (
            (case["neutral"], pair["neutral"]),
            (pair["winner"]["caption"], pair["winner"]["positive"]),
        ):
            song = clip.get("semantic") or {}
            caption = caption.strip()
            condition = song.get("condition") or {}
            plan = song.get("plan_text")
            codes = song.get("music_tokens")
            if (
                not isinstance(plan, str)
                or not plan
                or not isinstance(codes, list)
                or not codes
                or song.get("seed") != case["seed"]
                or condition.get("lyrics") != lyrics
                or not all(type(x) is int and x >= 0 for x in codes)
            ):
                raise ValueError("Missing exact ACE planning history for a judged song")
            meta = contract.parse_cot_metadata(plan)
            if (meta.get("caption") or caption) != condition.get("caption"):
                raise ValueError("The teacher plan does not describe the judged ACE take")
            takes.append(dict(caption=caption, plan=plan, codes=codes, sha256=clip["sha256"]))
        if takes[0]["caption"] == takes[1]["caption"]:
            raise ValueError("Expected different ACE teacher prompts")
        rows.append(
            dict(takes=takes, lyrics=lyrics, seed=case["seed"], sources=list(PROMPTS[i % len(PROMPTS)]))
        )
    if not rows:
        raise ValueError("No accepted ACE teacher pairs")
    return rows


def _states(runner, prefix, tokens):
    # The last prefix position predicts the first recorded output token.
    sequence = prefix + tokens[:-1]
    if not prefix or not tokens or len(sequence) > runner.context:
        raise ValueError("ACE training history is empty or exceeds the native context")
    runner.reset()
    ids = torch.tensor([sequence], device=runner.device, dtype=torch.long)
    pos = torch.arange(len(sequence), device=runner.device, dtype=torch.long)[None]
    states = runner.model(ids, pos, decode=False)[0, -len(tokens) :]
    if (
        states.shape != (len(tokens), planner.WIDTH)
        or states.dtype != torch.bfloat16
        or not states.isfinite().all()
    ):
        raise ValueError("Invalid ACE planner response")
    return states.contiguous().cpu()


@torch.inference_mode()
def capture_pair(lm, row):
    def chat(caption):
        return planner_sample.chat(caption, row["lyrics"])

    histories = []
    for take in row["takes"]:
        text = chat(take["caption"])
        codes = [lm.first + t for t in take["codes"]]
        if any(t < lm.first or t > lm.last for t in codes):
            raise ValueError("Invalid ACE music code")
        histories.append(
            dict(
                plan=lm.encode(text),
                plan_target=lm.encode(take["plan"]),
                music=lm.encode(text + take["plan"] + "\n\n"),
                music_target=codes,
            )
        )

    bank = {}
    for stage in planner.STAGES:
        for h, history in enumerate(histories):
            target = history[stage + "_target"]
            key = f"{stage}.{h}."
            for i, context in enumerate(histories):
                # Both contexts see the exact same preceding output tokens.
                bank[key + str(i)] = _states(lm.runner, context[stage], target)
            bank[key + "target"] = torch.tensor(target, dtype=torch.long)
            if stage == "plan":
                source = lm.encode(chat(row["sources"][h]))
                bank[key + "variant"] = _states(lm.runner, source, target[:EARLY])
    return bank


def _copy_variant(bank):
    extra = {}
    for h in (0, 1):
        key = f"plan.{h}."
        extra[key + "0"] = bank[key + "variant"]
        for suffix in ("1", "target"):
            extra[key + suffix] = bank[key + suffix][:EARLY]
    return extra


def expand(banks):
    return banks + [_copy_variant(b) for b in banks]


def verify_targets(directory, rows):
    saved = read_json(directory / "fit-targets.json")
    if saved["rows_sha256"] != digest(rows) or saved["targets"]["path"] != "fit-targets.safetensors":
        raise ValueError("Saved ACE planner responses belong to other teachers")
    return ref_file(directory, saved["targets"])


def frozen_banks(directory, root, device, rows, progress):
    """Persist exact states once. A resume must not draw the planner again."""
    receipt = directory / "fit-targets.json"
    if not receipt.is_file():
        lm = planner_sample.open_lm(root, device)
        arrays = {}
        try:
            for i, row in enumerate(rows):
                progress("targets", f"Capturing ACE planner responses for song {i + 1} of {len(rows)}")
                arrays.update({f"{i}.{k}": v for k, v in capture_pair(lm, row).items()})
        finally:
            lm.close()
        del lm
        native.release(device)
        path = directory / "fit-targets.safetensors"
        with TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / path.name
            save_file(arrays, staged)
            staged.replace(path)
        write_json(receipt, dict(rows_sha256=digest(rows), targets=pin(directory, path)))
        del arrays
    arrays = load_file(verify_targets(directory, rows))
    return [
        {k.split(".", 1)[1]: v for k, v in arrays.items() if k.startswith(f"{i}.")} for i in range(len(rows))
    ]
