"""Identity-lock tests: the recorded base-model facts must stay
consistent with the published ACE-Music/ACE-Music-V1-Flash configs.

Standard library only — this suite runs before the binding (and its
heavy dependencies) exist.
"""

import json
import re
from pathlib import Path

LOCK = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "ace_sliders"
    / "model-lock.json"
)


def load_lock():
    return json.loads(LOCK.read_text())


def test_lock_parses_and_names_the_model():
    lock = load_lock()
    assert lock["model"] == "ACE-Music/ACE-Music-V1-Flash"
    assert lock["pipeline_tag"] == "text-to-audio"
    assert lock["library_name"] == "ace-music"
    assert lock["base_model"] == "Qwen/Qwen3.5-2B-Base"


def test_revision_is_a_full_commit_sha():
    assert re.fullmatch(r"[0-9a-f]{40}", load_lock()["revision"])


def test_lm_facts_match_the_published_config():
    # Values read from lm/config.json at the locked revision on
    # 2026-12-11.
    lm = load_lock()["components"]["lm"]
    assert lm["architecture"] == "Qwen3_5ForConditionalGeneration"
    assert lm["model_type"] == "qwen3_5"
    assert lm["loop_depths"] == [1, 2, 3]
    assert lm["default_loop_depth"] == 2
    text = lm["text_config"]
    assert text["hidden_size"] == 2048
    assert text["num_hidden_layers"] == 24
    assert text["num_attention_heads"] == 8
    assert text["num_key_value_heads"] == 2
    assert text["head_dim"] == 256
    assert text["vocab_size"] == 280845
    assert text["max_position_embeddings"] == 262144
    assert text["tie_word_embeddings"] is True


def test_dit_and_decoder_facts_match_the_published_configs():
    components = load_lock()["components"]
    tower = components["dit"]["tower"]
    assert tower["hidden_size"] == 2048
    assert tower["num_hidden_layers"] == 24
    assert tower["num_attention_heads"] == 8
    assert tower["num_key_value_heads"] == 2
    assert components["dit"]["text_tower"]["vocab_size"] == 248320
    assert components["dit"]["sampler"]["num_steps"] == 50
    decoder = components["decoder"]
    assert decoder["latent_channels"] == 128
    assert decoder["samples_per_latent"] == 1920
    drafter = components["drafter"]
    assert drafter["architecture"] == "Qwen3DSparkModel"
    assert drafter["num_hidden_layers"] == 5


def test_file_hashes_are_well_formed():
    files = load_lock()["files_sha256"]
    assert "config.json" in files
    assert "lm/config.json" in files
    assert "dit/config.json" in files
    for name, digest in files.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), name
    weights = load_lock()["weights_sha256"]
    assert len(weights) == 13
    for name, digest in weights.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), name


def test_weights_bytes_recorded():
    lock = load_lock()
    # Every published safetensors file at the locked revision,
    # quantized LM variants included.
    assert lock["weights_bytes"] == 23300657866
    # The canonical BF16 generation set: LM (incl. loop) + DiT +
    # decoder + drafter.
    assert lock["canonical_bf16_weights_bytes"] == 13618237210
    components = lock["components"]
    canonical = (
        sum(components["lm"]["weights"].values())
        + sum(components["dit"]["weights"].values())
        + sum(components["decoder"]["weights"].values())
        + sum(components["drafter"]["weights"].values())
    )
    assert canonical == lock["canonical_bf16_weights_bytes"]
