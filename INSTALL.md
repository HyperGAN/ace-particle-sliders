# Install and run

All installation and run commands for this project live here. The
README describes what the project does; this file is the one to follow
when actually running it.

> **Scaffold status (2026-12-11):** the binding does not exist yet,
> and the binding surface (DiT tower vs LM text tower) is still an
> open decision. The only runnable check today is the model-lock
> test below. The checkpoint and training sections describe the
> route, mirroring Music 3 and Qwen4, and become runnable as
> identity qualification and the binding land.

## Identity check (runnable today)

Use Python 3.12. This verifies the recorded base-model identity —
components, config facts, revision and file hashes in
`src/ace_sliders/model-lock.json` — with the standard library
only.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
python -m pytest -q tests/test_model_lock.py
```

## CPU check (pending the binding)

Once the binding lands, the suite will run a small native ACE
model, train with ParticleGAN, reload RAW weights, and replay a
signed merge — the same shape as Music 3's suite:

```bash
uv pip install --torch-backend cpu -e . pytest
python -m pytest -q
ace-sliders inspect
ace-sliders bind-check
```

## Native checkpoint and first run (pending qualification)

Install in a separate CUDA-enabled Python 3.12 environment. The
canonical BF16 generation set (LM + DiT + decoder + drafter) is
about 13.6 GiB of weights; a full hub download is about 23.5 GiB
because it also carries the four quantized LM variants. Sizing for
training (GPU class, host RAM, and whether a quantized LM is the
training route) is settled at identity qualification and recorded
here when it is.

```bash
uv pip install --torch-backend auto .
export CUDA_VISIBLE_DEVICES=0
snapshot=$(hf download ACE-Music/ACE-Music-V1-Flash --revision cbb0eeb497e34a60f384457fe0ba91754ed1bcf6)
```

The training commands will use the same flags as Music 3. Set
`NANOGPT_API_KEY` for the prompt writer and judge.

```bash
ace-vibe --snapshot "$snapshot" --vibe "warm lo-fi bedroom pop, tape hiss" --out ./runs/lofi
ace-vibe --snapshot "$snapshot" --prompt "A song about the last train home." \
  --adapter ./runs/lofi/slider.safetensors --strength 0
ace-vibe --snapshot "$snapshot" --prompt "A song about the last train home." \
  --adapter ./runs/lofi/slider.safetensors
```

`particle-music-vibe --model ace-music-v1-flash` will use the same
workflow once the backend is registered.

## Alpha search (required before any publication)

Every fit runs the breaking-edge / best-strength search and records
the result in the adapter's safetensors metadata (`alpha`, with its
detail block), per the alpha-calibration spec in
HyperGAN/particle-sliders PR #665. Serving applies
effective dose = strength × alpha, so strength 1.0 is the searched
best. Adapters published before this rule, or without a recorded
alpha, are uncalibrated and are labelled as such.

## Merge trained Vibe sliders

```bash
particle-slider merge --model ace-music-v1-flash \
  --slider ./runs/first/slider.safetensors 1 \
  --slider ./runs/second/slider.safetensors -0.5 \
  --out ./runs/merged.safetensors
ace-vibe --snapshot "$snapshot" --prompt "A song about the last train home." \
  --adapter ./runs/merged.safetensors --strength 1
```

Merged Vibe adapters preserve the two routed branches and their
signed scales. The export binds to the same native checkpoint and
targets.
