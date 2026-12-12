# ACE Music Particle Sliders

Strength-controlled Particle Sliders for
[ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash),
ACE Music's text-to-audio song generator — the local-inference "Flash"
edition of ACE Music v1. One prompt (a description, plus optional
lyrics) becomes a whole song: up to 10 minutes of 48 kHz stereo,
sung in 30 languages or instrumental. The music picker and `ace-vibe`
will use the same shared Vibe workflow as
[Music 3](https://github.com/HyperGAN/music3-particle-sliders):
describe the sound you want, and a slider is fitted to it. Fresh
training will use the `particle-joint2-r16-v1` formulation, the
current leaderboard winner: a shared 256×4 particle bank and one
shared width-384 mixing net supplying rank-16 branches with alpha 8
and zero-initialized up projections.

All installation and run commands live in [INSTALL.md](INSTALL.md);
this README describes what the project does and where its edges are.

## Status

**Scaffold — no trained slider exists yet.** This repo was created on
2026-12-11 to register the model line. The base checkpoint's identity
is recorded in `src/ace_sliders/model-lock.json` from the published
component configs and hub file hashes. Still ahead, in order:
identity qualification against a downloaded snapshot, the
binding-surface decision (DiT tower vs LM text tower — see below),
the binding itself, and the first fit. Nothing in this repo has been
trained, and no adapter is published.

## The model, briefly

ACE-Music-V1-Flash is a multi-component checkpoint, not a single
transformer (facts verified from the published configs; full detail
in [the design doc](docs/DESIGN.md)):

- **LM** — a Qwen3.5 2B (`Qwen3_5ForConditionalGeneration`) modified
  into a *looped transformer* (loop depths 1–3, default 2) that plans
  the song: lyrics, melody and structure tokens. BF16, plus int8 /
  int4 / fp8 / mxfp8 variants published beside it.
- **DiT** — a 24-layer diffusion transformer (hidden 2048) with its
  own Qwen3.5 text tower that renders audio latents under APG
  guidance, 50 steps by default.
- **Decoder** — vocodes the 128-channel latents to 48 kHz stereo
  (1,920 samples per latent).
- **Drafter** — a 5-layer Qwen3 speculative draft model
  (`Qwen3DSparkModel`) that speeds up LM decoding.

The canonical BF16 generation set is ≈13.6 GB of weights; the full
hub repo is ≈23.5 GB including the quantized LM variants.

## Where the sliders will attach

Music 3's sliders steer a native hidden response; ACE offers two
candidate surfaces, both 24-layer hybrid linear/full-attention
stacks with hidden size 2048 in the generative path. The planned
primary is the **DiT tower's** attention projections — the DiT is
where text conditioning becomes audio, so it is where a song's
sound is decided — with the **LM text tower** as the alternative if
qualification shows the steering belongs in the plan rather than
the render. Either way: one shared bank and mixing net, rank-16
branches on the four attention projections of each of the 24
layers, 96 branches in total. The decision is recorded in
[the binding design](docs/DESIGN.md) as an open item, not made here.

## Training

Vibe judges native teacher songs, freezes the matched native hidden
response, and uses Core 0.18.0 and stock **ParticleGAN 0.18.0**,
preset `unified_v20`, to fit the distribution of continuous hidden
states on the chosen surface. The joint2 critic reads each
[candidate, target, neutral] triplet in one width-128 spectrally
normalized encoder and scores `0.5 * (J(c, t, n) - J(t, c, n))`,
mean-pooled, so the target itself scores exactly zero (σ = 0.15).
Training writes RAW adapters and selects strength on held-out
songs. Listening checks and hidden-state distances are evaluation
diagnostics.

Every fit must also run the alpha search and record its result in
the adapter's safetensors metadata (the `alpha` field), so that
strength 1.0 serves the searched best — the alpha-calibration rule
specified in
[HyperGAN/particle-sliders PR #665](https://github.com/HyperGAN/particle-sliders/pull/665)
and carried by the pinned core. An adapter without a recorded alpha
is uncalibrated and must be labelled as such wherever it is served.

## Merging and deployment

`particle-slider merge` keeps the signed contribution of each source
in one export. `ace-vibe --adapter` will load the merged or single
adapter beside the pinned base checkpoint, in the native PyTorch
model, once the binding lands.

## Licenses

This repo is [MIT](LICENSE). The base checkpoint is **not**: ACE
Music V1 Flash ships under the ACE Music V1 Flash Community
License (see the model card), and adapters trained on it inherit
whatever that license requires.

[MIT license](LICENSE)
