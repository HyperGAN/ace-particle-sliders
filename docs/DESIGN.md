# Design — ACE Music V1 Flash particle sliders

## The architecture, as verified

Facts read from the published `ACE-Music/ACE-Music-V1-Flash`
component configs on 2026-12-11, and locked in
`src/ace_sliders/model-lock.json` (revision
`cbb0eeb497e34a60f384457fe0ba91754ed1bcf6`). Unlike the LLM lines,
this checkpoint is a **component manifest**, not one architecture:
the root `config.json` (`model: ace-music-v1-flash`) names four
components plus quantized LM variants. The hub repo holds 67 files,
23,300,657,866 bytes of safetensors weights (23,454,647,355 bytes
total).

- **LM** (`lm/`) — `Qwen3_5ForConditionalGeneration`,
  `model_type: qwen3_5`, built on `Qwen/Qwen3.5-2B-Base` and modified
  into a **looped transformer**: the root config gives loop depths
  [1, 2, 3] with default 2, and each LM folder carries a small
  `loop/weights.safetensors` (8,397,032 bytes) beside the main
  weights. Text config: 24 layers, hidden 2048, intermediate 6144,
  grouped-query attention (8 query heads, 2 KV heads, head_dim 256),
  hybrid attention — three linear-attention layers then one full
  layer, repeating — vocab 280,845, tied embeddings, context
  262,144. A Qwen3.5 vision tower (depth 24, hidden 1024) rides
  along in the same config. BF16 weights 3,896,914,424 bytes;
  int8 / int4 / fp8 / mxfp8 variants of the same LM are published
  in sibling folders.
- **DiT** (`dit/`) — the diffusion transformer that renders audio
  latents. Tower: 24 layers, hidden 2048, intermediate 6144, GQA
  8/2, head_dim 256, patch size 1, context 262,144. Its text tower
  is a second hybrid stack (`qwen3_5_text`): 24 layers, hidden
  1024, intermediate 3584, vocab 248,320, tied embeddings, with a
  BPE tokenizer of its own. Sampler defaults: 50 steps, CFG 1.0,
  APG guidance (momentum −0.75, norm threshold 2.5), shift 1.0.
  Weights 5,875,962,576 bytes — the largest single component.
- **Decoder** (`decoder/`) — the audio decoder: 128 latent
  channels, FFT 4096, hop 480, 1,920 samples per latent (25
  latents per second at the published 48 kHz stereo output),
  chunked decoding at 128 frames with 32 overlap. Weights
  724,341,928 bytes.
- **Drafter** (`drafter/`) — `Qwen3DSparkModel`, a speculative
  draft model for the LM: 5 full-attention layers, hidden 2048,
  vocab 280,845, with a Markov confidence head (rank 256) and
  per-loop-depth target layer sets. Weights 3,112,621,250 bytes.
  Inference acceleration only; not a slider surface.

The canonical BF16 generation set (LM incl. loop weights + DiT +
decoder + drafter) is 13,618,237,210 bytes. The checkpoint records
`transformers_version: 5.12.1`. The upstream code lives at
`github.com/ACE-Music/ACE-Music-V1-Flash` (the `acemusic` program);
the base model is under the ACE Music V1 Flash Community License,
not MIT.

What this model does *not* have, unlike Qwen4: no single response
stream to steer — the song is planned by the LM and rendered by
the DiT, so the binding has to choose which stage carries the
vibe. That choice is the central design question of this repo.

## Binding decisions (planned, pending qualification)

Fresh Vibe and paired-prompt runs will use one shared 256×4
particle bank across the chosen stack, plus one shared width-384
mixing net — the current winning geometry from the leaderboard
lane. Each joint2 shared-net branch uses rank 16, its own
width-16 router and alpha 8. Strength zero bypasses the branch.
The fresh up-projections start at zero.

| Candidate surface | Layers | Native paths per layer | Branches |
| --- | ---: | --- | ---: |
| DiT tower attention (planned primary) | 24 | `attn.{q,k,v,o}_proj` | 96 |
| LM text-tower attention (alternative) | 24 | `self_attn.{q_proj,k_proj,v_proj,o_proj}` | 96 |

Projection names above are the conventional ones for these
stacks; the exact tensor names in the published weights are
confirmed at identity qualification, not assumed here.

Why the DiT is the planned primary: in Music 3, the slider steers
the native hidden response of the stage that turns conditioning
into audio. In ACE that stage is the DiT — the LM decides *what*
the song is (lyrics, melody tokens), the DiT decides *how it
sounds*. A vibe is mostly the second. The LM surface stays the
fallback if qualification shows style lives in the plan.

Open items the binding must settle, in order:

1. **Identity qualification.** Download the pinned snapshot,
   verify every hash in `model-lock.json` against it, and confirm
   the tensor names and shapes the table above assumes for both
   candidate surfaces.
2. **Binding surface + response definition.** Pick the DiT tower
   or the LM text tower, and define the native hidden response
   the GAN fits: for the DiT that means hidden states at sampled
   diffusion steps under the frozen sampler settings; for the LM,
   the audio-start-style hidden state, as in Music 3. One surface,
   one response contract — no mixed binding in the first fit.
3. **Host support.** Confirm how the binding loads the native
   modules: the checkpoint records transformers 5.12.1 (which
   carries `qwen3_5`), but the DiT, decoder and looped-LM wiring
   live in the upstream `acemusic` code, not in transformers.
   The binding integrates with those native PyTorch modules; if
   a component cannot be hosted, the binding waits — no fallback
   reimplementation of the architecture in this repo.
4. **Precision route.** The canonical BF16 set is ≈13.6 GB, so
   unlike Qwen4 there is no need to pack INT4 just to fit a
   48 GB card. Whether training runs the BF16 LM or one of the
   published quantized LMs is a qualification decision, not made
   here.
5. **Backend registration.** The Vibe music backend registers
   under the model key `ace-music-v1-flash`, with the matching
   merge backend, mirroring the Music 3 entry points.

## Training

ParticleGAN 0.18.0 and Particle Sliders Core 0.18.0 train on the
native continuous-vector response with continuous penalties — the
Music 3 recipe carried to this backbone: the learner sees the
neutral prompt, the teacher sees the style cue plus the same
prompt and continuation history, and the response is the
2048-wide hidden state on the chosen surface at the contracted
position/step. The width-128 spectral-normalized critic compares
the candidate/neutral pair with the target/neutral pair under
common noise at sigma 0.15. The RAW export contains the adapter
and particle bank. Held-out songs determine publication, with
listening checks as the human gate.

Each fit also runs the alpha search. Its result is written into
the adapter's safetensors metadata as the `alpha` field (with
method, gain, intactness and confirmation detail), and serving
applies effective dose = strength × alpha, so strength 1.0 is
the searched best — per the alpha-calibration spec in
HyperGAN/particle-sliders PR #665. Distilled adapters are
trained against the source at its calibrated dose and must
reproduce that calibrated effect at strength 1.0.

## Deployment route, and its known gap

The native PyTorch model will load a Vibe adapter beside the
pinned checkpoint. The routed projection depends on each token's
input, so serving it through GGUF would require a matching
projection runtime — the same known gap as Qwen4 and Music 3.
