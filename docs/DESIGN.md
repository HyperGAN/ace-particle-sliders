# How the ACE Music slider works

The runtime is based on [ACE Music](https://acemusic.ai) v1 Flash. The [model lock](../src/ace_sliders/model-lock.json) identifies the base files. The [package pins](../pyproject.toml) identify the upstream runtime, training engine and merge implementation.

## Generation

1. The language model plans a song and supplies 25 music codes per second. CUDA uses the upstream NanoVLLM backend at 16 bits with the learned loop injection and loop depth two. The planner runs without ABC or the speculative drafter.
2. The whole-song diffusion transformer (DiT) starts from seeded noise. It runs 15 AB3 intervals with 16 model evaluations at guidance scale one. The 50 steps in the repository's checkpoint metadata describe the stored configuration. Studio uses the Flash runtime's evaluated schedule.
3. The native decoder produces 1920 stereo samples per code at 48 kHz. The worker checks shape, finiteness, non-silence and the encoded file before moving it to its destination.

The stages load in sequence. Each job verifies the runtime files before loading them. Unexpected language model shards and loop-state overrides are rejected. The CUDA worker uses eager DiT execution so the particle branches see each native projection call.

## Private ACE planner

When a private worker sets the native Vibe option `formulation` to
`ace-planner-r16-v1`, the song planner learns from the accepted pairs.
The sampler records the exact plan and music codes for each take. For each
prefix of either take the frozen language model predicts the next token under
both captions. The trainer also varies the source caption for the first 48
plan positions. Alternate captions are used only to collect training states.

The two rank-16 residuals share a particle bank and mixing network. AdamW
at 0.0015 trains on batches of 64 positions. The plan loss combines the
next-token distribution over both contexts' top 96 predictions and the
observed token with a hidden-state loss. Music codes supply an auxiliary
hidden-state loss. The base model and output table stay frozen.

For playback the normalized final language model state receives the learned
plan residual at twice the calibrated dose during text planning only.
The unmodified music head generates codes for this plan. At zero strength
the hook is absent. The supplied lyrics go to ACE unchanged, but the sung
words can differ. In fresh private Studio runs, the judge logs these
differences separately. Only audio defects count against audio integrity.

The private merge reader applies one planning hook. Each branch reads the
same original hidden state, divided by its own training scale. It multiplies
the predicted residual by that scale, the calibrated dose and the signed
rack strength. The reader sums these edits in FP32 before casting once to
the native precision. The hook comes off before rendering. In a mixed rack,
the DiT then applies the renderer sliders to the resulting song. A saved
union keeps the original reviewed files, and nesting multiplies the source
strengths by the outer dial. These checks preserve the settings of a rack.
They do not predict how well two effects will work together on a new song.

## Diffusion transformer projections

The 24-layer DiT has six full-attention blocks at zero-based indices 3, 7, 11, 15, 19 and 23. The four linear modules in each block have the following geometry.

| Module | Input width | Output width |
| --- | ---: | ---: |
| Q projection | 2048 | 4096 |
| K projection | 2048 | 512 |
| V projection | 2048 | 512 |
| Output projection | 2048 | 2048 |

The other 18 blocks use gated linear attention with a fused QKV projection. They continue to run unchanged. The attached slider owns 24 branches, a shared particle bank and a single shared mixing network. The language model, all base DiT weights, text encoders and decoder are frozen.

## Final weight export

Fresh fits save the unmodified training state before Export v2 tests a
correction to the adapter's up projections on the frozen training pairs.
All solver taps from a plan stay together. For the private planner only
the playback head is eligible. The strength search then uses those final
weights on separate songs. Keep the `.export-v2.json` file beside the
delivered slider. It records the exact file digest and whether the fit
accepted a correction or retained the original weights (`identity`).
Use that slider and its recorded strength for distillation.

## Single-brief Vibe training

The writer creates original songs with a neutral caption and three treatments
per song. The native renderer records each plan with its audio. The listening
judge checks effect, audio integrity and preservation of musical context.
For each winning pair the DiT trainer uses both original music-code trajectories.
At each solver tap it changes only the planned DiT caption while holding
the music codes, noise, timing and lyric conditioning fixed.

The trainer compares strengths 0.25, 0.5, 0.75 and 1 with Off on the same
development songs using the final checkpoint. The largest mean gain among
intact settings wins. Ties go to the lower strength. If 0.5 wins, the
exported slider applies that setting at 1×.

The trainer then saves fresh Off and On MP3s without sending them to a
judge. A native replay of the exported slider at 1× must reproduce the
first On MP3 byte for byte. The RAW tensors stay unchanged. The playback
loader also checks previously scored releases using their original rules.
For scored `ordered-audio-json-v2` panels it verifies the recorded gain and
audio integrity while keeping lyric differences separate.

## Explicit prompt-pair training

The local prompt pair gives a shared description and two alternatives. The planner generates three four-second baseline contexts at consecutive seeds. For each context, the worker captures DiT inputs at zero-based calls 2, 7 and 12. It evaluates the frozen model twice at each point. Only the caption embedding changes. The response is the mean of the final normalized 2048-wide audio rows, excluding text, timing and padding.

Two plans provide six matched training examples for the shared `particle-joint2-r16-v1` game, using the stock ParticleGAN 0.20.1 Unified v22 preset. The third plan is held out. For every candidate dose the worker measures the mean fractional reduction in hidden-state distance to the target across the held-out solver calls. It chooses the best tested dose, records the entire sweep and leaves listening confirmation marked `not-run`. A negative gain means the response moved farther from the target.

The strength dial multiplies the recorded dose. It is separate from the rank-16 projection's internal alpha of 8. A zero setting bypasses the adapter. A merged file preserves the original safetensors and their signed weights. On playback each branch adds its own contribution on the same input and detaches on exit.

## Reproducibility and limits

The restart state binds the training settings, fitted pair and saved plan digest. Training exports only after the requested step count completes. Studio checks the product receipt, model identity, geometry, step count, calibration and SHA-256 before publication. Changing hardware or kernels can change floating-point results. Compare outputs on the same worker with a fixed seed.

The smoke tests check that the model renders, the training loop updates an adapter, and the resulting file can be loaded. They do not establish broad musical quality, perceived direction, or safety at high strengths. Listen to held-out songs and reduce strength if the music degrades.
