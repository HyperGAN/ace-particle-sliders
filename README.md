# ACE Music Particle Sliders

Generate a song from a description and optional lyrics. Train a small adapter from one description of a sound, then adjust its strength or mix it with other ACE sliders. This project is based on [ACE Music](https://acemusic.ai) v1 Flash.

[Install and run locally](INSTALL.md) · [How the trainer works](docs/DESIGN.md) · [Base checkpoint](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)

[Private Modal measurements](docs/MODAL.md) cover eight updates, export,
reload and two matched four-second audio pairs. A 6 GiB A10 worker cost less
than the smaller 3 GiB request on this panel.

## Try it in Studio

1. Select **ACE Music V1 Flash**. Start with a short description such as “warm jazz trio, upright bass, acoustic piano, live room”. Add lyrics if desired.
2. Open **Train**, select ACE and enter a vibe such as “acoustic piano with brushed drums”. The writer creates original songs and the judge listens to rendered audio before choosing examples.
3. Compare the same song at strengths 0 and 1. Keep the description, duration, lyrics and seed fixed. Zero leaves the base model alone. One applies the strength that won the comparison on development songs. The trainer also saves fresh Off and On previews for you to hear.

Studio needs the [local particle worker](https://github.com/255BITS/sliders.ntcai.xyz/blob/develop/docs/ACE_MUSIC.md) attached to a CUDA host. A standalone installation also accepts one brief.

```sh
ace-vibe-train --model-dir "$MODEL_DIR" --vibe "acoustic piano with brushed drums" --out runs/piano
```

## What is included

- A locked model download and SHA-256 verification for the BF16 language model, loop, diffusion transformer and audio decoder.
- Native song planning and a 15-interval AB3 render to 48 kHz stereo MP3, FLAC or WAV.
- Resumable rank-16 ParticleGAN training, a separate portable safetensors slider and a training receipt.
- Signed, weighted combinations of compatible ACE sliders. Each source keeps its original tensors and calibrated strength.

On a private Studio host with the ACE planner enabled, new Vibe fits adjust the arrangement before ACE writes its music codes. The receipt identifies the planner as `ace-planner-r16-v1`. The sung words can vary. Studio records those differences without using them to reject songs or choose a strength. See [training and playback](docs/DESIGN.md) for the checks and limitations. This repository contains no checkpoint weights, pretrained sliders or bundled audio.

## Terms

The integration code uses the [repository license](LICENSE). The model and its derivatives have separate [ACE Music community terms and acceptable use policy](src/ace_sliders/LICENSE-ACE-MUSIC). Read those terms before use, hosting or distribution. Keep the [notice](src/ace_sliders/NOTICE), attribution and licenses with any distributed derivatives. The checkpoint also includes [Apache 2.0 terms](src/ace_sliders/LICENSE-APACHE-2.0.txt) for its Qwen base.

## Measured Sliders provider jobs

The [provider catalog](docs/modal-provider.json) covers the following fixed
GPU jobs measured on December 14, 2026. Each job trained a particle, saved
it, reloaded it and sampled against matched controls. Check the exact
`workload` and checkpoint before using these observations for planning.
Fresh training defaults can differ from the measured formulation.

| App model | Trial | GPU / cores / host MiB | Train MiB | Sample MiB | Attached MiB | Job max MiB | First s | App USD | Screen |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ace-music-v1-flash` | `ac-a10-11` | A10 / 0.5 / 3072 | 5,231 | 5,383 | 5,383 | 5,383 | 61.81 | 0.03829 | `audio_inconclusive` |
| `ace-music-v1-flash` | `ac02` | A10 / 1 / 6144 | 5,231 | 5,383 | 5,383 | 5,383 | 64.11 | 0.03333 | `audio_inconclusive` |

* `ace-music-v1-flash` used `particle-joint2-r16-v1`, `bf16`, 8 updates and 2 matched pairs.

For each model the first row is the reference. The second is a lower-cost
alternative observed on a separate worker with matching playback settings.

`ace-music-v1-flash` remains local-only in Studio.

Generation completed, but the intended audio direction remains unverified.

**Train** covers teacher preparation and fit. **Sample** covers both arms and
**Attached** isolates active generation where available. The job maximum
includes setup, export and reload. Readings can miss spikes. **First** runs
from submission through update one. App USD includes training and all replay
before credits. These observations leave general memory budgets unchanged.

See the [field guide](https://github.com/HyperGAN/particle-slider-runner/blob/develop/docs/provider-metrics.md)
for startup clocks, wall time, itemized charges, evidence and measurement limits.
