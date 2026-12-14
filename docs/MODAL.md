# Measured short ACE Music training and replay

Based on [ACE Music](https://acemusic.ai) v1 Flash. See the [license](../src/ace_sliders/LICENSE-ACE-MUSIC).

The smaller private A10 worker finished twice with **half a physical CPU
core requested and 3 GiB of host RAM** on 14 December 2026. Each request had
an equal limit. At 2.75 GiB the A10 attempt timed out. The larger 6 GiB
worker had the lowest observed charge through decoded playback.

| Host and cores | App setup | First update from GPU submission | Launcher to first update | Backprop | Replay | Worker | App USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [6 GiB, 1](modal-boxes-cost.json) | 49.64 s | 64.11 s | 113.75 s | 7.35 s | 34.29 s | 104.03 s | 0.03333 |
| [3 GiB, 0.5](modal-boxes.json) | 1.51 s | 61.81 s | 63.32 s | 7.61 s | 57.30 s | 127.14 s | 0.03829 |

The second half-core run reached its first update in 62.10 seconds and
cost $0.03969. The earlier 3 GiB run with a full core took 62.12 seconds
and cost $0.03945. CPU charges were close to a full core on the half-core
runs. Use whole-app charges to compare costs.

Both table rows used the same eight-update BF16 Joint2 job and
[fixed prompts and seeds](modal-prompts.json). The larger job prepared the
model image and checked all files again on the GPU. The smaller job
reused the image. It verified the staged manifest against the release lock
and checked sizes and metadata locally. The image builder had already hashed
every file. The only mounted volume was a separate results volume. Keep
the full file check for mutable model directories. The trials differ in cache
state and verification path, so the RAM change alone cannot explain the
timing difference.

## What the charge includes

The planner made three four-second training plans, one for calibration.
The trainer used batch two and 24 attention projections, tested six doses,
and exported the adapter. Each of two new held-out prompts got its own
100-code plan. A zero-strength control and an active pass shared each plan.
An extra unloaded check used the first plan. The native rack loaded the
saved slider for active DiT generation at user strength 1. Both fits selected
alpha 4. Each pass used the 15-interval AB3 solver at CFG 1 and produced
192,000 frames of stereo PCM at 48 kHz.

Replay includes planning, reloading, five renders and five waveform decodes.
Backprop is the time inside the eight optimizer updates. The app charge
includes setup, teaching, fitting, checkpointing, export, controls and active
sampling. The intervals before the first update overlap those phases.
Each worker peaked at 5,383 MiB of sampled device memory. Host RSS included
mapped files and exceeded the Modal request. The request does not predict
portable host RAM usage.

## What changed

The unloaded and zero controls matched exactly. Both fits reproduced the
same plans and zero waveforms. Adapter hashes and active audio differed
between fits. Both sliders changed both clips, but classifiers disagreed
on the direction from piano toward metal. Treat these as sizing results.
Neither establishes musical quality or covers a full song.

Two T4 workers also completed this workload with one core and 3 GiB.
They reached the first update after 160.13 and 128.11 seconds from
submission. The jobs cost $0.03836 and $0.04591 respectively. The T4
plans differed from the A10 plans. A separate 3 GiB L4 attempt timed
out during decoding.

Two further experiments used six fresh pairs each, with 32 and 64
training updates. All twelve generated pairs changed. Neither run
passed the direction check across AST classes, calibrated CLAP text and
reference audio. Those longer jobs are outside the timing table.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `ace-music-v1-flash` | A10, 3 | 63.317 s | 0.00219 | 0.01652 | 0.03829 |
| `ace-music-v1-flash` | A10, 6 | 113.746 s | 0.00221 | 0.01034 | 0.03333 |

Fit covers the timed optimizer updates.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.
