# Measured short ACE Music training and replay

Based on [ACE Music](https://acemusic.ai) v1 Flash. See the [license](../src/ace_sliders/LICENSE-ACE-MUSIC).
Two independent private runs completed on an A10 with one physical CPU core
on 2026-12-14. The lower-cost run used 6 GiB of host RAM. The smallest
completed request was 3 GiB. Each request had an equal limit.

| Host request | App setup | First update from GPU submission | Launcher to first update | Backprop | Replay | Worker | App USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [6 GiB](modal-boxes-cost.json) | 49.64 s | 64.11 s | 113.75 s | 7.35 s | 34.29 s | 104.03 s | 0.03333 |
| [3 GiB](modal-boxes.json) | 3.18 s | 62.12 s | 65.30 s | 7.64 s | 58.98 s | 130.43 s | 0.03945 |

These are single measurements. Both runs used the same eight-update BF16
Joint2 job and the [same fixed prompts and seeds](modal-prompts.json). The
larger job prepared the model image and checked all files again on the GPU.
The smaller job reused the image. It verified the staged manifest against
the release lock and checked sizes and metadata locally. The image builder
had already hashed every file. The only mounted volume was a separate
results volume. Keep the full file check for mutable model directories.
The trials differ in cache state and verification path, so the RAM change
alone cannot explain the timing difference.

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

A separate 3 GiB L4 run reached all eight updates and generated the five
latents. Its 205-second timeout interrupted decoding. It cost $0.04782.
An earlier unsuccessful image build cost $0.00722. Including these two
failures, all four apps cost $0.12782 before credits. The L4 is excluded
from the completed boxes. Private measurements leave Studio routing unchanged.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `ace-music-v1-flash` | A10, 3 | 65.300 s | 0.00225 | 0.01739 | 0.03945 |
| `ace-music-v1-flash` | A10, 6 | 113.746 s | 0.00221 | 0.01034 | 0.03333 |

Fit covers the timed optimizer updates.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.
