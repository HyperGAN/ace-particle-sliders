# Run ACE Music v1 Flash locally

This package is based on [ACE Music](https://acemusic.ai) v1 Flash. Read the [model terms](src/ace_sliders/LICENSE-ACE-MUSIC) before downloading or running it. The instructions use Linux, Python 3.12, Git, uv and a BF16-capable NVIDIA GPU. The native worker was exercised on an RTX A6000. Allow space for the CUDA environment, the roughly 10 GB model and training artifacts. A fresh checkout contains no weights.

## Install and verify

From the root of this repository, run the following commands. The downloader uses the locked Hugging Face revision and requests the files used by the BF16 path. The optional drafter and quantized variants are unnecessary.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install . pytest
uv pip check
python -m pytest -q tests
export MODEL_DIR="$HOME/models/ace-music-v1-flash"
ace-sliders download "$MODEL_DIR"
ace-sliders verify "$MODEL_DIR"
```

The examples below read the path from the shell. Keep the same working directory and environment for training and playback. To run offline after downloading, set `HF_HUB_OFFLINE=1`. The probe checks the runtime, the device and checkpoint layout. The command that performs a job checks full weight hashes before loading.

```sh
python -m ace_sliders.probe <<JSON
{"model":"ace-music-v1-flash","options":{"model_dir":"$MODEL_DIR"}}
JSON
```

## Render a song

The worker reads one JSON object on standard input. Standard output contains one receipt. Progress goes to standard error. Use a file ending in `.mp3`, `.flac` or `.wav` in a writable directory.

```sh
ace-sample <<JSON
{
  "model": "ace-music-v1-flash",
  "options": {"model_dir": "$MODEL_DIR", "device": "cuda:0"},
  "scene": {
    "prompt": "Warm jazz trio, a syncopated acoustic piano over upright bass and brushes, instrumental, live room",
    "lyrics": "[Instrumental]",
    "duration_sec": 4,
    "seed": 5407
  },
  "output": "before.mp3"
}
JSON
```

The planner supports a combined description and lyrics of up to 4096 characters. Keep the prompt nonempty. The default duration is 30 seconds. Shorter runs are useful for checking wiring. Longer songs need more time and memory.

## Train a slider from a vibe

Install FFmpeg on PATH and set `NANOGPT_API_KEY` in the worker environment.
The prompt writer receives your brief. The listening judge receives the generated
lyrics and stereo audio. Model inference and fitting use the local checkpoint.

```sh
ace-vibe-train --model-dir "$MODEL_DIR" --vibe "soft acoustic piano and brushes" --steps 1600 --out runs/piano
particle-music-vibe replay --model ace-music-v1-flash --model-dir "$MODEL_DIR" --outcome runs/piano/outcome.json --out test.mp3
```

`ace-train --vibe` accepts the same options. Repeat the training command unchanged
to reuse renders, decisions and checkpoints. A completed run writes
`runs/piano/slider.safetensors`, ready for strength 1. Open `leaderboard.md`
to see the strength comparison and hear the unscored previews. Keep the run
directory private. See the
[shared music workflow](https://github.com/HyperGAN/particle-sliders/blob/develop/packages/particle-sliders-vibe/README.md#train-and-replay-a-music-vibe)
for budgets and recovery.

## Train an explicit prompt pair

Use a fresh directory per experiment. This four-step example checks the complete pipeline quickly. For a normal fit, set `steps` to 1600 in a new directory. To resume an interrupted fit, repeat the original request unchanged.

```sh
ace-train <<JSON
{
  "model": "ace-music-v1-flash",
  "options": {"model_dir": "$MODEL_DIR", "device": "cuda:0"},
  "output_dir": "runs/brushes",
  "operation": {
    "base_model": "ace-music-v1-flash",
    "type": "train_slider",
    "concept_name": "Brushes and piano",
    "neutral_prompt": "A soft instrumental groove",
    "negative_prompt": "bright plucked guitar with a straight beat",
    "positive_prompt": "warm acoustic jazz piano with brushed drums",
    "hyperparams": {"training_formulation": "particle-joint2-r16-v1", "steps": 4, "seed": 1701}
  }
}
JSON
```

Under `runs/brushes/run/`, the trainer writes `plans.json`, a private restart checkpoint `training.pt`, the portable `slider.safetensors` and its receipt `training.json`. Plans and receipts can contain the prompts. Only resume checkpoints you created and trust.

## Replay and combine

```sh
ace-sample <<JSON
{
  "model": "ace-music-v1-flash",
  "options": {"model_dir": "$MODEL_DIR", "device": "cuda:0"},
  "scene": {
    "prompt": "Warm jazz trio, a syncopated acoustic piano over upright bass and brushes, instrumental, live room",
    "lyrics": "[Instrumental]",
    "duration_sec": 4,
    "seed": 5407
  },
  "adapter": "runs/brushes/run/slider.safetensors",
  "strength": 1,
  "output": "after.mp3"
}
JSON
```

After training a second slider in `runs/second`, use the shared merge API. Choose a new output path. The resulting file can be passed to `ace-sample` as the adapter.

```python
from pathlib import Path
from particle_slider_merging.task import merge

sources = [
    (Path("runs/brushes/run/slider.safetensors").resolve(), 0.8),
    (Path("runs/second/run/slider.safetensors").resolve(), -0.25),
]
print(merge("ace-music-v1-flash", sources, Path("mix.safetensors").resolve()))
```

For a mix that contains private planner sliders, the receipt reports
`exact_ace_planner_union`. Use `python -m ace_sliders.merge_sample` on a
BF16 CUDA host with the same JSON input as above. Set `adapter` to
`mix.safetensors` and `strength` to 1 to hear the saved mix. This reader
also accepts planner and renderer sliders together. Keep the file and its
audio private. A renderer-only mix continues to use `ace-sample`.

The [design notes](docs/DESIGN.md) explain calibration and the effect of negative weights. For hosted use or redistribution, review the community license, the [NOTICE](src/ace_sliders/NOTICE) and the [upstream attribution requirements](src/ace_sliders/LICENSE-ACE-MUSIC#3-distribution-and-attribution).
