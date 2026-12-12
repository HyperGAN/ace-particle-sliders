# ACE Music Particle Sliders

Generate a song from a description and optional lyrics. Train a small adapter on two contrasting descriptions, then adjust its strength or mix it with other ACE sliders. This project is based on [ACE Music](https://acemusic.ai) v1 Flash.

[Install and run locally](INSTALL.md) · [How the trainer works](docs/DESIGN.md) · [Base checkpoint](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)

## Try it in Studio

1. Select **ACE Music V1 Flash**. Start with a short description such as “warm jazz trio, upright bass, acoustic piano, live room”. Add lyrics if desired.
2. To train a slider, open **Train**, select ACE and use the local prompt pair. For example, keep “a relaxed instrumental groove” as the shared description and contrast “dry electric guitar and a straight beat” with “acoustic piano with brushed drums”.
3. Compare the same song at strengths 0 and 1. Keep the description, duration, lyrics and seed fixed. Zero leaves the base model alone. One applies the strength selected from an independent song plan during training.

Studio needs the [local particle worker](https://github.com/255BITS/sliders.ntcai.xyz/blob/develop/docs/ACE_MUSIC.md) attached to a CUDA host. A standalone installation accepts the same JSON requests on standard input.

## What is included

- A locked model download and SHA-256 verification for the BF16 language model, loop, diffusion transformer and audio decoder.
- Native song planning and a 15-interval AB3 render to 48 kHz stereo MP3, FLAC or WAV.
- Resumable rank-16 ParticleGAN training, a separate portable safetensors slider and a training receipt.
- Signed, weighted combinations of compatible ACE sliders. Each source keeps its original tensors and calibrated strength.

The trainer observes the diffusion transformer's hidden states. A better numerical match does not guarantee that a listener will prefer a result. Check the music before sharing it. This repository contains no checkpoint weights, pretrained sliders or bundled audio.

## Terms

The integration code uses the [repository license](LICENSE). The model and its derivatives have separate [ACE Music community terms and acceptable use policy](src/ace_sliders/LICENSE-ACE-MUSIC). Read those terms before use, hosting or distribution. Keep the [notice](src/ace_sliders/NOTICE), attribution and licenses with any distributed derivatives. The checkpoint also includes [Apache 2.0 terms](src/ace_sliders/LICENSE-APACHE-2.0.txt) for its Qwen base.
