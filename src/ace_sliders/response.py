"""A matched continuous response from the native ACE DiT, not LM logits."""

from dataclasses import dataclass

import torch
from particle_sliders import joint2, joint2_audio as audio
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.lifecycle import Binding
from particle_sliders.response import ResponseBackend, ResponseCapabilities

from . import MODEL, native

# Calls of the released solver, including its extra start-up evaluation.
TAPS = (2, 7, 12)
SETTINGS = dict(batch_size=2, grad_accum=1, learning_rate=0.00075,
                generator_lr=0.00075, critic_lr=0.009, prior_lr=0.03)


@dataclass(frozen=True)
class Pair:
    inputs: tuple
    frames: int
    target: torch.Tensor
    neutral: torch.Tensor


def audio_hidden(model, args, frames):
    """Mean of the actual post-norm audio rows, excluding the odd-length pad."""
    states = []

    def observe(_module, _inputs, kwargs, hidden):
        start = kwargs["audio_start"]
        states.append(hidden[:, start:start + frames].float().mean(dim=1))

    with model.transformer.register_forward_hook(observe, with_kwargs=True):
        model(*args)
    hidden, = states
    if hidden.shape != (1, 2048):
        raise ValueError("Expected one native ACE audio response")
    return hidden


@torch.no_grad()
def teachers(dit, song, neutral, positive):
    """Freeze music codes, noise, solver state, timing and lyrics across the pair."""
    inputs = []
    count = 0

    def collect(_module, args):
        nonlocal count
        if count in TAPS:
            inputs.append(args)
        count += 1

    # The planner can expand a caption. Keep the explicit contrasted interval
    # consistent between the student's reference trajectory and both teachers.
    condition = dict(song["condition"], caption=neutral)
    with dit.model.register_forward_pre_hook(collect):
        native.generate(dit, dict(song, condition=condition))
    if count != 16 or len(inputs) != len(TAPS):
        raise ValueError("Unexpected ACE solver schedule")
    (prompt, _), _ = dit._conditions(dict(condition, caption=positive))
    rows = []
    frames = len(song["music_tokens"])
    for captured in inputs:
        # Native sampling uses inference_mode; make ordinary detached tensors
        # before autograd needs to save these values for its backward pass.
        args = tuple(x.detach().clone() for x in captured)
        alt = (*args[:-2], prompt.detach().clone(), args[-1])
        baseline = audio_hidden(dit.model, args, frames)
        target = audio_hidden(dit.model, alt, frames)
        if not (baseline.isfinite().all() and target.isfinite().all()) or torch.equal(baseline, target):
            raise ValueError("ACE captions did not produce distinct finite teacher responses")
        rows.append(Pair(args, frames, target, baseline))
    return rows


class DiTResponse:
    def __init__(self, model, slider):
        self.model = model
        self.network = self.slider = slider
        self.particles = slider.particles
        self.model_identity = native.IDENTITY

    def metadata(self):
        return dict(model=MODEL, identity=self.model_identity, taps=TAPS, sampler="ab3",
                    steps=15, projections=self.slider.targets, conditioning="neutral")

    def sample(self, pair, *, scale=1.0):
        with self.slider.scaled(scale):
            return audio_hidden(self.model, pair.inputs, pair.frames)

    def generated(self, pair):
        return self.sample(pair)


def bind(options, *, model, rows):
    """Only the slider, shared bank and critic participate in optimization."""
    device = next(model.parameters()).device
    seed = options["seed"]
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.default_generators[device.index].manual_seed(seed)
    slider = audio.AudioSlider(native.projections(model))
    try:
        host = DiTResponse(model, slider)
        critic = joint2.critic(2048).to(device)
        initialization = joint2.initialize_fresh(
            slider, critic, seed=seed, cohort_id=MODEL, particles=slider.particles,
            source_identity=dict(model=native.IDENTITY, particlegan=joint2.PG_VERSION),
        )
        conditions = joint2.pair_condition(
            torch.cat([r.target for r in rows]), torch.cat([r.neutral for r in rows])
        )
        game = Joint2Game(
            host, rows, critic, particles=slider.particles, conditions=conditions,
            response_domain="continuous_vector", penalty_input_domain="continuous",
            batch_size=SETTINGS["batch_size"], seed=seed, total_steps=options["steps"],
            recipe_overrides=dict(lr=SETTINGS["learning_rate"], d_lr_mult=12., prior_lr_mult=40.),
        )
        game.initialization_receipt = initialization
        return Binding(game, slider.close)
    except BaseException:
        slider.close()
        raise


CAPS = ResponseCapabilities(
    "routed_particle_gan", "audio", native.IDENTITY["response"], "continuous_vector",
    (1, 2048), joint2.PG_VERSION, joint2.PG_SOURCE_PROFILE, "continuous",
    base_precisions=("bfloat16",), qualification="ACE Music v1 Flash native DiT response",
)
BACKEND = ResponseBackend(MODEL, CAPS, bind, audio.validate)
