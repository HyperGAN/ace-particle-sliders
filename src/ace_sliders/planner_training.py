"""Distill differences between matched ACE next-token predictions into a small residual."""

import torch
from safetensors import safe_open

from .planner import PlannerSlider, RECIPE, STAGES, WIDTH
from .planner_targets import expand


def projection(root, device):
    with safe_open(root / "lm" / "model.safetensors", framework="pt") as checkpoint:
        table = checkpoint.get_tensor("model.language_model.embed_tokens.weight")
    if table.shape != (280845, WIDTH) or table.dtype != torch.bfloat16:
        raise ValueError("Unexpected ACE language model output projection")
    return table.to(device)


def stack(banks, stage, suffix):
    return torch.cat([b[f"{stage}.{h}.{suffix}"] for b in banks for h in (0, 1)])


class PlanLoss:
    """Use the union of both contexts' top tokens and the actual recorded token."""

    def __init__(self, table, banks, scale):
        device = table.device
        self.table, self.scale = table, scale
        self.source = stack(banks, "plan", 0).to(device)
        teacher = stack(banks, "plan", 1).to(device)
        truth = stack(banks, "plan", "target").to(device)
        if (
            not len(truth)
            or truth.min() < 0
            or truth.max() >= len(table)
            or len(self.source) != len(truth)
            or self.source.shape != teacher.shape
        ):
            raise ValueError("Misaligned or invalid ACE planner labels")

        # The plan opens with the tempo and arrangement. Give this short region
        # a third of each batch, leaving the rest for the entire plan.
        early, positive = [], []
        for b in banks:
            for h in (0, 1):
                n = len(b[f"plan.{h}.target"])
                start = len(positive)
                early.extend(range(start + 5, start + min(32, n)))
                positive.extend([h] * n)
        self.early = torch.tensor(early, device=device, dtype=torch.long)
        positive = torch.tensor(positive, device=device, dtype=torch.float32)
        top = RECIPE["top_k"]
        indices, masks, targets = [], [], []
        # Don't materialize the full vocabulary for the entire training set.
        for i in range(0, len(truth), 24):
            cut = slice(i, i + 24)
            target = teacher[cut] @ table.T
            base = self.source[cut] @ table.T
            label = truth[cut, None]
            ids = torch.cat((base.topk(top).indices, target.topk(top).indices, label), -1).sort().values
            duplicate = torch.zeros_like(ids, dtype=torch.bool)
            duplicate[:, 1:] = ids[:, 1:] == ids[:, :-1]
            logits = target.gather(1, ids).float().masked_fill(duplicate, -torch.inf)
            observed = ((ids == label) & ~duplicate).float()
            weight = positive[cut, None] * RECIPE["observed_weight"]
            targets.append(logits.softmax(-1) * (1 - weight) + weight * observed)
            masks.append(duplicate)
            indices.append(ids)
        self.ids = torch.cat(indices)
        self.duplicate = torch.cat(masks)
        self.probability = torch.cat(targets)
        totals = self.probability.sum(-1)
        if not torch.allclose(totals, torch.ones_like(totals), atol=1e-5):
            raise ValueError("Invalid ACE next-token targets")
        self.negative_entropy = (self.probability * self.probability.clamp_min(1e-20).log()).sum(-1)

    def draws(self, steps, batch, generator):
        def draw(n, size):
            return torch.randint(n, (steps, size), device=self.table.device, generator=generator)

        if not len(self.early):
            return draw(len(self.source), batch)
        count = batch // 3
        return torch.cat([self.early[draw(len(self.early), count)], draw(len(self.source), batch - count)], 1)

    def __call__(self, rows, delta):
        ids = self.ids[rows]
        weights = self.table.index_select(0, ids.reshape(-1)).view(len(rows), ids.shape[1], -1)
        state = self.source[rows].float() + self.scale * delta
        logits = torch.bmm(weights, state.bfloat16()[:, :, None])[:, :, 0].float()
        logp = logits.masked_fill(self.duplicate[rows], -1e20).log_softmax(-1)
        return (self.negative_entropy[rows] - (logp * self.probability[rows]).sum(-1)).mean()


class Fit:
    """Only the particle parameters are trainable. Both heads share the same bank."""

    def __init__(self, table, banks, steps, seed):
        device = table.device
        expanded = expand(banks)
        scales = []
        self.pairs = []
        for stage in STAGES:
            scale = float(stack(banks, stage, 0).float().square().mean().sqrt())
            scales.append(scale)
            examples = expanded if stage == "plan" else banks
            source = stack(examples, stage, 0).to(device, torch.float32) / scale
            delta = stack(examples, stage, 1).to(device, torch.float32) / scale - source
            if not source.isfinite().all() or not delta.isfinite().all():
                raise ValueError("Non-finite ACE teacher responses")
            self.pairs.append((source, delta, delta.square().mean().clamp_min(1e-8)))

        self.predict = PlanLoss(table, expanded, scales[0])
        torch.manual_seed(seed)
        self.net = PlannerSlider(scales, device)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=RECIPE["learning_rate"],
            betas=tuple(RECIPE["betas"]),
            weight_decay=RECIPE["weight_decay"],
            fused=device.type == "cuda",
        )
        self.rng = torch.Generator(device=device).manual_seed(seed)
        batch = RECIPE["batch_size"]
        self.indices = [
            torch.randint(len(x), (steps, batch), generator=self.rng, device=device) for x, _, _ in self.pairs
        ]
        self.indices[0] = self.predict.draws(steps, batch, self.rng)
        self.step = 0

    def update(self):
        self.optimizer.zero_grad(set_to_none=True)
        terms = []
        for stage, (x, delta, scale), draws, noise in zip(STAGES, self.pairs, self.indices, RECIPE["noise"]):
            rows = draws[self.step]
            source = x.index_select(0, rows)
            source = source + noise * torch.randn(source.shape, generator=self.rng, device=x.device)
            shift = self.net.shift(source, stage)
            hidden = (shift - delta.index_select(0, rows)).square().mean() / scale
            term = RECIPE["hidden_weight"] * hidden
            if stage == "plan":
                term = term + self.predict(rows, shift)
            terms.append(term)
        loss = sum(terms) / len(terms)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), RECIPE["gradient_clip"], error_if_nonfinite=True
        )
        self.optimizer.step()
        self.step += 1
