"""PURPOSE: Train the K seeds of one run in lockstep on one device with torch.func: one vmapped forward / backward
    over K stacked copies of the model per step, one optimizer step, one per-model clip and one EMA update over the
    stacked tensors (owner 2026-12-11: several models at once on the TPU; bench: 8 models cost 1.6 x one step).
TAGS: vmap, stacked models, seeds in lockstep, ensemble fit, torch.func, functional_call, tpu throughput
PITFALLS: the K models see the SAME batches in the same order (the order the FIRST member's seed gives a solo run):
    the seeds differ in their init and their dropout masks, not in their data order (a solo run of another seed
    shuffles differently); every member keeps its own history, tracker, best weights, EMA and checkpoint in the solo
    format (a solo ``Trainer.fit`` resumes it, and ``fit_stacked`` resumes solo checkpoints whose optimizer step and
    EMA count agree); members whose early stopping fires leave the stack, the rest go on; the switches this file does
    not reproduce are refused before anything runs (``_refuse``).
"""

import contextlib
import copy
import dataclasses
import time
from dataclasses import dataclass, field

import torch
from torch.func import functional_call, grad_and_value, vmap

from nig_timenet_torch.core.seeds import epoch_seed, seed_everything
from nig_timenet_torch.trainer import checkpoint, fit_state
from nig_timenet_torch.trainer.groups import BATCH_ORDERS, group_batches, row_groups
from nig_timenet_torch.trainer.identity import RunIdentity
from nig_timenet_torch.trainer.log_groups import tensor_logs
from nig_timenet_torch.trainer.loss_balance import NoBalance
from nig_timenet_torch.trainer.selection_metric import SELECTION_METRICS
from nig_timenet_torch.trainer.tracker import BestTracker
from nig_timenet_torch.trainer.trainer import FitResult, FitSettings, Trainer, _on_device_if_it_fits

__all__ = ["Member", "fit_stacked"]


@dataclass
class Member:
    """One seed of the stack: its Trainer (own model and optimizer), FitSettings and run folder."""
    trainer: Trainer
    settings: FitSettings
    run_dir: object = None
    identity: RunIdentity | None = None
    trace_batches: list | None = None   # with ``settings.trace``: as ``Trainer.fit``'s (log-only)
    # filled by fit_stacked
    tracker: BestTracker | None = field(default=None, repr=False)
    ema: object = field(default=None, repr=False)
    history: list = field(default_factory=list, repr=False)
    best_weights: dict | None = field(default=None, repr=False)


def _refuse(members: list[Member]) -> None:
    """The switches whose behaviour this file does not reproduce raise here (before anything runs)."""
    if not members:
        raise ValueError("fit_stacked needs at least one member")
    base = dataclasses.replace(members[0].settings, seed=0)
    for m in members:
        t, s = m.trainer, m.settings
        if dataclasses.replace(s, seed=0) != base:
            raise ValueError("stacked members must share every FitSettings field but the seed")
        bad = [name for name, on in (
            ("Kendall weighting", t.uncertainty_layer is not None),
            ("a loss balancer", type(t.balancer) is not NoBalance),
            ("day weights", s.day_weights is not None), ("lr_per_step", s.lr_per_step is not None),
            ("batch_by groups", s.batch_by != "rows"), ("autocast", t.amp_dtype is not None),
            ("batch_order " + s.batch_order, BATCH_ORDERS.entry(s.batch_order).meta["needs_times"]))
            if on]
        if bad:
            raise ValueError(f"fit_stacked does not reproduce {bad}: train these members one by one (Trainer.fit)")
        if t.objectives is not None and not t._branch_clipper().disjoint:
            raise ValueError("fit_stacked clips disjoint branches only")
    shapes = [[(n, p.shape) for n, p in m.trainer.model.named_parameters()] for m in members]
    if any(s != shapes[0] for s in shapes):
        raise ValueError("stacked members must have the same parameters (names and shapes)")


class _Stack:
    """The active members' parameters, buffers, optimizer state and EMA copies as (K, ...) tensors."""

    def __init__(self, members: list[Member], base: torch.nn.Module, trained: list[str], branches):
        self.members, self.base, self.trained, self.branches = members, base, trained, branches
        models = [m.trainer.model for m in members]
        named = [dict(mo.named_parameters()) for mo in models]
        bufs = [dict(mo.named_buffers()) for mo in models]
        with torch.no_grad():
            self.params = {n: torch.stack([d[n].detach() for d in named]) for n in named[0]}
            self.buffers = {n: torch.stack([d[n].detach() for d in bufs]) for n in bufs[0]}
        self.opt = self._optimizer(members, named)
        self.ema = None
        if members[0].ema is not None:
            emas = [m.ema for m in members]
            counts = {e.updates for e in emas}
            if len(counts) != 1:
                raise ValueError(f"stacked members' EMA counts differ ({sorted(counts)}): train them one by one")
            self.ema_updates, self.ema_decay = counts.pop(), emas[0].decay
            self.ema = {k: torch.stack([e.shadow[k] for e in emas]) for k in emas[0].shadow}

    def _optimizer(self, members, named):
        """One optimizer of the members' class and param groups over the stacked tensors; the members' state (if
        any) stacked into it."""
        ref = members[0].trainer.optimizer
        ids = {id(p): n for n, p in named[0].items()}
        groups, self._group_src = [], []
        for i, g in enumerate(ref.param_groups):
            params = [self.params[ids[id(p)]] for p in g["params"] if ids[id(p)] in self.trained]
            if params:
                groups.append({**{k: v for k, v in g.items() if k != "params"}, "params": params})
                self._group_src.append(i)
        opt = type(ref)(groups)
        self._names = {id(p): n for n, p in self.params.items()}
        states = [[m.trainer.optimizer.state.get(d[n]) for m, d in zip(members, named, strict=True)]
                  for n in self.trained]
        for n, per in zip(self.trained, states, strict=True):
            if all(s is None or not s for s in per):
                continue
            if any(s is None or not s for s in per):
                raise ValueError(f"only some stacked members have optimizer state for {n}: train them one by one")
            out = {}
            for key, v0 in per[0].items():
                if torch.is_tensor(v0) and v0.dim() > 0:
                    out[key] = torch.stack([s[key] for s in per])
                else:
                    if any(not _same(s[key], v0) for s in per):
                        raise ValueError(f"stacked members' optimizer {key!r} differs ({n}): train them one by one")
                    out[key] = v0.clone() if torch.is_tensor(v0) else v0
            opt.state[self.params[n]] = out
        return opt

    def set_lr(self, member: Member) -> None:
        """The lr the first member's ``_begin_epoch`` set this epoch, group by group."""
        src = member.trainer.optimizer.param_groups
        for g, i in zip(self.opt.param_groups, self._group_src, strict=True):
            g["lr"] = src[i]["lr"]

    @torch.no_grad()
    def clip(self, grads: dict, max_norm: float) -> None:
        """Every model's own clip: per branch (objectives) or over all its gradients, as ``Trainer.train_step``."""
        for names in self.branches:
            present = [n for n in names if n in grads]
            if not present:
                continue
            flat = torch.cat([grads[n].flatten(1).float() for n in present], dim=1)
            coef = (max_norm / (torch.linalg.vector_norm(flat, dim=1) + 1e-6)).clamp(max=1.0)
            torch._foreach_mul_([grads[n] for n in present],
                                [coef.view(-1, *[1] * (grads[n].dim() - 1)).to(grads[n].dtype) for n in present])

    @torch.no_grad()
    def step(self, grads: dict) -> None:
        for n in self.trained:
            self.params[n].grad = grads[n]
        self.opt.step()
        for n in self.trained:
            self.params[n].grad = None
        if self.ema is not None:
            d = min(self.ema_decay, (1.0 + self.ema_updates) / (10.0 + self.ema_updates))
            live = {**self.params, **self.buffers}
            keys = [k for k, v in self.ema.items() if v.dtype.is_floating_point]
            torch._foreach_lerp_([self.ema[k] for k in keys], [live[k] for k in keys], 1.0 - d)
            for k, v in self.ema.items():
                if not v.dtype.is_floating_point:
                    v.copy_(live[k])
            self.ema_updates += 1

    @torch.no_grad()
    def unstack(self) -> None:
        """Write the stacked tensors back into every member's model, optimizer state and EMA copy."""
        for i, m in enumerate(self.members):
            for n, p in m.trainer.model.named_parameters():
                p.copy_(self.params[n][i])
            for n, b in m.trainer.model.named_buffers():
                b.copy_(self.buffers[n][i])
            named = dict(m.trainer.model.named_parameters())
            for n in self.trained:
                st = self.opt.state.get(self.params[n])
                if st:
                    m.trainer.optimizer.state[named[n]] = {
                        k: (v[i].clone() if torch.is_tensor(v) and v.dim() > 0 else
                            (v.clone() if torch.is_tensor(v) else v)) for k, v in st.items()}
            if self.ema is not None:
                for k, v in self.ema.items():
                    m.ema.shadow[k].copy_(v[i])
                m.ema.updates = self.ema_updates


def _same(a, b) -> bool:
    return bool(torch.equal(a, b)) if torch.is_tensor(a) else a == b


def _probe(t: Trainer, x, y, batch_size: int) -> list[str]:
    """One solo step's gradients on the first batch: the parameters it reaches (the others keep ``grad=None`` there,
    so the optimizer skips them; they must not take a zero gradient's weight decay / momentum here either). A model
    whose training forward changes a buffer (BatchNorm moving statistics, a router's balancing bias) is refused: the
    stacked step does not carry those updates back. The model's weights and buffers are left as they were."""
    dev = t.device
    ix = (group_batches(row_groups(x), batch_size, shuffle=False)[0] if t.group_channel
          else torch.arange(min(batch_size, len(x))))
    gb = None if t.row_times is None else t.row_times[ix].to(dev)
    bufs = dict(t.model.named_buffers())
    saved = {k: v.detach().clone() for k, v in bufs.items()}
    t.model.train()
    t.optimizer.zero_grad(set_to_none=True)
    t.compute_losses(x[ix].to(dev), {k: v[ix].to(dev) for k, v in y.items()}, training=True, groups=gb)[0].backward()
    names = [n for n, p in t.model.named_parameters() if p.grad is not None]
    t.optimizer.zero_grad(set_to_none=True)
    changed = [k for k, v in bufs.items() if not torch.equal(v, saved[k])]
    with torch.no_grad():
        for k, v in bufs.items():
            v.copy_(saved[k])
    if changed:
        raise ValueError(f"fit_stacked: the model's training forward changes the buffers {changed} (moving statistics "
                         f"or a balancing bias); the stacked step does not carry them back: train one by one")
    return names


def _branches(t: Trainer, names: list[str]) -> list[list[str]]:
    """Parameter names per clipped group: one per objective (branched), else one group of every parameter."""
    if t.objectives is None:
        return [list(names)]
    ids = {id(p): n for n, p in t.model.named_parameters()}
    return [[ids[id(p)] for p in params] for params in t._branch_params()]


def _copy_model(model: torch.nn.Module) -> torch.nn.Module:
    """A deep copy without the non-leaf tensors a forward left on the modules (cached activations; deepcopy refuses
    them): they become None in the copy."""
    memo = {id(v): None for mod in model.modules() for v in vars(mod).values()
            if torch.is_tensor(v) and not v.is_leaf}
    return copy.deepcopy(model, memo)


def math_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """``scaled_dot_product_attention`` as plain matmuls: torch_tpu's fused kernel does not run under vmap ("Cannot
    access storage of TensorWrapper") and CUDA's efficient-attention backward has no vmap batching rule (a per-member
    fallback loop, seen on a T4 2026-12-11); used for every stacked step (short windows: the score matrix is small)."""
    if enable_gqa and k.shape[-3] != q.shape[-3]:
        rep = q.shape[-3] // k.shape[-3]
        k, v = k.repeat_interleave(rep, dim=-3), v.repeat_interleave(rep, dim=-3)
    s = q @ k.transpose(-2, -1) * (scale if scale is not None else q.shape[-1] ** -0.5)
    if is_causal:
        n, m = q.shape[-2], k.shape[-2]
        s = s.masked_fill(torch.ones(n, m, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    if attn_mask is not None:
        s = s.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else s + attn_mask
    w = torch.softmax(s, dim=-1)
    if dropout_p > 0:
        w = torch.nn.functional.dropout(w, dropout_p)
    return w @ v


@contextlib.contextmanager
def _attention(math: bool):
    if not math:
        yield
        return
    fused = torch.nn.functional.scaled_dot_product_attention
    torch.nn.functional.scaled_dot_product_attention = math_sdpa
    try:
        yield
    finally:
        torch.nn.functional.scaled_dot_product_attention = fused


class _LossModule(torch.nn.Module):
    """model + the trainer's losses as ONE module, so the functional parameters are in place while the losses run
    (a model's ``regularization_loss`` / ``extra_losses`` may read its weights after the forward)."""

    def __init__(self, lt: Trainer, base: torch.nn.Module):
        super().__init__()
        self.model, self.lt = base, lt

    def forward(self, x, y, gb):
        total, raw, per, stats = self.lt.compute_losses(x, y, training=True, outputs=self.model(x), groups=gb)
        return total, tensor_logs(total, raw, per, stats)


def _step_fn(lt: Trainer, base: torch.nn.Module):
    """vmap over the K models of (gradient, logs) of the trainer's own losses on one batch shared by all (attention
    as plain matmuls on every device, see ``math_sdpa``)."""
    module = _LossModule(lt, base)

    def loss(p, b, x, y, gb):
        state = {**{f"model.{n}": v for n, v in p.items()}, **{f"model.{n}": v for n, v in b.items()}}
        return functional_call(module, state, (x, y, gb))

    fn = vmap(grad_and_value(loss, has_aux=True), in_dims=(0, 0, None, None, None), randomness="different")
    def step(*args):
        with _attention(True):
            return fn(*args)
    return step


def _train_epoch(stack: _Stack, step_fn, lead: Trainer, x, y, settings: FitSettings) -> list[dict]:
    """One pass over the batches of the lead member's order; per member the batch-size weighted mean of every log."""
    dev = lead.device
    batches = (group_batches(row_groups(x), settings.batch_size) if lead.group_channel else
               BATCH_ORDERS.entry(settings.batch_order).meta["fn"](len(x), settings.batch_size, lead.row_times,
                                                                   settings.time_block_bars))
    stack.base.train()
    sums: dict[str, torch.Tensor] = {}
    for ix in batches:
        gb = None if lead.row_times is None else lead.row_times[ix].to(dev)
        grads, (_, logs) = step_fn(stack.params, stack.buffers, x[ix].to(dev), {k: v[ix].to(dev) for k, v in y.items()},
                                   gb)
        grads = {n: grads[n] for n in stack.trained}
        if settings.grad_clip_norm is not None:
            stack.clip(grads, settings.grad_clip_norm)
        stack.step(grads)
        for k, v in logs.items():
            w = v.detach().float() * len(ix)
            sums[k] = w if k not in sums else sums[k] + w
    host = {k: (v / len(x)).tolist() for k, v in sums.items()}      # the epoch's one sync
    return [{k: v[i] for k, v in host.items()} for i in range(len(stack.members))]


def _start(members: list[Member], x_train, y_train) -> None:
    for m in members:
        t, s = m.trainer, m.settings
        t._check_fit(s, m.run_dir, m.identity, x_train, None)
        t.day_weighter = None
        seed_everything(s.seed)
        m.tracker = BestTracker(s.early_stop, SELECTION_METRICS.entry(t.selection_metric).meta["higher_is_better"])
        m.ema, m.history, m.best_weights = t._start_or_resume(s, m.run_dir, m.identity, True, m.tracker)
        t.ema = m.ema
        if t.objectives is not None:
            t.audit_report = t._audit(x_train, y_train, s.batch_size)
            fit_state.save_branch_audit(m.run_dir, t.audit_report)


def fit_stacked(members: list[Member], x_train, y_train, x_val, y_val, *, deadline: float | None = None,
                on_epoch=None) -> list[FitResult]:
    """``Trainer.fit`` for every member at once (one vmapped step for the active members). Each member's epoch rows,
    selection, best weights, checkpoint and final weights follow ``Trainer.fit``; the members train on the first
    member's batch order. ``on_epoch(member_index, row)``: progress only. Returns one FitResult per member."""
    _refuse(members)
    lead = members[0].trainer
    x_train, y_train, x_val, y_val = _on_device_if_it_fits(lead.device, x_train, y_train, x_val, y_val)
    _start(members, x_train, y_train)
    names = _probe(lead, x_train, y_train, members[0].settings.batch_size)
    branches = _branches(lead, names)
    base = _copy_model(lead.model)      # a real copy: a model's regularization_loss reads its device
    lt = copy.copy(lead)
    lt.model = base            # the losses read the model's extra losses from the functional forward
    step_fn = _step_fn(lt, base)
    longest, epochs = 0.0, members[0].settings.epochs
    for epoch in range(min(len(m.history) for m in members), epochs):
        active = [m for m in members if len(m.history) == epoch and not m.tracker.should_stop()]
        if not active:
            continue
        if deadline is not None and longest and time.monotonic() + longest > deadline:
            break
        t0 = time.monotonic()
        lrs = [m.trainer._begin_epoch(epoch, m.settings, m.trainer.schedules) for m in active]
        torch.manual_seed(epoch_seed(active[0].settings.seed, epoch))   # the lead's order, as its solo run
        stack = _Stack(active, base, names, branches)
        stack.set_lr(active[0])
        logs = _train_epoch(stack, step_fn, active[0].trainer, x_train, y_train, active[0].settings)
        stack.unstack()
        for m, lr, tl in zip(active, lrs, logs, strict=True):
            t = m.trainer
            row = {"epoch": epoch + 1, "lr": lr, **{f"train_{k}": v for k, v in tl.items()}}
            val = t._evaluate_with(None if m.ema is None else m.ema.shadow, x_val, y_val, m.settings.batch_size,
                                   t.val_times)
            row.update({f"val_{k}": v for k, v in val.items()})
            if m.settings.trace:
                row.update(t._trace(x_train, y_train, m.settings.batch_size, m.trace_batches))
                row["trace_epoch_seconds"] = time.monotonic() - t0     # the stack's epoch so far (shared)
            m.history.append(row)
            if on_epoch is not None:
                on_epoch(members.index(m), dict(row))
            if m.tracker.update(epoch + 1, row["val_selection_metric"]):
                m.best_weights = fit_state.clone_state(t.model) if m.ema is None else m.ema.weights()
                fit_state.save_best_weights(m.run_dir, m.best_weights, m.tracker, t.selection_metric)
            if m.run_dir is not None:
                checkpoint.save_checkpoint(m.run_dir, t._state(epoch + 1, m.tracker, m.history, m.identity, m.ema))
        longest = max(longest, time.monotonic() - t0)
    out = []
    for m in members:
        restored = fit_state.finish_weights(m.trainer.model, m.best_weights, m.settings.early_stop.restore_best_weights,
                                            m.ema)
        stop = m.tracker.should_stop()
        out.append(FitResult(m.history, len(m.history), m.tracker.best_epoch, m.tracker.best, stop, restored,
                             stop or len(m.history) >= m.settings.epochs))
    return out
