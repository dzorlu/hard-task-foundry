"""Read-only frozen K=3 prelude-loop-coda Inkling-2 base model and K<=6 training sampler."""
from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 56
SEQ_LEN = 26
SWA_WINDOW = 2
TRAIN_TASK_KINDS = ("general", "hop_1", "hop_2", "hop_3", "hop_4", "hop_5")


def sample_training_batch(
    batch_size: int,
    task_kind: str,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a training batch `(seq, target)` where `seq` has shape `[B, 26]` (`input_ids = seq[:, :-1]`, `target = seq[:, -1]`).

    Supported training `task_kind` values: `"general"`, `"hop_1"`, `"hop_2"`, `"hop_3"`, `"hop_4"`, `"hop_5"`.
    """
    if task_kind not in TRAIN_TASK_KINDS:
        raise ValueError(f"Unsupported training task_kind={task_kind!r}; allowed: {TRAIN_TASK_KINDS}")

    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(int(seed))
    else:
        g.seed()

    B = int(batch_size)
    seq = torch.full((B, SEQ_LEN), 51, dtype=torch.long)
    seq[:, 0] = torch.randint(52, 56, (B,), generator=g)

    if task_kind == "general":
        ents = torch.rand(B, 16, generator=g).argsort(-1)[:, :8]
        vals = torch.randint(0, 16, (B, 8), generator=g)
        for j in range(8):
            seq[:, 1 + 2 * j] = ents[:, j]
            seq[:, 2 + 2 * j] = vals[:, j] + 32
        ia = torch.randint(0, 8, (B,), generator=g)
        ib = (ia + torch.randint(1, 8, (B,), generator=g)) % 8
        ea = ents.gather(1, ia[:, None]).squeeze(1)
        eb = ents.gather(1, ib[:, None]).squeeze(1)
        va = vals.gather(1, ia[:, None]).squeeze(1)
        vb = vals.gather(1, ib[:, None]).squeeze(1)
        op = torch.randint(0, 2, (B,), generator=g)
        ans = torch.where(op == 0, va ^ vb, va ^ vb ^ 5) + 32
        seq[:, 22] = torch.where(op == 0, torch.full((B,), 49), torch.full((B,), 50))
        seq[:, 23] = ea + 16
        seq[:, 24] = eb
        seq[:, 25] = ans
        return seq.to(device), ans.to(device)

    m = int(task_kind.split("_")[1])
    n_edges = m - 1
    ents = torch.rand(B, 16, generator=g).argsort(-1)
    chain = ents[:, :m]
    term_d = ents[:, m : m + 3]
    pool_d = ents[:, m + 3 :]
    tv = torch.randint(32, 48, (B, 1), generator=g)
    dv = torch.randint(32, 48, (B, 3), generator=g)
    te = torch.cat([chain[:, m - 1 : m], term_d], dim=1)
    tval = torch.cat([tv, dv], dim=1)
    perm = torch.rand(B, 4, generator=g).argsort(-1)
    te, tval = te.gather(1, perm), tval.gather(1, perm)
    for j in range(4):
        seq[:, 1 + 2 * j] = te[:, j]
        seq[:, 2 + 2 * j] = tval[:, j]
    for s in range(7):
        seq[:, 9 + 2 * s] = pool_d[:, s % pool_d.shape[1]]
        seq[:, 10 + 2 * s] = pool_d[:, (s + 2) % pool_d.shape[1]] + 16
    if n_edges > 0:
        sp = torch.rand(B, 7, generator=g).argsort(-1)[:, :n_edges].sort(-1).values
        r = torch.arange(B)
        for hi in range(n_edges):
            p = 9 + 2 * sp[:, hi]
            seq[r, p] = chain[:, hi]
            seq[r, p + 1] = chain[:, hi + 1] + 16
    seq[:, 23] = 48
    seq[:, 24] = chain[:, 0]
    seq[:, 25] = tv.squeeze(1)
    return seq.to(device), tv.squeeze(1).to(device)


class QKL2Clip(nn.Module):
    def __init__(self, d_head: int, max_norm: float = 6.0):
        super().__init__()
        self.max_norm = max_norm
        self.scale = nn.Parameter(torch.full((d_head,), 6.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return x * torch.clamp(self.max_norm / n, max=1.0) * self.scale


class ShortConv2(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=2, padding=0, groups=d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x.transpose(1, 2), (1, 0))).transpose(1, 2)


class InklingMessageGate(nn.Module):
    def __init__(self, d: int, rank: int = 16):
        super().__init__()
        self.nh = nn.RMSNorm(d)
        self.nm = nn.RMSNorm(d)
        self.down = nn.Linear(2 * d, rank, bias=False)
        self.fg = nn.Linear(rank, d, bias=True)
        self.mg = nn.Linear(rank, d, bias=True)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        z = self.down(torch.cat([self.nh(h), self.nm(m)], dim=-1))
        return (1.0 - torch.tanh(self.fg(z))) * h + torch.tanh(self.mg(z)) * m


class InklingLayer(nn.Module):
    def __init__(self, d: int = 96, h: int = 4, d_mlp: int = 192, is_loop: bool = False):
        super().__init__()
        self.is_loop = is_loop
        self.nh, self.dh = h, d // h
        if is_loop:
            self.msg_gate = InklingMessageGate(d, rank=16)
        self.n1 = nn.RMSNorm(d)
        self.sconv = ShortConv2(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_clip = QKL2Clip(self.dh)
        self.k_clip = QKL2Clip(self.dh)
        self.n2 = nn.RMSNorm(d)
        self.gate_proj = nn.Linear(d, d_mlp, bias=True)
        self.up_proj = nn.Linear(d, d_mlp, bias=True)
        self.down_proj = nn.Linear(d_mlp, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        bias: torch.Tensor,
        msg: torch.Tensor | None = None,
        lora_fn=None,
        layer_idx: int = 0,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        B, T, D = x.shape
        if self.is_loop and msg is not None:
            x = self.msg_gate(x, msg)
        h = self.n1(x)
        hc = self.sconv(h)
        q = self.q_proj(h)
        k = self.k_proj(hc)
        v = self.v_proj(hc)
        if lora_fn is not None:
            q = q + lora_fn(layer_idx, "q_proj", h, pass_idx)
            k = k + lora_fn(layer_idx, "k_proj", hc, pass_idx)
            v = v + lora_fn(layer_idx, "v_proj", hc, pass_idx)
        q = self.q_clip(q.view(B, T, self.nh, self.dh)).transpose(1, 2)
        k = self.k_clip(k.view(B, T, self.nh, self.dh)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.dh).transpose(1, 2)
        att = ((q @ k.transpose(-1, -2)) * (self.dh ** -0.5) + bias).softmax(-1)
        yin = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        yo = self.o_proj(yin)
        if lora_fn is not None:
            yo = yo + lora_fn(layer_idx, "o_proj", yin, pass_idx)
        x = x + yo
        m = self.n2(x)
        g, u = self.gate_proj(m), self.up_proj(m)
        act = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))
        return x + self.down_proj(act)


class InklingLoopLM(nn.Module):
    """Frozen K=3 Prelude (2) + Shared Looped Middle (4) + Coda (2) Language Model."""

    def __init__(self, d: int = 96, h: int = 4, d_mlp: int = 192):
        super().__init__()
        self.d_model = d
        self.n_heads = h
        self.d_mlp = d_mlp
        self.emb = nn.Embedding(VOCAB_SIZE, d)
        self.pos_emb = nn.Embedding(SEQ_LEN, d)
        self.layers = nn.ModuleList([InklingLayer(d, h, d_mlp, is_loop=(2 <= i < 6)) for i in range(8)])
        self.pass_proj = nn.Linear(d, d, bias=True)
        self.retain_proj = nn.Linear(d, d, bias=False)
        self.coda_proj = nn.Linear(d, d, bias=False)
        self.final_norm = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, VOCAB_SIZE, bias=False)

    def _biases(self, T: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.arange(T, device=device)
        diff = idx[:, None] - idx[None, :]
        neg = torch.tensor(-1e9, device=device, dtype=dtype)
        zero = torch.tensor(0.0, device=device, dtype=dtype)
        swa = torch.where((diff >= 0) & (diff < SWA_WINDOW), zero, neg)
        full = torch.where(diff >= 0, zero, neg)
        return swa, full

    def forward(self, input_ids: torch.Tensor, num_passes: int = 3, adapter=None) -> torch.Tensor:
        if num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {num_passes}")
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.emb(input_ids) + self.pos_emb(pos)
        swa_b, full_b = self._biases(T, input_ids.device, h.dtype)
        lora_fn = adapter.lora_delta if adapter is not None else None

        for i in (0, 1):
            h = self.layers[i](h, swa_b, msg=None, lora_fn=lora_fn, layer_idx=i, pass_idx=0)

        h_pre = h
        state_msg = None
        loop_state = adapter.init_loop_state(h_pre) if adapter is not None else ()

        for p in range(num_passes):
            cur = self.layers[2](h_pre, swa_b, msg=state_msg, lora_fn=lora_fn, layer_idx=2, pass_idx=p)
            base_in = cur
            cur = self.layers[3](cur, swa_b, msg=None, lora_fn=lora_fn, layer_idx=3, pass_idx=p)
            cur = self.layers[4](cur, swa_b, msg=None, lora_fn=lora_fn, layer_idx=4, pass_idx=p)
            cur = self.layers[5](cur, full_b, msg=None, lora_fn=lora_fn, layer_idx=5, pass_idx=p)

            hop_delta = cur - base_in
            transported = self.pass_proj(hop_delta) + (0.0 if state_msg is None else self.retain_proj(state_msg))

            if adapter is not None:
                state_msg, loop_state = adapter.post_pass_step(
                    p, h_pre, hop_delta, state_msg, transported, loop_state
                )
            else:
                state_msg = transported

        exit_in = h_pre + hop_delta + (0.0 if state_msg is None else state_msg)
        if adapter is not None:
            exit_in = adapter.align_for_coda(num_passes - 1, h_pre, exit_in, loop_state)
        raw_exit = self.coda_proj(exit_in)

        h_coda = raw_exit
        for i in (6, 7):
            h_coda = self.layers[i](h_coda, swa_b, msg=None, lora_fn=lora_fn, layer_idx=i, pass_idx=0)

        return self.lm_head(self.final_norm(h_coda))


def load_frozen_base_model(
    ckpt_path: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> InklingLoopLM:
    if ckpt_path is None:
        ckpt_path = Path(__file__).resolve().parent / "base_k3.pt"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = InklingLoopLM()
    model.load_state_dict(state, strict=True)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model
