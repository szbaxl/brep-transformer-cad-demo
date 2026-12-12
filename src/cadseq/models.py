"""Edge-aware face attention and condition-dependent sequence decoders."""

import math
import torch
from torch import nn
import torch.nn.functional as F
from .instances import candidate_instances


class GraphAttention(nn.Module):
    def __init__(self, d=64, heads=4):
        super().__init__()
        self.heads = heads
        self.d = d
        self.qkv = nn.Linear(d, 3 * d)
        self.edge_bias = nn.Linear(7, heads, bias=False)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x, adj, edge, valid):
        b, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q, k, v = [
            a.view(b, n, self.heads, d // self.heads).transpose(1, 2) for a in (q, k, v)
        ]
        logits = q @ k.transpose(-1, -2) / math.sqrt(d // self.heads) + self.edge_bias(
            edge
        ).permute(0, 3, 1, 2)
        allowed = (adj.bool() & valid[:, None, :]) | torch.eye(
            n, device=x.device, dtype=torch.bool
        )[None]
        a = logits.masked_fill(~allowed[:, None], -1e4).softmax(-1)
        h = (a @ v).transpose(1, 2).reshape(b, n, d)
        x = self.norm(x + self.out(h))
        return self.norm2(x + self.ff(x)) * valid[..., None]


class Recognizer(nn.Module):
    def __init__(self, kind="gat", d=64):
        super().__init__()
        self.kind = kind
        self.input = nn.Sequential(nn.Linear(30, d), nn.GELU(), nn.LayerNorm(d))
        self.layers = (
            nn.ModuleList([GraphAttention(d) for _ in range(2)])
            if kind == "gat"
            else nn.ModuleList()
        )
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))

    def forward(self, b):
        x = self.input(b["x"])
        for layer in self.layers:
            x = layer(x, b["adj"], b["edge"], b["valid"])
        return self.head(x)


class Planner(nn.Module):
    def __init__(
        self, condition="predicted", decoder="transformer", graph=True, d=64, max_len=16
    ):
        super().__init__()
        self.condition = condition
        self.decoder_kind = decoder
        self.max_len = max_len
        self.input = nn.Linear(30 + (0 if condition == "geometry" else 4), d)
        self.graph = (
            nn.ModuleList([GraphAttention(d) for _ in range(2)])
            if graph
            else nn.ModuleList()
        )
        self.token = nn.Embedding(8, d, padding_idx=0)
        self.param_input = nn.Linear(7, d, bias=False)
        self.position = nn.Embedding(max_len, d)
        if decoder == "transformer":
            self.decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(
                    d, 4, dim_feedforward=2 * d, dropout=0.05, batch_first=True
                ),
                2,
            )
        else:
            self.initial = nn.Linear(d, d)
            self.decoder = nn.GRU(2 * d, d, batch_first=True)
        self.op_head = nn.Linear(d, 8)
        self.param_heads = nn.ModuleList([nn.Linear(d, 7) for _ in range(8)])

    def memory(self, b, probabilities=None):
        if self.condition == "geometry":
            x = b["x"]
        elif self.condition == "oracle":
            x = torch.cat([b["x"], F.one_hot(b["labels"].clamp_min(0), 4).float()], -1)
        else:
            if probabilities is None:
                raise ValueError(
                    "Predicted-feature planner requires recognizer probabilities"
                )
            x = torch.cat([b["x"], probabilities], -1)
        valid = b["valid"]
        adj = b["adj"]
        edge = b["edge"]
        if self.graph and self.condition != "geometry":
            probs = x[..., -4:]
            grouped = []
            for i in range(len(x)):
                n = int(valid[i].sum())
                groups, relation = candidate_instances(
                    b["x"][i, :n].detach().cpu().numpy(),
                    adj[i, :n, :n].detach().cpu().numpy(),
                    probs[i, :n].detach().cpu().numpy(),
                )
                grouped.append((groups, relation))
            n = x.shape[1]
            extra = max(len(g) for g, _ in grouped)
            total = n + extra
            merged = x.new_zeros(len(x), total, x.shape[-1])
            merged[:, :n] = x
            newvalid = torch.zeros(len(x), total, device=x.device, dtype=torch.bool)
            newvalid[:, :n] = valid
            newadj = torch.eye(total, device=x.device).repeat(len(x), 1, 1)
            newadj[:, :n, :n] = adj
            newedge = x.new_zeros(len(x), total, total, 7)
            newedge[:, :n, :n] = edge
            for i, (groups, relation) in enumerate(grouped):
                for j, group in enumerate(groups):
                    merged[i, n + j] = x[i, group].mean(0)
                    newvalid[i, n + j] = True
                    newadj[i, n + j, group] = 1
                    newadj[i, group, n + j] = 1
                newadj[i, n : n + len(groups), n : n + len(groups)] = torch.as_tensor(
                    relation, device=x.device
                )
            x, valid, adj, edge = merged, newvalid, newadj, newedge
        x = self.input(x)
        for layer in self.graph:
            x = layer(x, adj, edge, valid)
        return x, valid

    def forward(
        self, b, previous_tokens, previous_params, probabilities=None, memory=None
    ):
        mem, memvalid = self.memory(b, probabilities) if memory is None else memory
        l = previous_tokens.shape[1]
        x = (
            self.token(previous_tokens)
            + self.param_input(previous_params)
            + self.position(torch.arange(l, device=mem.device))[None]
        )
        if self.decoder_kind == "transformer":
            causal = torch.triu(
                torch.ones(l, l, dtype=torch.bool, device=mem.device), diagonal=1
            )
            h = self.decoder(
                x,
                mem,
                tgt_mask=causal,
                tgt_key_padding_mask=previous_tokens.eq(0),
                memory_key_padding_mask=~memvalid,
            )
        else:
            context = (mem * memvalid[..., None]).sum(1) / memvalid.sum(1, keepdim=True)
            h, _ = self.decoder(
                torch.cat([x, context[:, None].expand(-1, l, -1)], -1),
                self.initial(context)[None],
            )
        raw = torch.stack([head(h) for head in self.param_heads], -2)
        continuous = torch.cat([raw[..., :6].sigmoid(), raw[..., 6:].tanh()], -1)
        return self.op_head(h), continuous

    @torch.no_grad()
    def generate(self, b, probabilities=None, max_len=12):
        self.eval()
        memory = self.memory(b, probabilities)
        mem = memory[0]
        bs = len(mem)
        t = torch.ones(bs, 1, dtype=torch.long, device=mem.device)
        p = torch.zeros(bs, 1, 7, device=mem.device)
        done = torch.zeros(bs, dtype=torch.bool, device=mem.device)
        outputs = []
        values = []
        states = [0] * bs
        base_top = torch.zeros(bs, device=mem.device)
        for step in range(max_len):
            logits, heads = self(b, t, p, probabilities, memory)
            logits = logits[:, -1]
            # State 0 initial sketch; 1 initial extrude; 2 optional sketch/EOS; 3 Boolean extrude.
            for i, state in enumerate(states):
                allowed = (
                    [2] if done[i] else {0: [3], 1: [5], 2: [4, 2], 3: [6, 7]}[state]
                )
                mask = torch.ones(8, dtype=torch.bool, device=mem.device)
                mask[allowed] = False
                logits[i, mask] = -torch.inf
            next_token = logits.argmax(-1)
            next_param = heads[:, -1][
                torch.arange(bs, device=mem.device), next_token
            ].clone()
            for i, token in enumerate(next_token.tolist()):
                if token == 5:
                    base_top[i] = p[i, 1, 2] + next_param[i, 6]
                elif token == 4:
                    next_param[i, 2] = base_top[i]
            outputs.append(next_token)
            values.append(next_param)
            for i, v in enumerate(next_token.tolist()):
                if v == 2:
                    done[i] = True
                else:
                    states[i] = {3: 1, 5: 2, 4: 3, 6: 2, 7: 2}[v]
            t = torch.cat([t, next_token[:, None]], 1)
            p = torch.cat([p, next_param[:, None]], 1)
            if done.all():
                break
        return torch.stack(outputs, 1), torch.stack(values, 1)
