import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(z):
            return z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)

class FFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
    def forward(self, x):
        return self.net(x)

class MoEFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, n_experts=8, top_k=2,
                 mode="none", aux_loss_coef=0.01, bias_step=0.001):
        super().__init__()
        assert 1 <= top_k <= n_experts
        self.n_experts, self.top_k = n_experts, top_k
        self.mode, self.aux_loss_coef = mode, aux_loss_coef
        self.bias_step = bias_step
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([FFN(d_model, d_ff) for _ in range(n_experts)])
        self.register_buffer("routing_bias", torch.zeros(n_experts))
        self.register_buffer("last_counts", torch.zeros(n_experts))

    def forward(self, x):
        # x: [batch, seq, hidden]
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        router_logits = self.router(flat).float()
        probs = router_logits.softmax(dim=-1)

        # Loss-free bias changes expert selection only.
        selection_scores = router_logits + (
            self.routing_bias if self.mode == "loss_free" else 0.0
        )
        selected = selection_scores.topk(self.top_k, dim=-1).indices
        combine = probs.gather(1, selected)
        combine = combine / combine.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        output = torch.zeros_like(flat)
        counts = torch.bincount(selected.reshape(-1), minlength=self.n_experts).float()

        # Simple reference implementation. It is intentionally not optimized
        # for throughput; dispatch kernels can be added after correctness tests.
        for expert_id, expert in enumerate(self.experts):
            token_pos, slot_pos = torch.where(selected == expert_id)
            if token_pos.numel() == 0:
                continue
            expert_out = expert(flat.index_select(0, token_pos))
            weights = combine[token_pos, slot_pos].unsqueeze(-1).to(expert_out.dtype)
            output.index_add_(0, token_pos, expert_out * weights)

        aux_loss = flat.new_zeros(())
        if self.mode == "aux":
            importance = probs.mean(dim=0)
            load = counts / (flat.shape[0] * self.top_k)
            aux_loss = self.aux_loss_coef * self.n_experts * torch.sum(importance * load)

        with torch.no_grad():
            self.last_counts.copy_(counts)

        return output.view(shape), aux_loss

    @torch.no_grad()
    def update_loss_free_bias(self):
        if self.mode != "loss_free":
            return
        total = self.last_counts.sum().clamp_min(1.0)
        mean_load = total / self.n_experts
        overloaded = self.last_counts > mean_load
        underloaded = self.last_counts < mean_load
        self.routing_bias[overloaded] -= self.bias_step
        self.routing_bias[underloaded] += self.bias_step

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, use_moe=False,
                 n_experts=8, top_k=2, moe_mode="none",
                 aux_loss_coef=0.01, bias_step=0.001):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        if use_moe:
            self.ffn = MoEFeedForward(d_model, d_ff, n_experts, top_k,
                                      moe_mode, aux_loss_coef, bias_step)
        else:
            self.ffn = FFN(d_model, d_ff)
        self.is_moe = use_moe

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        if self.is_moe:
            y, aux = self.ffn(self.ln2(x))
        else:
            y, aux = self.ffn(self.ln2(x)), x.new_zeros(())
        return x + y, aux

class MTPModule(nn.Module):
    """Sequential future-token module: [backbone hidden, previous-token embedding] -> future hidden."""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.proj = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.mlp = FFN(d_model, d_ff)
    def forward(self, hidden, previous_token_embedding):
        z = self.proj(torch.cat([hidden, previous_token_embedding], dim=-1))
        z = self.norm(z)
        return z + self.mlp(z)

class SmallDecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=4, n_heads=4,
                 d_ff=512, use_moe=False, n_experts=8, top_k=2,
                 moe_mode="none", aux_loss_coef=0.01, bias_step=0.001,
                 mtp_depth=0):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, use_moe, n_experts,
                             top_k, moe_mode, aux_loss_coef, bias_step)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self.mtp_modules = nn.ModuleList([MTPModule(d_model, d_ff) for _ in range(mtp_depth)])
        self.mtp_depth = mtp_depth

    def forward(self, input_ids, targets=None):
        x = self.token_emb(input_ids)
        aux_total = x.new_zeros(())
        for block in self.blocks:
            x, aux = block(x)
            aux_total = aux_total + aux
        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)

        result = {"logits": logits, "aux_loss": aux_total, "mtp_logits": []}
        if targets is not None and self.mtp_depth > 0:
            prev_hidden = hidden
            for depth, module in enumerate(self.mtp_modules, start=1):
                # For depth 1, condition on token at t+1 to predict t+2.
                # For depth 2, condition on token at t+2 to predict t+3.
                prev_token_ids = targets[:, depth-1:input_ids.size(1)-1]
                prev_emb = self.token_emb(prev_token_ids)
                h = prev_hidden[:, :prev_emb.size(1), :]
                mtp_hidden = module(h, prev_emb)
                result["mtp_logits"].append(self.lm_head(self.final_norm(mtp_hidden)))
                prev_hidden = mtp_hidden
        return result

    @torch.no_grad()
    def update_loss_free_biases(self):
        for module in self.modules():
            if isinstance(module, MoEFeedForward):
                module.update_loss_free_bias()

    def expert_counts(self):
        counts = [m.last_counts.detach().cpu() for m in self.modules()
                  if isinstance(m, MoEFeedForward)]
        if not counts:
            return None
        return torch.stack(counts).sum(dim=0)
