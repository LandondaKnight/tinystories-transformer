"""A small GPT in plain PyTorch. Edit the layers here.

    python3 model.py        # check attention, causality and parameter count

Structure follows nanoGPT (MIT; see LICENSE).
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from functools import lru_cache


@dataclass
class GPTConfig:
    vocab_size: int = 8192      # tokenizer size; train.py sets it from data/tokenizer.json
    context: int = 256          # longest input the model can read
    layers: int = 6
    width: int = 256
    heads: int = 4
    attention: str = "manual"   # "manual" (written below) or "pytorch" (built-in kernel)
    kv_heads: int | None = None # MHA KV 
    window_size: int | None = None # sliding window attention
    moe_experts: int = 0 # MoE
    cross_attention: bool = False # Cross Attention

def causal_attention(q, k, v):
    """Hand-written scaled dot-product attention with a causal mask.

    q, k, v: [batch, heads, T, head_width]. Returns [batch, heads, T, head_width].
    """
    T = q.size(-2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))   # [B, H, T, T]
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~mask, float("-inf"))           # hide future positions
    weights = scores.softmax(dim=-1)
    return weights @ v

def _causal_mask(batch, head, query_index, key_index):
    return query_index >= key_index


@lru_cache(maxsize=8)
def _flex_block_mask(length, device):
    from torch.nn.attention.flex_attention import create_block_mask

    return create_block_mask(
        _causal_mask,
        B=None,
        H=None,
        Q_LEN=length,
        KV_LEN=length,
        device=str(device),
    )

## Flex Attention
@lru_cache(maxsize=1)
def _compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=False)


def flex_causal_attention(q, k, v):
    mask = _flex_block_mask(q.size(-2), q.device)
    return _compiled_flex()(
        q, k, v,
        block_mask=mask,
        enable_gqa=(q.size(1) != k.size(1)),
    )
## Flex Attention

class SelfAttention(nn.Module):
    """Multi-head causal self-attention: Q, K and V all come from the same x."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        ## slide window
        self.window_size = config.window_size
        self.cache_capacity = config.context # cache optimization
        if self.window_size is not None and self.window_size < 1:
            raise ValueError("window_size must be at least 1")
        ## slide window
        self.use_pytorch = config.attention in ("pytorch", "flex")
        # self.query = nn.Linear(config.width, config.width, bias=False) # MHA KV
        # self.key = nn.Linear(config.width, config.width, bias=False)
        # self.value = nn.Linear(config.width, config.width, bias=False)
        # self.proj = nn.Linear(config.width, config.width, bias=False)
        ## MHA KV
        self.kv_heads = config.heads if config.kv_heads is None else config.kv_heads
        if self.kv_heads < 1 or self.heads % self.kv_heads != 0:
            raise ValueError("kv_heads must be positive and divide heads evenly")

        head_width = config.width // self.heads
        kv_width = self.kv_heads * head_width

        # self.query = nn.Linear(config.width, config.width, bias=False) # QKV compact
        # self.key = nn.Linear(config.width, kv_width, bias=False)
        # self.value = nn.Linear(config.width, kv_width, bias=False)
        self.qkv = nn.Linear(config.width, config.width + 2 * kv_width, bias=False) # QKV compact
        self.proj = nn.Linear(config.width, config.width, bias=False)
        ## MHA KV
        ## RoPE
        head_width = config.width // config.heads
        if head_width % 2:
            raise ValueError("RoPE requires an even width per attention head")

        pair_indices = torch.arange(0, head_width, 2).float()
        frequencies = 10000.0 ** (-pair_indices / head_width)
        positions = torch.arange(config.context).float()
        angles = torch.outer(positions, frequencies)

        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        ## RoPE
        self.use_flex = config.attention == "flex" # Flex Attention

    # def split_heads(self, t):                   # [B, T, C] -> [B, H, T, C/H]
    #     B, T, C = t.shape
    #     return t.view(B, T, self.heads, C // self.heads).transpose(1, 2) # commented out for MHA KV
    ## MHA KV
    def split_heads(self, x, heads):
        batch, length, width = x.shape
        return x.reshape(batch, length, heads, width // heads).transpose(1, 2)
    ## MHA KV


    ## RoPE
    @staticmethod
    def rotate_pairs(x, cos, sin):
        even = x[..., 0::2]
        odd = x[..., 1::2]
        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos
        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)
    ## RoPE

    # def forward(self, x): # commented out for MHA KV
    #     B, T, C = x.shape
    #     q = self.split_heads(self.query(x))
    #     k = self.split_heads(self.key(x))
    #     v = self.split_heads(self.value(x))
    #     ## RoPE
    #     cos = self.rope_cos[:T].to(q.dtype)
    #     sin = self.rope_sin[:T].to(q.dtype)
    #     q = self.rotate_pairs(q, cos, sin)
    #     k = self.rotate_pairs(k, cos, sin)
    #     ## RoPE
    #     if self.use_pytorch:
    #         y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    #     else:
    #         y = causal_attention(q, k, v)
    #     y = y.transpose(1, 2).reshape(B, T, C)  # concatenate the heads
    #     return self.proj(y)

    ## MHA KV w RoPE
    def forward(self, x, cache=None):
        batch, length, width = x.shape
        # q = self.split_heads(self.query(x), self.heads) # commented out for QKV compact
        # k = self.split_heads(self.key(x), self.kv_heads)
        # v = self.split_heads(self.value(x), self.kv_heads)

        ## QKV compact
        head_width = x.size(-1) // self.heads
        kv_width = self.kv_heads * head_width

        packed = self.qkv(x)
        q, k, v = packed.split((x.size(-1), kv_width, kv_width), dim=-1)

        q = self.split_heads(q, self.heads)
        k = self.split_heads(k, self.kv_heads)
        v = self.split_heads(v, self.kv_heads)
        ## QKV compact

        # past = None if cache is None else cache.get(self)
        # offset = 0 if past is None else past[0].size(-2)

        past = None if cache is None else cache.get(self) # cache optimization
        offset = 0 if past is None else past[2]

        cos = self.rope_cos[offset:offset + length].to(q.dtype)
        sin = self.rope_sin[offset:offset + length].to(q.dtype)
        q = self.rotate_pairs(q, cos, sin)
        k = self.rotate_pairs(k, cos, sin)

        if past is not None:
            if length != 1:
                raise ValueError("After prefill, decode one token at a time")
        #     k = torch.cat((past[0], k), dim=-2)
        #     v = torch.cat((past[1], v), dim=-2)

        # if cache is not None:
        #     cache[self] = (k, v)

        if cache is not None: # cache optimization
            end = offset + k.size(-2)
            if end > self.cache_capacity:
                raise ValueError(
                    f"K/V cache needs {end} positions, "
                    f"but capacity is {self.cache_capacity}"
                )

            if past is None:
                # Preserve batch size, K/V head count, head width, dtype, and device.
                k_buffer = k.new_empty((*k.shape[:-2], self.cache_capacity, k.size(-1)))
                v_buffer = v.new_empty((*v.shape[:-2], self.cache_capacity, v.size(-1)))
            else:
                k_buffer, v_buffer, _ = past

            k_buffer[..., offset:end, :].copy_(k)
            v_buffer[..., offset:end, :].copy_(v)
            cache[self] = (k_buffer, v_buffer, end)

            # Attention can read only the positions written so far.
            k = k_buffer[..., :end, :]
            v = v_buffer[..., :end, :]

        # Store only the distinct K/V heads. Expand for the attention calculation.
        if self.kv_heads != self.heads:
            group_size = self.heads // self.kv_heads
            k = k.repeat_interleave(group_size, dim=1)
            v = v.repeat_interleave(group_size, dim=1)

        if self.window_size is not None and past is not None:
            # Cached decode: the only query is the newest token.
            # The last W keys already satisfy both the causal and window rules.
            k = k[:, :, -self.window_size:, :]
            v = v[:, :, -self.window_size:, :]

        ## slide window
        if self.window_size is not None and past is None and length > self.window_size:
            # Training or prompt prefill: each query has its own window.
            positions = torch.arange(length, device=x.device)
            distance = positions[:, None] - positions[None, :]
            allowed = (distance >= 0) & (distance < self.window_size)

            if self.use_pytorch:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
            else:
                scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
                scores = scores.masked_fill(~allowed, float("-inf"))
                y = scores.softmax(dim=-1) @ v
        ## slide window
        elif ( # Flex Attention
            self.use_flex
            and self.training
            and q.is_cuda
            and cache is None
            and self.window_size is None
        ):
            y = flex_causal_attention(q, k, v)
        elif self.use_pytorch: # slide window
            y = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        elif past is None:
            y = causal_attention(q, k, v)
        else:
            # The single new query can attend to every cached key and itself.
            scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
            y = scores.softmax(dim=-1) @ v

        return self.proj(y.transpose(1, 2).reshape(batch, length, width))    
    ## MHA KV w RoPE


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # hidden = 10 * config.width
        hidden = 4 * config.width # baseline configuration
        # hidden = 680 # SwiGLU
        # hidden = 5 * config.width
        # self.up = nn.Linear(config.width, hidden, bias=False)
        # self.gate = nn.Linear(config.width, hidden, bias=False) # SwiGLU
        self.gate_up = nn.Linear(config.width, 2 * hidden, bias=False)
        self.proj = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x):
        # return self.proj(F.gelu(self.up(x))) # GeLU to SwiGLU
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.proj(F.silu(gate) * up)
        # return self.proj(F.silu(self.gate(x)) * self.up(x))

    ## MoE
class Top1MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = nn.Linear(config.width, config.moe_experts, bias=False)
        self.experts = nn.ModuleList(
            MLP(config) for _ in range(config.moe_experts)
        )
        self.balance_loss = None
        self.expert_fractions = None

    def forward(self, x):
        # Route each token independently. Input shape is [batch, tokens, width].
        tokens = x.reshape(-1, x.size(-1))
        probabilities = self.router(tokens).float().softmax(dim=-1)
        gate, selected = probabilities.max(dim=-1)

        output = torch.empty_like(tokens)
        for expert_id, expert in enumerate(self.experts):
            indices = torch.where(selected == expert_id)[0]
            if indices.numel() == 0:
                continue

            expert_input = tokens.index_select(0, indices)
            expert_output = expert(expert_input)
            weights = gate.index_select(0, indices).unsqueeze(-1)
            weighted_output = expert_output * weights.to(expert_output.dtype)
            output.index_copy_(0, indices, weighted_output.to(output.dtype))

        if self.training and torch.is_grad_enabled():
            assignments = F.one_hot(selected, num_classes=len(self.experts))
            fractions = assignments.float().mean(dim=0)
            mean_probabilities = probabilities.mean(dim=0)
            self.balance_loss = len(self.experts) * (fractions * mean_probabilities).sum()
            self.expert_fractions = fractions.detach()

        return output.reshape_as(x)
    ## MoE

class Block(nn.Module):
    """Pre-LayerNorm Transformer block: attention, then MLP, each with a residual."""

    def __init__(self, config, use_moe=False, use_cross_attention=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width, bias=False)
        self.attention = SelfAttention(config)
        self.cross_attention = PrefixCrossAttention(config) if use_cross_attention else None # Cross Attention
        self.norm2 = nn.LayerNorm(config.width, bias=False)
        # self.mlp = MLP(config)
        self.mlp = Top1MoE(config) if use_moe else MLP(config) # MoE

    # def forward(self, x): # commented out for MHA KV
    #     x = x + self.attention(self.norm1(x))
    #     x = x + self.mlp(self.norm2(x))
    #     return x

    ## MHA KV
    def forward(self, x, cache=None, prefix_memory=None, start_pos=0):
        x = x + self.attention(self.norm1(x), cache=cache)

        if self.cross_attention is not None:
            x = self.cross_attention(x, prefix_memory, start_pos)

        x = x + self.mlp(self.norm2(x))
        return x
    ## MHA KV

##> Cross attention
class PrefixCrossAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.prefix_len = 64
        self.heads = config.heads
        self.prefix_position = nn.Embedding(self.prefix_len, config.width)

        self.encoder_norm = nn.LayerNorm(config.width, bias=False)
        self.encoder = nn.MultiheadAttention(
            config.width, config.heads, dropout=0.0,
            bias=False, batch_first=True,
        )

        self.query_norm = nn.LayerNorm(config.width, bias=False)
        self.memory_norm = nn.LayerNorm(config.width, bias=False)
        self.query = nn.Linear(config.width, config.width, bias=False)
        self.key_value = nn.Linear(config.width, 2 * config.width, bias=False)
        self.proj = nn.Linear(config.width, config.width, bias=False)

    def split_heads(self, x):
        batch, length, width = x.shape
        return x.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)

    def encode_prefix(self, prefix_embeddings):
        positions = torch.arange(self.prefix_len, device=prefix_embeddings.device)
        x = prefix_embeddings + self.prefix_position(positions)
        normalized = self.encoder_norm(x)
        encoded, _ = self.encoder(
            normalized, normalized, normalized, need_weights=False
        )
        memory = self.memory_norm(x + encoded)
        key, value = self.key_value(memory).chunk(2, dim=-1)
        return self.split_heads(key), self.split_heads(value)

    def forward(self, x, memory, start_pos=0):
        # x[:, 0] represents position start_pos in the current context window.
        # Position 63 predicts token 65 when counting tokens from 1.
        first = max(0, self.prefix_len - 1 - start_pos)
        if memory is None or first >= x.size(1):
            return x

        suffix = x[:, first:]
        query = self.split_heads(self.query(self.query_norm(suffix)))
        key, value = memory
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape_as(suffix)
        return torch.cat((x[:, :first], suffix + self.proj(attended)), dim=1)
## < Cross Attention

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.width % config.heads == 0, "width must be divisible by heads"
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        # self.position = nn.Embedding(config.context, config.width) # RoPE
        # self.blocks = nn.ModuleList([Block(config) for _ in range(config.layers)]) # commented out for MoE
        self.blocks = nn.ModuleList( # MoE
            Block(config, use_cross_attention=(i == config.layers - 1 and config.cross_attention), use_moe=(config.moe_experts > 0 and i == config.layers - 1))
            for i in range(config.layers)
        )
        self.norm = nn.LayerNorm(config.width, bias=False)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)
        self.output.weight = self.embedding.weight      # tied input/output embedding
        for name, p in self.named_parameters():
            if p.ndim == 2:
                std = 0.02 / math.sqrt(2 * config.layers) if name.endswith("proj.weight") else 0.02
                nn.init.normal_(p, std=std)

    # def forward(self, tokens):   #commented out for MHA KV                       # tokens: [B, T] token IDs
    def forward(self, tokens, cache=None): # MHA KV
        T = tokens.size(1)
        assert T <= self.config.context, "input longer than the model context"
        # positions = torch.arange(T, device=tokens.device)
        # x = self.embedding(tokens) + self.position(positions) # RoPE
        x = self.embedding(tokens) # RoPE
        ##> Cross Attention
        cross = self.blocks[-1].cross_attention
        prefix_memory = None
        if cross is not None and tokens.size(1) >= cross.prefix_len:
            prefix_memory = cross.encode_prefix(x[:, :cross.prefix_len])
        ## < Cross Attention
        for block in self.blocks:
            # x = block(x) # commented out for MHA KV
            x = block(x, cache=cache) # MHA KV
        return self.output(self.norm(x))                # logits: [B, T, vocab_size]


if __name__ == "__main__":
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 2, 4, 10, 16).unbind(0)
    reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    error = (causal_attention(q, k, v) - reference).abs().max().item()
    print(f"hand-written vs PyTorch attention, max difference: {error:.1e}")
    assert error < 1e-5, "causal_attention does not match PyTorch"

    model = GPT(GPTConfig()).eval()
    tokens = torch.randint(0, 8192, (1, 32))
    changed = tokens.clone()
    changed[0, 20:] = (changed[0, 20:] + 1) % 8192      # edit only the future
    with torch.no_grad():
        leak = (model(tokens)[0, :20] - model(changed)[0, :20]).abs().max().item()
    print(f"change in earlier logits after editing later tokens: {leak:.1e}")
    assert leak < 1e-5, "the model reads future tokens"
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    # test kv_heads implementation
    with torch.no_grad():
        for kv_heads in (4, 2, 1):
            test_model = GPT(GPTConfig(kv_heads=kv_heads)).eval()
            cache = {}
            test_model(tokens[:, :12], cache=cache)
            for end in (13, 14, 15):
                cached = test_model(tokens[:, end-1:end], cache=cache)[:, -1]
                full = test_model(tokens[:, :end])[:, -1]
                torch.testing.assert_close(cached, full, rtol=1e-4, atol=1e-5)
            print(f"Cache matches full-prefix logits: {kv_heads} K/V heads")
    ## test slide window implementation
    with torch.no_grad():
        test_model = GPT(GPTConfig(
            layers=1, attention="pytorch", kv_heads=4, window_size=4,
        )).eval()
        prefix = tokens[:, :8]
        reference = test_model(prefix)[:, -1]

        # The final query is at index 7. Its allowed keys are indices 4–7.
        changed = prefix.clone()
        changed[:, :4] = (changed[:, :4] + 1) % test_model.config.vocab_size
        torch.testing.assert_close(test_model(changed)[:, -1], reference)

        # Cross the window boundary one token at a time.
        cache = {}
        test_model(prefix[:, :3], cache=cache)
        for end in range(4, 9):
            cached = test_model(prefix[:, end-1:end], cache=cache)[:, -1]
            full = test_model(prefix[:, :end])[:, -1]
            torch.testing.assert_close(cached, full, rtol=1e-4, atol=1e-5)

        print("Sliding-window cutoff and cached decoding passed")
        ## test slide window implementation
    ## > Cross Attention test
    model.eval()
    tokens = torch.randint(0, model.config.vocab_size, (1, 96))

    with torch.no_grad():
        reference = model(tokens)
        for cut in (32, 63, 64, 80):
            changed = tokens.clone()
            changed[:, cut:] = (changed[:, cut:] + 1) % model.config.vocab_size
            leak = (reference[:, :cut] - model(changed)[:, :cut]).abs().max().item()
            print(f"Cross-attention future leak at cut {cut}: {leak:.1e}")
            assert leak == 0.0
    ## < Cross Attention test
