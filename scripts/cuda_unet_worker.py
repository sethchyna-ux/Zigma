#!/usr/bin/env python3
"""
Persistent CUDA (sm_61 / GTX 1070) LDM SD1.5 UNet helper for zigma-node.
Speaks a simple length-prefixed binary protocol on stdin/stdout.
"""
import math
import os
import struct
import sys
import torch  # type: ignore[missing-import]
import torch.nn as nn  # type: ignore[missing-import]
import torch.nn.functional as F  # type: ignore[missing-import]
from safetensors.torch import load_file  # type: ignore[missing-import]


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class TimestepBlock(nn.Module):
    pass


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    def forward(self, x, emb, context=None):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            elif isinstance(layer, SpatialTransformer):
                x = layer(x, context)
            else:
                x = layer(x)
        return x


class ResBlock(TimestepBlock):
    def __init__(self, channels: int, emb_channels: int, out_channels: int):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Conv2d(channels, out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, out_channels),
        )
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Identity(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip_connection = (
            nn.Conv2d(channels, out_channels, 1) if out_channels != channels else nn.Identity()
        )

    def forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        h = h + emb_out
        h = self.out_layers(h)
        return self.skip_connection(x) + h


class GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner_dim = int(dim * mult)
        self.net = nn.Sequential(
            GEGLU(dim, inner_dim),
            nn.Identity(),
            nn.Linear(inner_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class CrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: int = None, heads: int = 8, dim_head: int = 64):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = context_dim if context_dim is not None else query_dim
        self.heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim))

    def forward(self, x, context=None):
        q = self.to_q(x)
        ctx = context if context is not None else x
        k = self.to_k(ctx)
        v = self.to_v(ctx)
        b, n, _ = q.shape
        m = k.shape[1]
        q = q.view(b, n, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, m, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, m, self.heads, self.dim_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(b, n, self.heads * self.dim_head)
        return self.to_out(out)


class BasicTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_head: int, context_dim: int):
        super().__init__()
        self.attn1 = CrossAttention(query_dim=dim, heads=n_heads, dim_head=d_head)
        self.ff = FeedForward(dim)
        self.attn2 = CrossAttention(query_dim=dim, context_dim=context_dim, heads=n_heads, dim_head=d_head)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, x, context=None):
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return x


class SpatialTransformer(nn.Module):
    def __init__(self, in_channels: int, n_heads: int, d_head: int, context_dim: int = 768):
        super().__init__()
        inner_dim = n_heads * d_head
        self.norm = nn.GroupNorm(32, in_channels, eps=1e-6)
        self.proj_in = nn.Conv2d(in_channels, inner_dim, kernel_size=1)
        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock(inner_dim, n_heads, d_head, context_dim=context_dim)]
        )
        self.proj_out = nn.Conv2d(inner_dim, in_channels, kernel_size=1)

    def forward(self, x, context=None):
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        x = self.proj_in(x)
        x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        for block in self.transformer_blocks:
            x = block(x, context=context)
        x = x.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        return self.proj_out(x) + x_in


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class LdmUNetSD15(nn.Module):
    def __init__(self):
        super().__init__()
        mc = 320
        te_dim = mc * 4
        self.model_channels = mc
        self.time_embed = nn.Sequential(
            nn.Linear(mc, te_dim),
            nn.SiLU(),
            nn.Linear(te_dim, te_dim),
        )
        ch_mult = [1, 2, 4, 4]
        num_heads = 8
        context_dim = 768

        self.input_blocks = nn.ModuleList([TimestepEmbedSequential(nn.Conv2d(4, mc, 3, padding=1))])
        input_block_chans = [mc]
        ch = mc
        ds = 1
        for level, mult in enumerate(ch_mult):
            for _ in range(2):
                layers = [ResBlock(ch, te_dim, mult * mc)]
                ch = mult * mc
                if ds in (1, 2, 4):
                    layers.append(SpatialTransformer(ch, num_heads, ch // num_heads, context_dim))
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)
            if level != len(ch_mult) - 1:
                self.input_blocks.append(TimestepEmbedSequential(Downsample(ch)))
                input_block_chans.append(ch)
                ds *= 2

        self.middle_block = TimestepEmbedSequential(
            ResBlock(ch, te_dim, ch),
            SpatialTransformer(ch, num_heads, ch // num_heads, context_dim),
            ResBlock(ch, te_dim, ch),
        )

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(ch_mult))[::-1]:
            for i in range(3):
                ich = input_block_chans.pop()
                layers = [ResBlock(ch + ich, te_dim, mc * mult)]
                ch = mc * mult
                if ds in (1, 2, 4):
                    layers.append(SpatialTransformer(ch, num_heads, ch // num_heads, context_dim))
                if level and i == 2:
                    layers.append(Upsample(ch))
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))

        self.out = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.Conv2d(mc, 4, 3, padding=1),
        )

    def forward(self, x, timesteps, context):
        t_emb = timestep_embedding(timesteps, self.model_channels).to(x.dtype)
        emb = self.time_embed(t_emb)
        hs = []
        h = x
        for module in self.input_blocks:
            h = module(h, emb, context)
            hs.append(h)
        h = self.middle_block(h, emb, context)
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, emb, context)
        return self.out(h)


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("stdin closed")
        buf.extend(chunk)
    return bytes(buf)


def read_frame(stream):
    header = read_exact(stream, 4)
    (length,) = struct.unpack("<I", header)
    return read_exact(stream, length)


def write_frame(stream, payload: bytes):
    stream.write(struct.pack("<I", len(payload)))
    stream.write(payload)
    stream.flush()


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--self-test":
        import time
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        sd = load_file(sys.argv[2], device="cpu")
        usd = {
            k[len("model.diffusion_model."):]: v.to(dtype=dtype)
            for k, v in sd.items()
            if k.startswith("model.diffusion_model.")
        }
        m = LdmUNetSD15()
        m.load_state_dict(usd, strict=True)
        m = m.to(device=device, dtype=dtype).eval()
        x = torch.randn(1, 4, 64, 64, device=device, dtype=dtype)
        t = torch.tensor([500.0], device=device, dtype=torch.float32)
        ctx = torch.randn(1, 77, 768, device=device, dtype=dtype)
        with torch.no_grad():
            _ = m(x, t, ctx)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            y = m(x, t, ctx)
            if device.type == "cuda":
                torch.cuda.synchronize()
        print(f"SELF_TEST_OK device={device} shape={tuple(y.shape)} ms={(time.time()-t0)*1000:.1f}")
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    unet = None
    neg_emb = None

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        try:
            cmd = read_frame(stdin).decode("utf-8")
        except EOFError:
            break

        if cmd == "QUIT":
            break
        elif cmd == "INIT":
            model_path = read_frame(stdin).decode("utf-8")
            neg_bytes = read_frame(stdin)

            state_dict = load_file(model_path, device="cpu")
            unet_sd = {
                k[len("model.diffusion_model."):]: v.to(dtype=dtype)
                for k, v in state_dict.items()
                if k.startswith("model.diffusion_model.")
            }
            del state_dict
            model = LdmUNetSD15()
            model.load_state_dict(unet_sd, strict=True)
            model = model.to(device=device, dtype=dtype).eval()
            unet = model

            neg_t = torch.frombuffer(bytearray(neg_bytes), dtype=torch.float32).reshape(1, 77, 768).clone()
            neg_emb = neg_t.to(device=device, dtype=dtype)
            dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
            write_frame(stdout, f"OK:{dev_name}".encode("utf-8"))
        elif cmd == "STEP":
            meta = read_frame(stdin)
            timestep, b, c, h, w = struct.unpack("<dIIII", meta)
            lat_bytes = read_frame(stdin)
            lat = (
                torch.frombuffer(bytearray(lat_bytes), dtype=torch.float32)
                .reshape(b, c, h, w)
                .clone()
                .to(device=device, dtype=dtype)
            )
            t_tensor = torch.tensor([timestep], device=device, dtype=torch.float32)
            with torch.no_grad():
                pred = unet(lat, t_tensor, neg_emb)
            out_bytes = pred.to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
            write_frame(stdout, out_bytes)


if __name__ == "__main__":
    main()
