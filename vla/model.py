"""Compact VLA: ViT-style image tokens + instruction tokens + robot/state tokens -> transformer
encoder; a flow-matching action expert cross-attends to that context and outputs an action chunk.

head_type="shared":   one state-in / action-in / action-out layer over actions zero-padded to 5 dims
                      (padded dims are masked out of the loss).
head_type="specific": per-robot state-in / action-in / action-out layers sized to each robot.
future=True:          extra head predicting the 16x16 frame H steps ahead from the image tokens.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import ACTION_DIM, STATE_DIM, MAX_ACTION_DIM, MAX_STATE_DIM, ROBOT_NAMES, TEXT_LEN, VOCAB


class PerRobotLinear(nn.Module):
    """Linear layer whose weights depend on the robot; inputs/outputs padded to a common size."""

    def __init__(self, in_dims, out_dims, pad_in, pad_out):
        super().__init__()
        self.in_dims, self.out_dims, self.pad_out = in_dims, out_dims, pad_out
        self.layers = nn.ModuleList([nn.Linear(i, o) for i, o in zip(in_dims, out_dims)])

    def forward(self, x, robot):
        out = x.new_zeros(*x.shape[:-1], self.pad_out)
        for r, layer in enumerate(self.layers):
            m = robot == r
            if m.any():
                y = layer(x[m][..., : self.in_dims[r]])
                out[m] = F.pad(y, (0, self.pad_out - y.shape[-1])).to(out.dtype)
        return out


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000 * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class VLA(nn.Module):
    def __init__(self, d=128, enc_layers=4, dec_layers=3, heads=4, horizon=8,
                 head_type="shared", future=False, vision="scratch"):
        super().__init__()
        self.d, self.H, self.head_type, self.future_on = d, horizon, head_type, future
        nr = len(ROBOT_NAMES)
        self.patch = nn.Conv2d(3, d, 8, 8)  # 64x64 -> 8x8 = 64 tokens
        self.img_pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.tok = nn.Embedding(len(VOCAB), d)
        self.txt_pos = nn.Parameter(torch.randn(1, TEXT_LEN, d) * 0.02)
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        # CNN + spatial-softmax keypoints (instruction-conditioned): gives precise x,y of salient
        # features (blocks, gripper), which patch tokens alone localise poorly
        self.cnn = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, 1, 1))
        self.kp_film = nn.Linear(d, 128)
        nn.init.zeros_(self.kp_film.weight); nn.init.zeros_(self.kp_film.bias)
        self.kp_proj = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
        g = (torch.arange(16) + 0.5) / 16 * 2 - 1
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("kp_grid", torch.stack([gx.flatten(), gy.flatten()], -1), persistent=False)
        self.vision = vision
        if vision == "resnet18":
            # ImageNet-pretrained ResNet-18 trunk, fine-tuned: stem+layer1 -> 16x16x64 (keypoints),
            # layer2 -> 8x8x128 (image tokens). Replaces the scratch patch embedding and CNN.
            import torchvision
            rn = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            self.rn_stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool, rn.layer1)
            self.rn_layer2 = rn.layer2
            self.rn_proj = nn.Linear(128, d)
            self.rn_kp = nn.Conv2d(64, 64, 1)
            del self.patch, self.cnn
            self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        elif vision != "scratch":
            raise ValueError(vision)
        self.robot_emb = nn.Embedding(nr, d)
        self.type_emb = nn.Embedding(4, d)
        sdims = [STATE_DIM[r] for r in ROBOT_NAMES]
        adims = [ACTION_DIM[r] for r in ROBOT_NAMES]
        if head_type == "shared":
            self.state_in = nn.Linear(MAX_STATE_DIM, d)
            self.act_in = nn.Linear(MAX_ACTION_DIM, d)
            self.act_out = nn.Linear(d, MAX_ACTION_DIM)
        elif head_type == "specific":
            self.state_in = PerRobotLinear(sdims, [d] * nr, MAX_STATE_DIM, d)
            self.act_in = PerRobotLinear(adims, [d] * nr, MAX_ACTION_DIM, d)
            self.act_out = PerRobotLinear([d] * nr, adims, d, MAX_ACTION_DIM)
        else:
            raise ValueError(head_type)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, d) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, 0.0, batch_first=True, norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.dec_norm = nn.LayerNorm(d)
        am = torch.zeros(nr, MAX_ACTION_DIM)
        for i, n in enumerate(adims):
            am[i, :n] = 1
        self.register_buffer("amask", am, persistent=False)
        if future:
            self.future_head = nn.Sequential(
                nn.ConvTranspose2d(d, 64, 2, 2), nn.GELU(), nn.Conv2d(64, 3, 3, padding=1))

    def _proj(self, layer, x, robot):
        return layer(x) if self.head_type == "shared" else layer(x, robot)

    def encode(self, img, state, text, robot):
        B = img.shape[0]
        x = img.float() / 127.5 - 1.0
        words = self.tok(text)
        # FiLM early fusion: the instruction modulates every image patch before the transformer,
        # so patches of the named block can be picked out (RT-1-style conditioning)
        wm = (text != 0).float()[..., None]
        gamma, beta = self.film((words * wm).sum(1) / wm.sum(1).clamp(min=1)).chunk(2, -1)
        if self.vision == "scratch":
            p = self.patch(x).flatten(2).transpose(1, 2)
            p = p * (1 + gamma[:, None]) + beta[:, None] + self.img_pos + self.type_emb.weight[3]
        t = words + self.txt_pos + self.type_emb.weight[2]
        tsum = (words * wm).sum(1) / wm.sum(1).clamp(min=1)
        if self.vision == "resnet18":
            z = (img.float() / 255.0 - self.im_mean) / self.im_std
            f = self.rn_stem(z)  # (B,64,16,16) pretrained low-level features -> keypoints
            g = self.rn_layer2(f)  # (B,128,8,8) -> 64 tokens
            p = self.rn_proj(g.flatten(2).transpose(1, 2))
            p = p * (1 + gamma[:, None]) + beta[:, None] + self.img_pos + self.type_emb.weight[3]
            f = self.rn_kp(f)
        else:
            f = self.cnn(x)  # (B,64,16,16)
        kg, kb = self.kp_film(tsum).chunk(2, -1)
        f = f * (1 + kg[..., None, None]) + kb[..., None, None]
        att = f.flatten(2).softmax(-1)  # (B,64,256)
        kp = att @ self.kp_grid  # (B,64,2) expected x,y per channel
        k_tok = self.kp_proj(kp.flatten(1))[:, None] + self.type_emb.weight[3]
        s = self._proj(self.state_in, state, robot)[:, None] + self.type_emb.weight[1]
        r = self.robot_emb(robot)[:, None] + self.type_emb.weight[0]
        seq = torch.cat([r, s, k_tok, t, p], 1)
        pad = torch.cat([torch.zeros(B, 3, dtype=torch.bool, device=img.device), text == 0,
                         torch.zeros(B, 64, dtype=torch.bool, device=img.device)], 1)
        ctx = self.enc_norm(self.encoder(seq, src_key_padding_mask=pad))
        return ctx, pad

    def velocity(self, ctx, pad, x_t, t, robot):
        a = self._proj(self.act_in, x_t, robot) + self.act_pos
        a = a + self.time_mlp(timestep_embedding(t, self.d))[:, None]
        h = self.dec_norm(self.decoder(a, ctx, memory_key_padding_mask=pad))
        return self._proj(self.act_out, h, robot)

    def loss(self, b, future_weight=0.5):
        ctx, pad = self.encode(b["img"], b["state"], b["text"], b["robot"])
        a = b["chunk"]
        m = b["amask"][:, None, :].expand_as(a)
        eps = torch.randn_like(a) * m
        t = torch.rand(a.shape[0], device=a.device)
        x_t = t[:, None, None] * eps + (1 - t[:, None, None]) * a
        v = self.velocity(ctx, pad, x_t, t, b["robot"]).float()
        fm = (((v - (eps - a)) ** 2) * m).sum() / m.sum()
        logs = {"fm": fm.item()}
        total = fm
        if self.future_on:
            g = ctx[:, -64:].transpose(1, 2).reshape(-1, self.d, 8, 8)
            pred = self.future_head(g).float()
            fut = F.mse_loss(pred, b["future"])
            logs["future"] = fut.item()
            total = total + future_weight * fut
        return total, logs

    @torch.no_grad()
    def sample(self, img, state, text, robot, steps=10):
        ctx, pad = self.encode(img, state, text, robot)
        B = img.shape[0]
        x = torch.randn(B, self.H, MAX_ACTION_DIM, device=img.device) * self.amask[robot][:, None]
        for i in range(steps):
            t = torch.full((B,), 1 - i / steps, device=img.device)
            x = (x - (1.0 / steps) * self.velocity(ctx, pad, x, t, robot).float()) * self.amask[robot][:, None]
        return x
