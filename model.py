import torch
import torch.nn as nn
from vss import VSSBlock


class PatchEmbed(nn.Module):
    def __init__(self, in_chans=3, embed_dim=96, patch_size=4):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x


class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        B, H, W, C = x.shape
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class ISLVMamba(nn.Module):
    def __init__(self, num_classes, in_chans=3,
                 depths=(2, 2, 4, 2),
                 dims=(64, 128, 256, 512)):
        super().__init__()
        self.patch_embed = PatchEmbed(in_chans, dims[0])

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i, (depth, dim) in enumerate(zip(depths, dims)):
            stage = nn.Sequential(*[VSSBlock(dim) for _ in range(depth)])
            self.stages.append(stage)
            if i < len(depths) - 1:
                self.downsamples.append(PatchMerging(dim))
            else:
                self.downsamples.append(nn.Identity())

        self.norm = nn.LayerNorm(dims[-1])
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        for stage, downsample in zip(self.stages, self.downsamples):
            x = stage(x)
            x = downsample(x)
        x = self.norm(x)
        x = x.mean(dim=[1, 2])
        x = self.head(x)
        return x


if __name__ == "__main__":
    model = ISLVMamba(num_classes=36, in_chans=3)
    dummy = torch.randn(2, 3, 128, 128)
    out = model(dummy)
    print("Output shape:", out.shape)
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params:,}")