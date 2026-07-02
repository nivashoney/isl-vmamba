import torch
import torch.nn as nn
from SS2D import SS2D


class VSSBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.ss2d = SS2D(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        # x: (B, H, W, C)
        x = x + self.ss2d(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


if __name__ == "__main__":
    block = VSSBlock(dim=96)
    x = torch.randn(2, 32, 32, 96)
    out = block(x)
    print("Input:", x.shape)
    print("Output:", out.shape)