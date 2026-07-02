import torch
import torch.nn as nn


class SS2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim * 2)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.selective_proj = nn.Linear(dim, 2)

    def scan_1d(self, x):
        B, L, C = x.shape
        gates = torch.sigmoid(self.selective_proj(x))
        dA = gates[:, :, 0].unsqueeze(-1)
        dB = gates[:, :, 1].unsqueeze(-1)
        x_gated = dB * x
        y = torch.cumsum(x_gated, dim=1)
        return y

    def forward(self, x):
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        residual = x

        x2, z = self.in_proj(x).chunk(2, dim=-1)
        z = torch.sigmoid(z)

        # dwconv - local context
        x2 = x2.permute(0, 3, 1, 2)
        x2 = self.act(self.dwconv(x2))
        x2 = x2.permute(0, 2, 3, 1)

        # 4 direction scans
        L = H * W
        x_flat = x2.reshape(B, L, C)

        # direction 1: left to right
        y1 = self.scan_1d(x_flat)
        # direction 2: right to left
        y2 = self.scan_1d(torch.flip(x_flat, [1]))
        y2 = torch.flip(y2, [1])
        # direction 3: top to bottom
        x_col = x2.permute(0, 2, 1, 3).reshape(B, L, C)
        y3 = self.scan_1d(x_col)
        y3 = y3.reshape(B, W, H, C).permute(0, 2, 1, 3).reshape(B, L, C)
        # direction 4: bottom to top
        y4 = self.scan_1d(torch.flip(x_col, [1]))
        y4 = torch.flip(y4, [1])
        y4 = y4.reshape(B, W, H, C).permute(0, 2, 1, 3).reshape(B, L, C)

        # merge all 4 directions
        y = y1 + y2 + y3 + y4
        y = y.reshape(B, H, W, C)
        y = self.norm(y)
        y = y * z

        return self.out_proj(y) + residual


if __name__ == "__main__":
    x = torch.randn(2, 32, 32, 96)
    model = SS2D(96)
    out = model(x)
    print("Input:", x.shape)
    print("Output:", out.shape)