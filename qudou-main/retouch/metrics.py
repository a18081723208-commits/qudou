import torch
from torch.nn import functional as F


def psnr(x, y):
    mse = (x-y).square().mean()
    return float(-10 * torch.log10(mse.clamp_min(1e-12)))


def ssim(x, y):
    """RGB channel-averaged SSIM, Gaussian 11x11 sigma=1.5, valid borders."""
    if min(x.shape[-2:]) < 11:
        raise ValueError('SSIM requires images at least 11x11')
    coords = torch.arange(11, device=x.device, dtype=x.dtype) - 5
    g = torch.exp(-coords.square() / (2 * 1.5**2))
    g = g / g.sum()
    kernel = (g[:, None]*g[None, :]).expand(3, 1, 11, 11).contiguous()
    def blur(z):
        return F.conv2d(z, kernel, groups=3)
    mx, my = blur(x), blur(y)
    vx, vy = blur(x*x)-mx*mx, blur(y*y)-my*my
    cov = blur(x*y)-mx*my
    score = ((2*mx*my+0.01**2)*(2*cov+0.03**2) /
             ((mx*mx+my*my+0.01**2)*(vx+vy+0.03**2)))
    return float(score.mean())
