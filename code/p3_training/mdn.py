"""
P3 MDN — Mixture Density Network
==================================
Manual implementation using basic tensor ops only.
No torch.distributions — works identically across CUDA, MPS, and CPU.

The MDN models the probability distribution over the next
stroke point (dx, dy) as a mixture of 2D Gaussians.
"""
import math
import torch

LOG2PI = math.log(2 * math.pi)


def mdn_loss(
    pi:       torch.Tensor,  # [B, T, K]  mixture weights (post-softmax)
    mu_x:     torch.Tensor,  # [B, T, K]  mean x
    mu_y:     torch.Tensor,  # [B, T, K]  mean y
    sigma_x:  torch.Tensor,  # [B, T, K]  std x (positive)
    sigma_y:  torch.Tensor,  # [B, T, K]  std y (positive)
    rho:      torch.Tensor,  # [B, T, K]  correlation (-1, 1)
    target_x: torch.Tensor,  # [B, T]     actual dx
    target_y: torch.Tensor,  # [B, T]     actual dy
    mask:     torch.Tensor,  # [B, T]     1=valid, 0=padding
) -> torch.Tensor:
    """
    Negative log-likelihood of (target_x, target_y) under the MDN mixture.
    Averaged over valid (non-padded) positions.
    """
    tx = target_x.unsqueeze(-1)
    ty = target_y.unsqueeze(-1)

    sx = sigma_x.clamp(min=1e-4)
    sy = sigma_y.clamp(min=1e-4)
    r = rho.clamp(min=-0.99, max=0.99)

    dx = (tx - mu_x) / sx
    dy = (ty - mu_y) / sy

    one_minus_rho2 = (1.0 - r * r).clamp(min=1e-4)
    z = dx * dx + dy * dy - 2.0 * r * dx * dy

    log_gaussian = (
        -0.5 * z / one_minus_rho2
        - LOG2PI
        - torch.log(sx)
        - torch.log(sy)
        - 0.5 * torch.log(one_minus_rho2)
    )

    log_pi = torch.log(pi.clamp(min=1e-8))
    log_mix = torch.logsumexp(log_pi + log_gaussian, dim=-1)  # [B, T]

    nll = (-log_mix) * mask
    n_valid = mask.sum().clamp(min=1.0)
    return nll.sum() / n_valid


def mdn_sample(
    pi:          torch.Tensor,  # [K]
    mu_x:        torch.Tensor,  # [K]
    mu_y:        torch.Tensor,  # [K]
    sigma_x:     torch.Tensor,  # [K]
    sigma_y:     torch.Tensor,  # [K]
    rho:         torch.Tensor,  # [K]
    temperature: float = 1.0,
) -> tuple[float, float]:
    """
    Sample (dx, dy) from the mixture at inference time.
    Temperature > 1 = more random, < 1 = cleaner/more conservative.
    Uses log-space softmax so low temperatures never underflow to NaN.
    """
    temp = max(float(temperature), 1e-4)
    log_pi = torch.log(pi.detach().float().clamp(min=1e-9)) / temp
    pi_temp = torch.softmax(log_pi, dim=-1)

    # Prune tiny tail mixture components (e.g. rare pen-lift Gaussians) at normal
    # temperatures so they never randomly fire mid-stroke and derail a word.
    if temp < 0.85:
        keep = pi_temp >= 0.02
        if bool(keep.any()):
            pi_temp = pi_temp * keep.float()
            pi_temp = pi_temp / pi_temp.sum().clamp(min=1e-9)

    k = int(torch.multinomial(pi_temp, 1).item())

    mx = float(mu_x[k].item())
    my = float(mu_y[k].item())
    sx = float(sigma_x[k].item()) * temp
    sy = float(sigma_y[k].item()) * temp
    r = max(-0.99, min(0.99, float(rho[k].item())))

    z1 = float(torch.randn(1).item())
    z2 = float(torch.randn(1).item())

    dx = mx + sx * z1
    dy = my + sy * (r * z1 + math.sqrt(max(1.0 - r * r, 1e-6)) * z2)
    return dx, dy
