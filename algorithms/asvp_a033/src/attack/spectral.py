"""Bounded raw-STFT magnitude attacks through waveform reconstruction."""
import math

import torch

from models.speaker_encoder import cosine_loss


class SpectralDomain:
    def __init__(self, n_fft=512, win_length=400, hop_length=160):
        if not (0 < hop_length <= win_length <= n_fft) or n_fft % 2:
            raise ValueError("Expected 0 < hop <= win <= an even n_fft")
        self.n_fft, self.win_length, self.hop_length = n_fft, win_length, hop_length

    def stft(self, waveform):
        return torch.stft(waveform, self.n_fft, self.hop_length, self.win_length,
                          torch.hann_window(self.win_length, device=waveform.device, dtype=waveform.dtype),
                          center=True, pad_mode="reflect", normalized=False,
                          onesided=True, return_complex=True)

    def reconstruct(self, magnitude, phase, length):
        return torch.istft(torch.polar(magnitude, phase), self.n_fft, self.hop_length,
                           self.win_length,
                           torch.hann_window(self.win_length, device=magnitude.device, dtype=magnitude.dtype),
                           center=True, normalized=False, onesided=True, length=length)


def project(magnitude, original, epsilon):
    return torch.maximum(torch.minimum(magnitude, original + epsilon), (original - epsilon).clamp_min(0))


def generate(waveform, embed, domain, cfg, seed):
    """Maximize -cos in raw magnitude; record both optimized and delivered bounds.

    embed must include the real file-level RMS normalization and crop protocol.
    No preemphasized features are inverted here.
    """
    method = cfg["method"]
    epsilon, alpha = cfg["epsilon"], cfg["alpha"]
    iterations, sigma = cfg["iterations"], cfg["noise_std"]
    start = cfg["random_start"]
    if "eot" in cfg and method != "ifgsm":
        raise ValueError("EOT is supported only for I-FGSM")
    if (method not in ("gaussian", "fgsm", "ifgsm") or start not in ("none", "uniform")
            or any(not math.isfinite(v) or v < 0 for v in (epsilon, alpha, sigma))
            or not isinstance(iterations, int) or iterations < 1
            or (method != "ifgsm" and iterations != 1)
            or (method != "ifgsm" and start != "none")
            or (method == "ifgsm" and epsilon > 0 and not 0 < alpha <= epsilon)):
        raise ValueError("Invalid method, initialization, or attack parameters")
    if (waveform.ndim != 2 or waveform.shape[0] != 1
            or waveform.shape[-1] <= domain.n_fft // 2 or not waveform.is_floating_point()
            or not torch.isfinite(waveform).all() or waveform.abs().max() > 1
            or waveform.square().mean() < 1e-12):
        raise ValueError("Expected one finite, non-silent, normalized-range waveform")
    waveform = waveform.detach()
    spectrum = domain.stft(waveform)
    original, phase = spectrum.abs().detach(), spectrum.angle().detach()
    with torch.no_grad():
        reference = embed(waveform).detach()
    rng = torch.Generator(device=waveform.device).manual_seed(seed)
    magnitude = original.clone()
    if start == "uniform":
        noise = torch.rand(original.shape, generator=rng, device=original.device, dtype=original.dtype)
        magnitude = project(original + epsilon * (2 * noise - 1), original, epsilon)

    def render(value):
        return domain.reconstruct(value, phase, waveform.shape[-1]).clamp(-1, 1)

    objective = None
    if "eot" in cfg:
        from attack.eot import MatchedViews
        objective = MatchedViews(waveform, embed, cfg["eot"], seed)

    trace = []
    if method == "gaussian":
        noise = torch.randn(original.shape, generator=rng, device=original.device, dtype=original.dtype)
        magnitude = project(original + sigma * noise, original, epsilon)
    elif epsilon > 0:
        for step in range(iterations):
            magnitude = magnitude.detach().requires_grad_(True)
            if objective is None:
                loss = cosine_loss(reference, embed(render(magnitude)))
                gradient = torch.autograd.grad(loss, magnitude)[0]
                loss_value = loss.item()
            else:
                gradient, loss_value = objective.gradient(magnitude, render)
            if not torch.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite input gradient")
            trace.append({"iteration": step, "negative_cosine": loss_value,
                          "gradient_l2": gradient.norm().item(), "gradient_max_abs": gradient.abs().max().item(),
                          "magnitude_linf": (magnitude - original).abs().max().item()})
            if objective is not None and objective.gradient_normalization == "l2":
                trace[-1]["view_gradient_l2"] = objective.last_gradient_norms
                trace[-1]["gradient_rule"] = "view_l2_normalized_mean"
            step_size = epsilon if method == "fgsm" else alpha
            magnitude = project(magnitude + step_size * gradient.sign(), original, epsilon)
    with torch.no_grad():
        magnitude = magnitude.detach()
        candidate = render(magnitude) if epsilon > 0 else waveform.clone()
        loss = cosine_loss(reference, embed(candidate)).item()
        trace.append({"iteration": iterations, "negative_cosine": loss, "gradient_l2": None,
                      "gradient_max_abs": None, "magnitude_linf": (magnitude - original).abs().max().item()})
        # Overlapping STFT frames are not independent; enforce the saved waveform's bound too.
        complex_delta = (domain.stft(candidate) - spectrum).abs().max().item()
        scale = min(1., epsilon * .999 / max(complex_delta, 1e-12)) if epsilon else 0.
        delivered = waveform + scale * (candidate - waveform)
        delivered_complex = (domain.stft(delivered) - spectrum).abs().max().item()
        delivered_magnitude = (domain.stft(delivered).abs() - original).abs().max().item()
        optimized_linf = (magnitude - original).abs().max().item()
        if max(optimized_linf, delivered_complex, delivered_magnitude) > epsilon + 2e-6:
            raise AssertionError("Perturbation bound violated")
        if delivered.shape != waveform.shape or not torch.isfinite(delivered).all():
            raise AssertionError("Invalid reconstructed waveform")
        after_loss = cosine_loss(reference, embed(delivered)).item()
    if objective is not None:
        # Iterative losses are EOT; the terminal loss remains the clean diagnostic.
        for row in trace:
            kind = "pseudonym_cosine" if objective.mode == "pseudonym" else "matched_eot"
            if objective.aggregation == "softmin":
                kind = "pseudonym_softmin_cosine"
            if objective.gradient_normalization == "l2":
                kind = "pseudonym_normalized_direction"
            row["objective"] = kind if row["iteration"] < iterations else "clean_diagnostic"
            if objective.mode == "pseudonym":
                row["objective_value"] = row.pop("negative_cosine")
    return delivered, trace, {"optimized_magnitude_linf": optimized_linf,
                              "rendered_complex_linf_before_scaling": complex_delta,
                              "delivery_delta_scale": scale,
                              "delivered_complex_linf": delivered_complex,
                              "delivered_magnitude_linf": delivered_magnitude,
                              "candidate_negative_cosine": loss, "delivered_negative_cosine": after_loss,
                              "domain": "raw_stft_magnitude", "window": "periodic Hann",
                              **(objective.audit() if objective is not None else {})}
