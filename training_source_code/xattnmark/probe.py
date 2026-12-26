"""Measure task and quality VJPs before the joint backward without mutating .grad."""
import torch


def _norm(x):
    return float(x.norm())


def describe(model, wave, task, quality):
    groups = {}
    for name, p in model.named_parameters():
        if name.startswith("embedding."):
            group = "embedding"
        elif name.startswith("generator."):
            group = name.split(".")[1]
        else:
            continue
        groups.setdefault(group, []).append(p)
    params = sum(groups.values(), [])
    g1 = torch.autograd.grad(wave, params, task, retain_graph=True)
    g2 = torch.autograd.grad(wave, params, quality, retain_graph=True)
    data = {}
    before = {}

    def flat(xs):
        return torch.cat([x.detach().reshape(-1) for x in xs])

    for k, ps in groups.items():
        n = len(ps)
        a, b = flat(g1[:n]), flat(g2[:n])
        g1, g2 = g1[n:], g2[n:]
        # Detector uses the shared embedding table through a second direct path.
        direct = flat([torch.zeros_like(p) if p.grad is None else p.grad for p in ps])
        t = a + direct
        before[k] = flat(ps)
        data[k] = dict(
            via_wave=_norm(a),
            direct=_norm(direct),
            task=_norm(t),
            quality=_norm(b),
            cosine=float(torch.nn.functional.cosine_similarity(t, b, dim=0, eps=1e-15)),
            combined=_norm(t + b),
            weights=_norm(before[k]),
        )

    def finish():
        for k, ps in groups.items():
            data[k].update(
                actual_grad=_norm(flat([p.grad for p in ps])),
                adam_delta=_norm(flat(ps) - before[k]),
            )
        return data

    return finish
