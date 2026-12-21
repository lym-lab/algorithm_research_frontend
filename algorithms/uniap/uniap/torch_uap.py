"""PyTorch port of UniAP Algorithms 1/2 and Section V-C.

This module does not supply or substitute the paper's DeepSpeech weights.
Waveforms and the perturbation use PCM16 units (floats, not quantized ints).
"""

import torch


def repeat_chunk(chunk, length, offset=0):
    if chunk.ndim != 1 or chunk.numel() == 0 or length < 0:
        raise ValueError("expected a nonempty 1-D chunk and nonnegative length")
    return chunk[(torch.arange(length, device=chunk.device) + offset) % chunk.numel()]


def perturb_batch(waves, chunk, offsets, prepend=True):
    """Prepend silence to the clean signal, then add continuous shifted noise.

    Returned clean and noisy tensors share length, including the prefix.
    Padding is zero and excluded by lengths; there is no clipping or rounding.
    """
    if not waves or len(waves) != len(offsets):
        raise ValueError("one offset per waveform is required")
    clean, noisy, lengths = [], [], []
    for wave, offset in zip(waves, offsets):
        if wave.ndim != 1 or wave.numel() == 0:
            raise ValueError("waveforms must be nonempty and 1-D")
        x = torch.cat((wave.new_zeros(chunk.numel()), wave)) if prepend else wave
        clean.append(x)
        noisy.append(x + repeat_chunk(chunk, x.numel(), offset))
        lengths.append(x.numel())
    return (torch.nn.utils.rnn.pad_sequence(clean, batch_first=True),
            torch.nn.utils.rnn.pad_sequence(noisy, batch_first=True),
            torch.tensor(lengths, dtype=torch.long, device=chunk.device))


def random_chunk(pool, length, generator=None):
    """Algorithm 4: select complete chunks, concatenate, truncate."""
    if pool.ndim != 2 or min(pool.shape) == 0 or length < 0:
        raise ValueError("expected a nonempty [pool, samples] tensor")
    indices = torch.randint(pool.shape[0], ((length + pool.shape[1] - 1) // pool.shape[1],), generator=generator)
    return pool[indices.to(pool.device)].reshape(-1)[:length]


def objective(losses, chunk, l2_weight=1e-5):
    """Equation 4 uses the L2 norm, not its square. Minimize negative CTC."""
    if losses.ndim != 1 or losses.numel() == 0:
        raise ValueError("backend must return one CTC loss per utterance")
    return l2_weight * torch.linalg.vector_norm(chunk) - losses.mean()
