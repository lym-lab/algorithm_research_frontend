import numpy as np
import torch

try:  # Cython extension (built with `python setup.py build_ext --inplace`)
    from .monotonic_align.core import maximum_path_c  # type: ignore
    _HAS_CORE = True
except Exception:  # noqa: BLE001 - pure-python fallback for environments without a compiler
    _HAS_CORE = False

    def maximum_path_c(paths, values, t_x, t_y):
        """Pure numpy monotonic alignment search (same result as the Cython kernel)."""
        neg_inf = -1e9
        for idx in range(values.shape[0]):
            value = values[idx]
            path = paths[idx]
            n_x = int(t_x[idx])
            n_y = int(t_y[idx])
            if n_x <= 0 or n_y <= 0:
                continue
            v = np.full(value.shape, neg_inf, dtype=np.float32)
            v[0, 0] = value[0, 0]
            for y in range(1, n_y):
                v[0, y] = v[0, y - 1] + value[0, y]
            for x in range(1, n_x):
                for y in range(x, n_y):
                    prev = v[x - 1, y - 1] if y - 1 >= x - 1 else neg_inf
                    if y < n_y and v[x - 1, y] > prev:
                        prev = v[x - 1, y]
                    v[x, y] = prev + value[x, y]
            x, y = n_x - 1, n_y - 1
            while x >= 0 and y >= 0:
                path[x, y] = 1
                if x == 0 and y == 0:
                    break
                if x == 0:
                    y -= 1
                elif y == 0 or v[x - 1, y] > v[x - 1, y - 1]:
                    x -= 1
                else:
                    y -= 1


def maximum_path(neg_cent, mask):
  """ Cython optimized version.
  neg_cent: [b, t_t, t_s]
  mask: [b, t_t, t_s]
  """
  device = neg_cent.device
  dtype = neg_cent.dtype
  neg_cent = neg_cent.data.cpu().numpy().astype(np.float32)
  path = np.zeros(neg_cent.shape, dtype=np.int32)

  t_t_max = mask.sum(1)[:, 0].data.cpu().numpy().astype(np.int32)
  t_s_max = mask.sum(2)[:, 0].data.cpu().numpy().astype(np.int32)
  maximum_path_c(path, neg_cent, t_t_max, t_s_max)
  return torch.from_numpy(path).to(device=device, dtype=dtype)