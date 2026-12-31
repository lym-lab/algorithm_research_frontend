from __future__ import annotations


def require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for comparison-model training; install the 'training' extra") from exc
    return torch, nn


def build_model(name: str, payload_bits: int = 32, input_shape: tuple[int, int, int] = (1, 128, 128),
                activation: str = "relu", eta: float = 0.5):
    if name.lower() == "a48":
        if payload_bits != 32 or input_shape != (1, 128, 128):
            raise ValueError("A48 requires 32 outputs and 1x128x128 input")
        from .a48_torch import build_a48_model
        return build_a48_model(activation=activation, eta=eta)
    torch, nn = require_torch()

    class SGELU(nn.Module):
        def forward(self, x):
            return eta * x * (1.0 + torch.erf(x / (2.0 ** 0.5)))

    def act():
        options = {"relu": nn.ReLU, "swish": nn.SiLU, "sigmoid": nn.Sigmoid,
                   "tanh": nn.Tanh, "sgelu": SGELU}
        if activation not in options:
            raise ValueError(f"unknown activation {activation!r}")
        return options[activation]()

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(input_shape[0], 32, 3, padding=1),
                act(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                act(),
                nn.AvgPool2d(2),
                nn.AdaptiveAvgPool2d((8, 8)),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 128), act(), nn.Linear(128, payload_bits))

        def forward(self, x):
            return self.head(self.features(x))

    class DCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(input_shape[0], 32, 3, padding=1),
                act(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 32, 3, padding=1, groups=32),
                nn.Conv2d(32, 64, 1),
                act(),
                nn.AvgPool2d(2),
                nn.AdaptiveAvgPool2d((8, 8)),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 128), act(), nn.Linear(128, payload_bits))

        def forward(self, x):
            return self.head(self.features(x))

    class DNN(nn.Module):
        def __init__(self):
            super().__init__()
            size = input_shape[0] * input_shape[1] * input_shape[2]
            self.network = nn.Sequential(
                nn.Flatten(), nn.Linear(size, 512), act(), nn.Dropout(0.2),
                nn.Linear(512, 128), act(), nn.Linear(128, payload_bits),
            )

        def forward(self, x):
            return self.network(x)

    class DBN(nn.Module):
        """Layerwise RBM-pretrained belief network with supervised fine-tuning.

        The first RBM uses unit-variance Gaussian visibles; deeper RBMs use
        Bernoulli visibles. Sizes and CD-k are local implementation choices.
        """

        def __init__(self):
            super().__init__()
            size = input_shape[0] * input_shape[1] * input_shape[2]
            self.belief_layers = nn.ModuleList([
                nn.Linear(size, 512), nn.Linear(512, 256), nn.Linear(256, 128)])
            for layer in self.belief_layers:
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                nn.init.zeros_(layer.bias)
            self.head = nn.Linear(128, payload_bits)

        def forward(self, x):
            x = x.flatten(1)
            for layer in self.belief_layers:
                x = torch.sigmoid(layer(x))
            return self.head(x)

    class DCNNV2(nn.Module):
        """DCNN with train-only input scaling and convolution batch norm.

        The local DCNN v1 starts from positive [0,1] tiles and, for sigmoid
        hidden units, often saturates before learning. Input standardization and
        BatchNorm keep the same convolution topology while normalizing those
        activations. This is an optional local architecture; the paper does not
        publish the exact DCNN structure.
        """

        def __init__(self):
            super().__init__()
            self.register_buffer("input_mean", torch.zeros(1))
            self.register_buffer("input_std", torch.ones(1))
            self.features = nn.Sequential(
                nn.Conv2d(input_shape[0], 32, 3, padding=1),
                nn.BatchNorm2d(32),
                act(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 32, 3, padding=1, groups=32),
                nn.Conv2d(32, 64, 1),
                nn.BatchNorm2d(64),
                act(),
                nn.AvgPool2d(2),
                nn.AdaptiveAvgPool2d((8, 8)),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 128), act(),
                                      nn.Linear(128, payload_bits))

        def set_input_stats(self, mean, std):
            mean = torch.as_tensor(mean, dtype=self.input_mean.dtype, device=self.input_mean.device)
            std = torch.as_tensor(std, dtype=self.input_std.dtype, device=self.input_std.device)
            if mean.numel() != 1 or std.numel() != 1:
                raise ValueError("DCNNv2 uses a global input statistic")
            self.input_mean.copy_(mean.reshape(1))
            self.input_std.copy_(std.reshape(1).clamp_min(1e-6))

        def preprocess_input(self, x):
            if x.ndim != 4:
                raise ValueError("Expected NCHW input")
            return (x - self.input_mean.view(1, 1, 1, 1)) / self.input_std.view(1, 1, 1, 1)

        def forward(self, x):
            return self.head(self.features(self.preprocess_input(x)))

    class DNNV2(nn.Module):
        """Three-layer MLP with train-only input standardization and batch norm.

        The v1 DNN used raw [0, 1] inputs, dropout and a much shorter effective
        training trajectory. On the A48 inputs it stayed underfit at 10 epochs.
        This version keeps the same 16384-512-128-32 topology while making the
        input scale explicit and removing dropout, which was acting as a
        regularizer on an already underfit small-data problem.
        """

        def __init__(self):
            super().__init__()
            size = input_shape[0] * input_shape[1] * input_shape[2]
            self.register_buffer("input_mean", torch.zeros(size))
            self.register_buffer("input_std", torch.ones(size))
            self.network = nn.Sequential(
                nn.Flatten(),
                nn.Linear(size, 512), nn.BatchNorm1d(512), act(),
                nn.Linear(512, 128), act(), nn.Linear(128, payload_bits),
            )

        def set_input_stats(self, mean, std):
            mean = torch.as_tensor(mean, dtype=self.input_mean.dtype, device=self.input_mean.device)
            std = torch.as_tensor(std, dtype=self.input_std.dtype, device=self.input_std.device)
            if mean.numel() not in (1, self.input_mean.numel()) or std.numel() not in (1, self.input_std.numel()):
                raise ValueError("input statistics do not match the model input")
            if mean.numel() == 1:
                mean = mean.expand(self.input_mean.numel())
            if std.numel() == 1:
                std = std.expand(self.input_std.numel())
            self.input_mean.copy_(mean.reshape(-1))
            self.input_std.copy_(std.reshape(-1).clamp_min(1e-6))

        def preprocess_input(self, x):
            if x.ndim != 4:
                raise ValueError("Expected NCHW input")
            flat = x.flatten(1)
            if flat.shape[1] != self.input_mean.numel():
                raise ValueError("Unexpected input size")
            return (flat - self.input_mean) / self.input_std

        def forward(self, x):
            return self.network(self.preprocess_input(x))

    class DBNV2(nn.Module):
        """Two-layer sigmoid belief network with RBM init, batch norm and input scaling.

        The v1 DBN's first hidden layer saturated after CD pretraining, which
        left the supervised model at chance. Input standardization plus hidden
        batch normalization removes that saturation. Two hidden layers are kept
        because the paper does not specify the DBN width/depth; the v1 three-layer
        choice was an implementation interpretation, not a paper parameter.
        """

        def __init__(self):
            super().__init__()
            size = input_shape[0] * input_shape[1] * input_shape[2]
            self.register_buffer("input_mean", torch.zeros(size))
            self.register_buffer("input_std", torch.ones(size))
            self.belief_layers = nn.ModuleList([nn.Linear(size, 512), nn.Linear(512, 256)])
            self.belief_norms = nn.ModuleList([nn.BatchNorm1d(512), nn.BatchNorm1d(256)])
            for layer in self.belief_layers:
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                nn.init.zeros_(layer.bias)
            self.head = nn.Linear(256, payload_bits)

        def set_input_stats(self, mean, std):
            mean = torch.as_tensor(mean, dtype=self.input_mean.dtype, device=self.input_mean.device)
            std = torch.as_tensor(std, dtype=self.input_std.dtype, device=self.input_std.device)
            if mean.numel() not in (1, self.input_mean.numel()) or std.numel() not in (1, self.input_std.numel()):
                raise ValueError("input statistics do not match the model input")
            if mean.numel() == 1:
                mean = mean.expand(self.input_mean.numel())
            if std.numel() == 1:
                std = std.expand(self.input_std.numel())
            self.input_mean.copy_(mean.reshape(-1))
            self.input_std.copy_(std.reshape(-1).clamp_min(1e-6))

        def preprocess_input(self, x):
            if x.ndim != 4:
                raise ValueError("Expected NCHW input")
            flat = x.flatten(1)
            if flat.shape[1] != self.input_mean.numel():
                raise ValueError("Unexpected input size")
            return (flat - self.input_mean) / self.input_std

        def forward(self, x):
            hidden = self.preprocess_input(x)
            for layer, norm in zip(self.belief_layers, self.belief_norms):
                hidden = torch.sigmoid(norm(layer(hidden)))
            return self.head(hidden)

    constructors = {"cnn": CNN, "dcnn": DCNN, "dnn": DNN, "dbn": DBN,
                    "dcnn_v2": DCNNV2, "dnn_v2": DNNV2, "dbn_v2": DBNV2}
    key = name.lower()
    if key not in constructors:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(constructors)}")
    return constructors[key]()

