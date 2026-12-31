import numpy as np
import pytest

torch = pytest.importorskip("torch")

from n038b.dbn import pretrain_dbn
from n038b.models import build_model
from n038b.training import TrainingConfig, train_model, evaluate_checkpoint


@pytest.mark.parametrize("name", ["cnn", "dcnn", "dbn", "dnn", "dcnn_v2", "dbn_v2", "dnn_v2"])
def test_model_outputs_and_gradients(name):
    torch.set_num_threads(2)
    torch.manual_seed(38)
    model = build_model(name, payload_bits=4, input_shape=(1, 32, 32))
    x = torch.randn(2, 1, 32, 32)
    y = torch.tensor([[0., 1., 0., 1.], [1., 0., 1., 0.]])
    if name == "dbn":
        before = model.belief_layers[0].weight.detach().clone()
        data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
        report = pretrain_dbn(model, data, epochs=1)
        assert len(report["history"]) == len(model.belief_layers)
        assert not torch.equal(before, model.belief_layers[0].weight)
    logits = model(x)
    assert logits.shape == (2, 4)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_checkpoint_restores_model_and_rejects_empty_data(tmp_path):
    torch.set_num_threads(2)
    x = torch.randn(4, 1, 128, 128)
    y = torch.randint(0, 2, (4, 4)).float()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
    result = train_model(loader, loader, TrainingConfig(model="cnn", payload_bits=4, epochs=1), tmp_path)
    evaluated = evaluate_checkpoint(result["checkpoint"], loader)
    assert evaluated["sample_count"] == 4
    assert 0 <= evaluated["metrics"]["ber"] <= 1
    assert result["sampled_peak_rss_bytes"] > 0
    with pytest.raises(FileExistsError):
        train_model(loader, loader, TrainingConfig(model="cnn", payload_bits=4, epochs=1), tmp_path)


def test_v2_input_statistics_are_saved_and_used(tmp_path):
    torch.set_num_threads(2)
    x = torch.randn(8, 1, 128, 128)
    y = torch.randint(0, 2, (8, 4)).float()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4)
    result = train_model(loader, loader, TrainingConfig(model="dnn_v2", payload_bits=4, epochs=1), tmp_path)
    state = torch.load(result["checkpoint"], map_location="cpu", weights_only=True)
    assert "input_mean" in state["model_state"] and "input_std" in state["model_state"]
    assert torch.isfinite(state["model_state"]["input_mean"]).all()
    assert (state["model_state"]["input_std"] > 0).all()

