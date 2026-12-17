import pytest
import torch
from bioweave.trainer.base import BasicTrainer, TrainConfig
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset


@pytest.fixture
def setup_trainer():
    """Creates a small deterministic problem for each test"""

    N = 20
    B = 4

    X = torch.arange(0, N, 1).view((-1, 1)).float()  # create a flat tensor
    y = 2 * X

    train_size = int(0.6 * N)
    val_size = int(0.4 * N)

    dataset = TensorDataset(X, y)
    train_dataset = Subset(dataset, range(train_size))
    val_dataset = Subset(dataset, range(train_size, train_size + val_size))

    train_dl = DataLoader(
        train_dataset, batch_size=B, shuffle=False
    )  # false for determinism
    val_dl = DataLoader(val_dataset, batch_size=B, shuffle=False)

    # start with known weights so preds are wrong
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.0)

    criterion = nn.MSELoss()
    optim = torch.optim.SGD(model.parameters(), lr=0.0001)

    trainer = BasicTrainer(model, optim, criterion, train_dl, val_dl)

    return trainer, model


def test_trainer_update(setup_trainer):
    trainer, model = setup_trainer

    initial_weights = model.weight.detach().clone()

    cfg = TrainConfig(1, 1)
    trainer.load_config(cfg)
    trainer.fit()

    assert not torch.equal(initial_weights, model.weight)


def test_training_reduces_loss(setup_trainer):
    trainer, model = setup_trainer
    x, y = trainer.train_dl.dataset.dataset.tensors

    with torch.no_grad():
        initial_loss = nn.functional.mse_loss(model(x), y).item()

    cfg = TrainConfig(1, 1)
    trainer.load_config(cfg)

    trainer.fit()

    with torch.no_grad():
        final_loss = nn.functional.mse_loss(model(x), y).item()

    assert final_loss < initial_loss


def test_evaluation_does_not_update_parameters(setup_trainer):
    trainer, model = setup_trainer
    x, y = trainer.val_dl.dataset.dataset.tensors

    initial_weights = model.weight.detach().clone()

    validation_loss = trainer.evaluate(x, y)

    assert torch.isfinite(torch.as_tensor(validation_loss)).item()
    torch.testing.assert_close(model.weight.detach(), initial_weights)
