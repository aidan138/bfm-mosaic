from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class TrainConfig:
    epochs: int
    val_chkpt: int


class Trainer(ABC):
    def __init__(
        self,
        model: nn.Module,
        optim: torch.optim.Optimizer,
        criterion: nn.Module,
        train_dl: DataLoader,
        val_dl: DataLoader,
        cfg: TrainConfig | None = None,
    ):
        self.model, self.optim, self.criterion = model, optim, criterion
        self.step = 0
        self.train_dl, self.val_dl = train_dl, val_dl
        self.load_config(cfg)

    def load_config(self, cfg: TrainConfig | None = None):
        self.configured = bool(cfg)
        self.epochs = cfg.epochs if cfg else None
        self.val_step = cfg.val_chkpt if cfg else None
        self.next_val = cfg.val_chkpt if cfg else None

    def fit(self):
        if not self.configured:
            raise ValueError("Training run was never configured")

        for e in range(self.epochs):
            self.model.train()
            for x_batch, y_batch in self.train_dl:
                self.training_step(x_batch, y_batch)
                self.maybe_val()

    @torch.no_grad()
    def maybe_val(self) -> float:
        if self.step < self.next_val:
            return None

        total_loss = 0.0
        total_samples = 0
        self.model.eval()
        for x_batch, y_batch in self.val_dl:
            pred = self.model(x_batch)
            loss = self.criterion(pred, y_batch)

            # accumulate loss
            batch_size = x_batch.shape[0]

            total_samples += batch_size
            total_loss += loss * batch_size

        total_loss /= total_samples
        self.next_val += self.val_step
        print(f"  step: {self.step} | val loss: {total_loss}")
        self.model.train()
        return total_loss

    @abstractmethod
    def training_step(self, x_batch, y_batch):
        raise NotImplementedError()

    @torch.no_grad()
    def evaluate(self, x, y):
        self.model.eval()
        pred = self.model(x)
        loss = self.criterion(pred, y)
        return loss


class BasicTrainer(Trainer):
    def training_step(self, x_batch, y_batch):
        self.model.train()
        pred = self.model(x_batch)
        loss = self.criterion(pred, y_batch)
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        self.step += 1
        print(f"step: {self.step} | training loss: {loss}")
        return loss
