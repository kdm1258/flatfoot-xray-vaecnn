import torch
import numpy as np


class EarlyStopping:

    def __init__(self, patience=10, delta=0, path="best_model.pth"):

        self.patience = patience
        self.delta = delta
        self.path = path

        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model):

        score = -val_loss

        if self.best_score is None:

            self.best_score = score
            self.save(val_loss, model)

        elif score < self.best_score + self.delta:

            self.counter += 1

            if self.counter >= self.patience:
                self.early_stop = True

        else:

            self.best_score = score
            self.save(val_loss, model)
            self.counter = 0

    def save(self, val_loss, model):

        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss