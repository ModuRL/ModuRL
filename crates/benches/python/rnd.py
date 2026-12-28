"""CleanRL's RND feature networks with ModuRL's reward-mixing and update schedule."""

import torch
from torch import nn


def feature_network(predictor, features):
    layers = [
        nn.Conv2d(1, 32, 8, stride=4), nn.LeakyReLU(),
        nn.Conv2d(32, 64, 4, stride=2), nn.LeakyReLU(),
        nn.Conv2d(64, 64, 3), nn.LeakyReLU(),
        nn.Flatten(), nn.Linear(64 * 7 * 7, features),
    ]
    if predictor:
        layers.extend([nn.ReLU(), nn.Linear(features, features),
                       nn.ReLU(), nn.Linear(features, features)])
    for layer in layers:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.orthogonal_(layer.weight, 2**0.5)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class Distillation:
    def __init__(self, config, device):
        self.config = config
        features = config["rnd_feature_size"]
        self.target = feature_network(False, features).to(device).requires_grad_(False)
        self.predictor = feature_network(True, features).to(device)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=config["learning_rate"],
                                          eps=config["adam_epsilon"])
        dtype = torch.float32 if device.type == "mps" else torch.float64
        self.discounted = torch.zeros(config["environments"], device=device)
        self.mean = torch.zeros((), device=device, dtype=dtype)
        self.variance = torch.ones_like(self.mean)
        self.count = 1e-4
        self.buffer = []
        self.updates = 0

    @staticmethod
    def pixels(observations):
        return observations[:, -1:].float() / 255

    def update_if_ready(self):
        if len(self.buffer) < self.config["rnd_update_interval"]:
            return
        observations, targets = zip(*self.buffer)
        predicted = self.predictor(self.pixels(torch.cat(observations)))
        mse = (predicted - torch.cat(targets)).square().mean(dim=1)
        mask = (torch.rand_like(mse) < self.config["rnd_update_proportion"]).to(mse.dtype)
        loss = (mse * mask).sum() / mask.sum().clamp_min(1)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.predictor.parameters(), self.config["max_gradient_norm"])
        self.optimizer.step()
        self.buffer.clear()
        self.updates += 1

    @torch.no_grad()
    def reward(self, observations, extrinsic):
        pixels = self.pixels(observations)
        target = self.target(pixels)
        novelty = (self.predictor(pixels) - target).square().mean(dim=1)
        self.buffer.append((observations, target))
        self.discounted = self.discounted * self.config["intrinsic_gamma"] + novelty
        batch = self.discounted.to(self.mean.dtype)
        n = len(batch)
        total = self.count + n
        batch_mean = batch.mean()
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (n / total)
        self.variance = (self.variance * self.count + (batch - batch_mean).square().mean() * n
                         + delta.square() * (self.count * n / total)) / total
        self.count = total
        intrinsic = novelty.to(self.mean.dtype) / (self.variance + 1e-8).sqrt()
        return (self.config["extrinsic_coefficient"] * extrinsic
                + self.config["intrinsic_coefficient"] * intrinsic.to(novelty.dtype))
