"""Transformer household forecasts with explicit input and checkpoint contracts."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from norway_energy_crisis.clean_data import require
from norway_energy_crisis.response_v2.data import FEATURES, VERSION, FeatureBuilder


class ConsumerModel(nn.Module):
    """Predict scaled consumption; price dependence has no imposed direction."""

    def __init__(
        self,
        static_size,
        head="direct",
        use_price=True,
        initial_mean=0.3,
        persistence_decay=0.95,
        d_model=128,
        nhead=4,
        dim_feedforward=256,
        num_layers=3,
        dropout=0.1,
        norm_first=True,
    ):
        super().__init__()
        require(head in ("direct", "persistence"), "Unknown output head.")
        require(0 < persistence_decay <= 1, "Persistence decay must be in (0, 1].")
        require(
            d_model > 0 and d_model % 2 == 0 and d_model % nhead == 0,
            "d_model must be positive, even, and divisible by nhead.",
        )
        self.config = dict(
            static_size=static_size,
            head=head,
            use_price=use_price,
            initial_mean=float(initial_mean),
            persistence_decay=float(persistence_decay),
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            num_layers=int(num_layers),
            dropout=float(dropout),
            norm_first=bool(norm_first),
        )
        self.projection = nn.Linear(len(FEATURES), d_model)
        layer = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers, enable_nested_tensor=False
        )
        position = torch.arange(24, dtype=torch.float32)[:, None]
        frequency = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000) / d_model)
        )
        encoding = torch.zeros(24, d_model)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("position", encoding)
        self.head = nn.Sequential(
            nn.Linear(d_model + static_size + 8, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        require(initial_mean > 0, "Positive initial mean required.")
        bias = initial_mean + math.log(-math.expm1(-initial_mean))
        nn.init.constant_(self.head[-1].bias, bias if head == "direct" else 0)

    def encode(self, history, price_enabled=True):
        require(history.shape[1:] == (24, len(FEATURES)), "History feature shape.")
        enabled = self.config["use_price"] and price_enabled
        if not enabled:
            mask = torch.ones(len(FEATURES), device=history.device)
            mask[1], mask[10] = 0, 0
            history = history * mask
        return self.encoder(self.projection(history) + self.position[None])[:, -1]

    def predict_encoded(
        self, encoded, history, static, price, target_calendar, price_enabled=True
    ):
        enabled = self.config["use_price"] and price_enabled
        change = price - history[:, -1, 1]
        if not enabled:
            price, change = torch.zeros_like(price), torch.zeros_like(change)
        output = self.head(
            torch.cat(
                (encoded, static, price[:, None], change[:, None], target_calendar), -1
            )
        )[:, 0]
        if self.config["head"] == "persistence":
            # Mean-reverting anchor: blend the last load with the 24-hour mean so
            # the zero-correction path decays toward a baseline, not a random walk.
            # persistence_decay=1.0 reproduces the original pure-persistence head.
            decay = self.config.get("persistence_decay", 1.0)
            anchor = history[:, -1, 0]
            if decay < 1:
                anchor = decay * anchor + (1 - decay) * history[:, :, 0].mean(-1)
            anchor = anchor.clamp_min(1e-6)
            output = anchor + torch.log(-torch.expm1(-anchor)) + output
        return F.softplus(output)

    def forward(self, history, static, price, target_calendar, price_enabled=True):
        return self.predict_encoded(
            self.encode(history, price_enabled),
            history,
            static,
            price,
            target_calendar,
            price_enabled,
        )


# Ceiling in scaled units: each household's scale is its training 95th percentile,
# so sustained requests above 2x that indicate compounding drift, not real load.
SOFT_CAP = 2.0


def soft_ceiling(scaled, cap=SOFT_CAP):
    """Identity at or below cap; above it, the excess saturates toward cap more.

    Output stays continuous, monotonic and below 2 * cap. Works for torch tensors
    and numpy arrays. Apply it once, where the prediction is produced.
    """
    if isinstance(scaled, torch.Tensor):
        excess = F.relu(scaled - cap)
        return scaled - excess + cap * torch.tanh(excess / cap)
    scaled = np.asarray(scaled)
    excess = np.maximum(scaled - cap, 0.0)
    return scaled - excess + cap * np.tanh(excess / cap)


def append_prediction(history, scaled, price, temperature, target_calendar):
    """Rebuild derived channels from the controlled request, never a delivery."""
    row = torch.cat(
        (
            scaled[:, None],
            price[:, None],
            temperature[:, None],
            target_calendar,
            torch.log1p(scaled)[:, None],
            (price - history[:, -1, 1])[:, None],
            torch.ones_like(scaled[:, None]),
        ),
        -1,
    )
    shifted = torch.cat((history[:, 1:], row[:, None]), 1)
    # The first visible row has no preceding price inside its visible window.
    first = torch.cat((shifted[:, :1, :10], torch.zeros_like(shifted[:, :1, 10:])), -1)
    return torch.cat((first, shifted[:, 1:]), 1)


def rollout(models, inputs, horizon=None, price_enabled=True, soft_cap=None):
    """Average household requests before advancing one shared household history.

    - Temperature: when inputs.temperatures (batch, horizon; standardised) is
      present, each step appends that hour's temperature. Otherwise the origin
      value persists, as in the original experiments.
    - soft_cap: optional ceiling in scaled units (see soft_ceiling). Training
      leaves it off; simulators pass SOFT_CAP so predictions and appended
      history always agree.
    """
    models = list(models) if isinstance(models, (list, tuple)) else [models]
    horizon = inputs.prices.shape[1] if horizon is None else horizon
    require(1 <= horizon <= inputs.prices.shape[1], "Invalid rollout length.")
    history = inputs.history
    origin_temperature = history[:, -1, 2]
    future_temperature = getattr(inputs, "temperatures", None)
    predictions = []
    for hour in range(horizon):
        price, target_calendar = inputs.prices[:, hour], inputs.calendar[:, hour]
        temperature = (
            origin_temperature
            if future_temperature is None
            else future_temperature[:, hour]
        )
        scaled = torch.stack(
            [
                model(history, inputs.static, price, target_calendar, price_enabled)
                for model in models
            ]
        ).mean(0)
        if soft_cap is not None:
            scaled = soft_ceiling(scaled, soft_cap)
        predictions.append(scaled * inputs.scales)
        history = append_prediction(
            history, scaled, price, temperature, target_calendar
        )
    return torch.stack(predictions, 1)


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def bundle(model, data, **metadata):
    return dict(
        format=VERSION,
        model_config=model.config,
        weights=model.state_dict(),
        preprocessing=data.state,
        data_fingerprint=data.fingerprint,
        feature_order=FEATURES,
        **metadata,
    )


def load_model(checkpoint, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    require(saved.get("format") == VERSION, "Not a v2 consumer checkpoint.")
    require(saved["feature_order"] == FEATURES, "Checkpoint feature mismatch.")
    FeatureBuilder(saved["preprocessing"])
    config = dict(saved["model_config"])
    # Preserve original architecture/dynamics for legacy checkpoints that did
    # not record the newer architecture parameters.
    config.setdefault("persistence_decay", 1.0)
    config.setdefault("d_model", 64)
    config.setdefault("nhead", 4)
    config.setdefault("dim_feedforward", 128)
    config.setdefault("num_layers", 2)
    config.setdefault("dropout", 0.1)
    config.setdefault("norm_first", False)
    model = ConsumerModel(**config)
    model.load_state_dict(saved["weights"])
    return model.to(device).eval().requires_grad_(False), saved


class ConsumerSimulator:
    """Infer household consumption in kWh from raw-unit histories and price paths.

    Multiple checkpoints must share the same schema and scaling. Each hourly
    ensemble average is appended before the next prediction is computed.
    """

    def __init__(self, checkpoints, device="cpu"):
        self.models, self.bundles = [], []
        for checkpoint in checkpoints:
            model, saved = load_model(checkpoint, device)
            if self.bundles:
                require(
                    saved["preprocessing"] == self.bundles[0]["preprocessing"],
                    "Ensemble preprocessing mismatch.",
                )
            self.models.append(model)
            self.bundles.append(saved)
        require(bool(self.models), "No response checkpoints.")
        self.features = FeatureBuilder(self.bundles[0]["preprocessing"])
        self.device = device

    @torch.inference_mode()
    def forecast(
        self,
        demand,
        prices,
        temperature,
        times,
        household_ids,
        candidate_prices,
        future_temperatures=None,
        soft_cap=SOFT_CAP,
        batch_size=128,
    ):
        inputs = self.features.inputs(
            demand,
            prices,
            temperature,
            times,
            household_ids,
            candidate_prices,
            future_temperatures=future_temperatures,
        )
        predictions = []
        for start in range(0, len(household_ids), batch_size):
            values = rollout(
                self.models,
                inputs.slice(start, start + batch_size).to(self.device),
                soft_cap=soft_cap,
            )
            predictions.append(values.cpu().numpy())
        result = np.concatenate(predictions)
        require(np.isfinite(result).all() and (result >= 0).all(), "Invalid forecast.")
        return result
