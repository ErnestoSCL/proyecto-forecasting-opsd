"""Modelos de deep learning: LSTM y N-BEATS day-ahead. Responsable: Ernesto (B) (etapa 2).

Un modelo global por fold, entrenado con las 5 series en la escala de su zona:

* Entrada pasada: las últimas ``input_len`` horas de demanda escalada, que terminan
  ``gap + 1`` horas antes del origen (``gap = 0`` escenario principal, ``16`` escenario justo).
* Entrada futura: variables conocidas de las 24 horas a pronosticar (calendario y, si se usa,
  el pronóstico del operador escalado).
* Salida: las 24 horas del día del origen.

Los últimos 28 días del train son validación interna: *early stopping* y residuos del
intervalo conformal. Por costo no hay reajuste final con todo el train.
Usa la GPU (CUDA) si está disponible; si no, la CPU.
"""

import random
import time

import numpy as np
import pandas as pd

from .features import FeaturePipeline, build_features
from .intervals import empirical_interval
from .models_stats import make_predictions
from .schema import HORIZON, SEED
from .validation import forecast_origins, inner_validation_split

INPUT_LEN = 168
CALENDAR_FUTURE = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday"]


def _torch():
    import torch

    return torch


def default_device():
    torch = _torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=SEED):
    """Fija las semillas de ``random``, ``numpy`` y ``torch``."""
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(8)


def future_columns(use_tso=True):
    return CALENDAR_FUTURE + (["tso_forecast"] if use_tso else [])


def scaled_table(panel, pipe):
    """Tabla horaria por zona con ``y`` y las variables futuras, escaladas con ``pipe.zone_scale_``.

    Conserva todas las horas (también las que no tienen historia) para poder cortar ventanas.
    """
    feats = build_features(panel, pipe.min_lag, pipe.use_tso)
    scale = feats["zone"].map(pipe.zone_scale_).to_numpy()
    feats["y"] = feats["y"] / scale
    if pipe.use_tso:
        feats["tso_forecast"] = feats["tso_forecast"] / scale
    return feats[["zone", "ds", "y"] + future_columns(pipe.use_tso)]


def build_windows(table, origins, input_len=INPUT_LEN, horizon=HORIZON, gap=0, use_tso=True,
                  require_target=False):
    """Corta una ventana por zona y origen.

    Devuelve ``past [N, input_len, 1]``, ``future [N, horizon, F]``, ``target [N, horizon]``
    (``float32``) y ``meta`` (DataFrame ``zone, origin``). Se omiten las ventanas con NaN en las
    entradas (y en el objetivo si ``require_target``).
    """
    cols = future_columns(use_tso)
    past, future, target, meta = [], [], [], []
    origins = pd.DatetimeIndex(origins)
    for zone, g in table.groupby("zone", sort=False):
        g = g.sort_values("ds")
        pos = pd.Index(g["ds"]).get_indexer(origins)
        y = g["y"].to_numpy(dtype=np.float32)
        fut = g[cols].to_numpy(dtype=np.float32)
        for o, p in zip(origins, pos):
            start = p - gap - input_len
            if p < 0 or start < 0 or p + horizon > len(g):
                continue
            x_past = y[start:p - gap]
            x_fut = fut[p:p + horizon]
            y_tgt = y[p:p + horizon]
            if np.isnan(x_past).any() or np.isnan(x_fut).any():
                continue
            if require_target and np.isnan(y_tgt).any():
                continue
            past.append(x_past[:, None])
            future.append(x_fut)
            target.append(y_tgt)
            meta.append((zone, o))
    meta = pd.DataFrame(meta, columns=["zone", "origin"])
    n_fut = len(cols)
    if not past:
        return (np.zeros((0, input_len, 1), np.float32), np.zeros((0, horizon, n_fut), np.float32),
                np.zeros((0, horizon), np.float32), meta)
    return np.stack(past), np.stack(future), np.stack(target), meta


def _nn():
    import torch.nn as nn

    return nn


class LSTMForecaster(_nn().Module):
    """LSTM sobre la ventana pasada; su último estado y las variables futuras pasan a una capa densa."""

    def __init__(self, n_future, hidden=64, horizon=HORIZON):
        super().__init__()
        nn = _nn()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + horizon * n_future, 256), nn.ReLU(),
                                  nn.Linear(256, horizon))

    def forward(self, past, future):
        torch = _torch()
        _, (h, _) = self.lstm(past)
        return self.head(torch.cat([h[-1], future.flatten(1)], dim=1))


class _NBeatsBlock(_nn().Module):
    def __init__(self, input_len, exog_len, horizon, width, n_layers):
        super().__init__()
        nn = _nn()
        layers, size = [], input_len + exog_len
        for _ in range(n_layers):
            layers += [nn.Linear(size, width), nn.ReLU()]
            size = width
        self.fc = nn.Sequential(*layers)
        self.backcast = nn.Linear(width, input_len)
        self.forecast = nn.Linear(width, horizon)

    def forward(self, x, exog):
        torch = _torch()
        h = self.fc(torch.cat([x, exog], dim=1))
        return self.backcast(h), self.forecast(h)


class NBeatsForecaster(_nn().Module):
    """N-BEATS genérico con variables exógenas futuras concatenadas a cada bloque (estilo N-BEATSx)."""

    def __init__(self, n_future, input_len=INPUT_LEN, horizon=HORIZON, width=256, n_blocks=3,
                 n_layers=4):
        super().__init__()
        nn = _nn()
        self.blocks = nn.ModuleList(
            [_NBeatsBlock(input_len, horizon * n_future, horizon, width, n_layers)
             for _ in range(n_blocks)])

    def forward(self, past, future):
        residual = past.squeeze(-1)
        exog = future.flatten(1)
        forecast = 0
        for block in self.blocks:
            back, fore = block(residual, exog)
            residual = residual - back
            forecast = forecast + fore
        return forecast


def _predict(model, past, future, device, batch_size=2048):
    torch = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(past), batch_size):
            p = torch.from_numpy(past[i:i + batch_size]).to(device)
            f = torch.from_numpy(future[i:i + batch_size]).to(device)
            out.append(model(p, f).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, HORIZON), np.float32)


def train_dl(model, train, val, epochs=30, batch_size=256, lr=1e-3, patience=5, device=None):
    """Entrena con pérdida L1 y Adam; *early stopping* por la pérdida de validación.

    ``train`` y ``val``: tuplas ``(past, future, target)``. Devuelve ``(modelo, historial)`` con
    los pesos de la mejor época.
    """
    torch = _torch()
    device = device or default_device()
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.L1Loss()
    tensors = [torch.from_numpy(a) for a in train]
    gen = torch.Generator().manual_seed(SEED)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tensors),
                                         batch_size=batch_size, shuffle=True, generator=gen)
    best, best_state, bad, history = np.inf, None, 0, []
    for _ in range(epochs):
        model.train()
        for p, f, t in loader:
            p, f, t = p.to(device), f.to(device), t.to(device)
            opt.zero_grad()
            loss = loss_fn(model(p, f), t)
            loss.backward()
            opt.step()
        val_loss = float(np.mean(np.abs(_predict(model, val[0], val[1], device) - val[2])))
        history.append(val_loss)
        if val_loss < best:
            best, bad = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


ARCHS = {"lstm": LSTMForecaster, "nbeats": NBeatsForecaster}


def dl_fold(panel, fold, arch="lstm", model_name="LSTM", gap=0, use_tso=True, epochs=30,
            batch_size=256, lr=1e-3, patience=5, device=None):
    """LSTM o N-BEATS day-ahead sobre el test de un fold. Devuelve ``(predicciones, tiempos)``."""
    from .data import impute_panel

    if arch not in ARCHS:
        raise ValueError(f"arch debe ser uno de {list(ARCHS)}, no {arch!r}.")
    set_seed()
    device = device or default_device()
    imputed = impute_panel(panel, fold["train_end"], seasonal_lag=168)
    imputed = imputed[imputed["ds"] <= fold["test_end"]]
    train_panel = imputed[imputed["ds"] <= fold["train_end"]]
    pipe = FeaturePipeline(use_tso=use_tso).fit(train_panel)
    table = scaled_table(imputed, pipe)

    # orígenes de entrenamiento: cada día 00:00 UTC cuyo objetivo termina dentro del train
    first = train_panel["ds"].min().normalize() + pd.Timedelta(days=8)
    last = (fold["train_end"] - pd.Timedelta(hours=HORIZON - 1)).floor("D")
    train_origins = pd.date_range(first, last, freq="D")
    _, val_index = inner_validation_split(train_panel["ds"].unique())
    is_val = train_origins >= val_index.min()
    fit_w = build_windows(table, train_origins[~is_val], gap=gap, use_tso=use_tso, require_target=True)
    val_w = build_windows(table, train_origins[is_val], gap=gap, use_tso=use_tso, require_target=True)

    t0 = time.perf_counter()
    model = ARCHS[arch](n_future=fit_w[1].shape[2])
    model, _ = train_dl(model, fit_w[:3], val_w[:3], epochs=epochs, batch_size=batch_size, lr=lr,
                        patience=patience, device=device)
    seconds = time.perf_counter() - t0

    val_pred = _predict(model, val_w[0], val_w[1], device)
    test_w = build_windows(table, forecast_origins(fold), gap=gap, use_tso=use_tso)
    test_pred = _predict(model, test_w[0], test_w[1], device)

    preds, times = [], []
    for zone in pipe.zone_scale_:
        scale = pipe.zone_scale_[zone]
        vm = (val_w[3]["zone"] == zone).to_numpy()
        resid = ((val_w[2][vm] - val_pred[vm]) * scale).ravel()
        tm = (test_w[3]["zone"] == zone).to_numpy()
        ds = np.concatenate([pd.date_range(o, periods=HORIZON, freq="h")
                             for o in test_w[3].loc[tm, "origin"]])
        y_hat = pd.Series((test_pred[tm] * scale).ravel(), index=pd.DatetimeIndex(ds))
        test = (panel[(panel["zone"] == zone) & panel["ds"].isin(y_hat.index)]
                .sort_values("ds")[["ds", "y"]])
        y_hat = y_hat.reindex(test["ds"]).to_numpy()
        band = empirical_interval(y_hat, resid)
        preds.append(make_predictions(test, y_hat, band, zone, fold["fold"], model_name))
        # un modelo global por fold: su tiempo se reparte entre las zonas
        times.append({"model": model_name, "zone": zone, "fold": fold["fold"],
                      "seconds": seconds / len(pipe.zone_scale_)})
    return pd.concat(preds, ignore_index=True), times
