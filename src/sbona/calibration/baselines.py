"""PEMS adaptations. External model sources are imported only in the baseline worker."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch import nn

from .metrics import LEVELS


def causal_history(folds, length=12):
    """At origin t, one-step errors up to t-1 are observed. Gaps get zero context."""
    origins = np.concatenate([x.origins for x in folds])
    errors = np.concatenate(
        [np.where(x.valid[:, 0], x.target[:, 0] - x.mean[:, 0], 0) for x in folds]
    )
    times = origins[:, None] - np.arange(length, 0, -1)
    pos = np.searchsorted(origins, times)
    features = np.where((origins[pos] == times)[..., None], errors[pos], 0)
    calendar = np.stack([(times % 288) / 288, ((times // 288) % 7) / 7], axis=-1)
    return features.astype(np.float32), calendar.astype(np.float32)


class ForestCDF:
    """Reusable QRF predictor, retaining training membership and response ranks."""

    def __init__(self, x, y, trees=32):
        from sklearn.ensemble import RandomForestRegressor

        self.forest = RandomForestRegressor(
            n_estimators=trees,
            random_state=11,
            bootstrap=False,
            max_features=0.7,
            min_samples_leaf=5,
            max_depth=10,
        )
        self.forest.fit(x, y)
        self.leaves = self.forest.apply(x)
        self.y = np.asarray(y)
        self.order = self.y.argsort(axis=0)
        self.trees = trees

    def predict(self, queries, levels=LEVELS, chunk=128):
        out = np.empty((len(queries), self.y.shape[1], len(levels)), np.float32)
        for start in range(0, len(queries), chunk):
            q = self.forest.apply(queries[start : start + chunk])
            mass = np.zeros((len(q), len(self.y)))
            for train, test in zip(self.leaves.T, q.T, strict=True):
                same = test[:, None] == train
                mass += same / same.sum(axis=1, keepdims=True)
            for h, index in enumerate(self.order.T):
                cdf = np.cumsum(mass[:, index], axis=1) / self.trees
                cdf /= cdf[:, -1:]
                threshold = np.asarray(levels) - 8 * np.finfo(cdf.dtype).eps
                where = np.stack([np.searchsorted(row, threshold) for row in cdf])
                out[start : start + len(q), h] = self.y[index[where], h]
        return out


def forest_quantiles(x, y, queries, levels, trees, chunk=128):
    return ForestCDF(x, y, trees).predict(queries, levels, chunk)


class ResidualQRF:
    """One forest per node. Predict accepts observed residual contexts and shared means."""

    def __init__(self, folds, trees=32):
        features, _ = causal_history(folds)
        y = np.concatenate([x.target - x.mean for x in folds[:-1]])
        valid = np.concatenate([x.valid for x in folds[:-1]])
        self.models = []
        for n in range(y.shape[2]):
            active = valid[:, :, n].all(1)
            if active.sum() < 5:
                raise ValueError(f"insufficient complete QRF samples for node {n}")
            self.models.append(ForestCDF(features[: len(y), :, n][active], y[active, :, n], trees))

    def predict(self, context, mean):
        out = np.empty((*mean.shape, len(LEVELS)), np.float32)
        for n, model in enumerate(self.models):
            out[:, :, n] = model.predict(context[:, :, n])
        return out + mean[..., None]


def spci_qrf(folds, trees):
    features, _ = causal_history(folds)
    return ResidualQRF(folds, trees).predict(features[-len(folds[-1].origins) :], folds[-1].mean)


def scale_model(source, bundle, device):
    # Some upstream releases import a missing, unused low_freq_spatial module
    # in backbones/__init__.py. Import only the shipped identity backbone.
    package = "conformal_model.scale.arch.backbones"
    directory = source / "conformal_model/scale/arch/backbones"
    if not (directory / "low_freq_spatial.py").exists() and package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(directory)]
        sys.modules[package] = module
        module.LowFreqIdentityBackbone = importlib.import_module(
            package + ".low_freq_identity"
        ).LowFreqIdentityBackbone
    from conformal_model.scale.arch.config import QuantileModelConfig
    from conformal_model.scale.arch.spec_decoupled_components import SpectralExchangeableQuantileNet

    u, v = bundle.legacy_graph.edge_index.numpy()
    adj = np.zeros((bundle.num_nodes, bundle.num_nodes), np.float32)
    adj[u, v] = adj[v, u] = 1
    cfg = QuantileModelConfig(
        12, bundle.num_nodes, LEVELS.tolist(), bundle.horizon, context_exog_dim=2
    )
    return SpectralExchangeableQuantileNet(
        cfg=cfg, adjacency=adj, gso=torch.from_numpy(adj).to(device)
    )


def corel_model(bundle):
    from lib.nn.decoder.multiquantile_readout import MultiQuantileDecoder
    from lib.nn.encoder_decoder_model import EncoderDecoderModel
    from lib.nn.encoders.corel_encoder import CoRelEncoder

    return EncoderDecoderModel(
        input_size=1,
        output_size=1,
        horizon=bundle.horizon,
        encoder_class=CoRelEncoder,
        decoder_class=MultiQuantileDecoder,
        exog_size=2,
        encoder_kwargs=dict(
            n_instances=bundle.num_nodes,
            hidden_size=64,
            emb_size=16,
            temporal_layers=1,
            gnn_layers=2,
            conv_type="aniso",
            n_neighbors=min(20, bundle.num_nodes - 1),
            at_most_k=False,
        ),
        decoder_kwargs=dict(hidden_size=64, quantiles=LEVELS.tolist()),
    )


def graph_quantiles(method, source, bundle, folds, device, epochs, batch):
    """Fixed-epoch multi-horizon quantile fit, with only observed lagged residuals as inputs."""
    model = scale_model(source, bundle, device) if method == "scale" else corel_model(bundle)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    x, calendar = causal_history(folds)
    valid = np.concatenate([d.valid for d in folds[:-1]])
    residuals = np.concatenate([d.target - d.mean for d in folds[:-1]])
    scale = max(float(residuals[valid].std()), 1e-6)
    levels = torch.tensor(LEVELS, dtype=torch.float32, device=device)

    def forward(rows):
        history = torch.as_tensor(x[rows], device=device) / scale
        time = torch.as_tensor(calendar[rows], device=device)
        if method == "scale":
            return model(history, time)
        q = model(history.unsqueeze(-1), u=time)
        return q.squeeze(-1).permute(1, 2, 3, 0)

    for _ in range(epochs):
        order = np.random.permutation(len(valid))
        for start in range(0, len(order), batch):
            rows = order[start : start + batch]
            mask = torch.as_tensor(valid[rows], device=device)
            if not mask.any():
                continue
            y = torch.as_tensor(residuals[rows], dtype=torch.float32, device=device) / scale
            error = y[mask][:, None] - forward(rows)[mask]
            loss = torch.maximum(levels * error, (levels - 1) * error).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    eval_mean = folds[-1].mean
    out = np.empty((*eval_mean.shape, len(LEVELS)), np.float32)
    with torch.no_grad():
        for i in range(0, len(eval_mean), batch):
            rows = slice(len(valid) + i, len(valid) + i + batch)
            q = forward(rows).sort(dim=-1).values.cpu().numpy()
            out[i : i + batch] = eval_mean[i : i + batch, ..., None] + scale * q
    return out


def deepstuq(bundle, folds, device, epochs, batch, draws, limit):
    """AGCRN_UQ + weight averaging, MC dropout and calibration-only temperature fitting."""
    from model.AGCRN_UQ import AGCRN_UQ
    from scipy.optimize import minimize_scalar
    from scipy.special import ndtri

    args = SimpleNamespace(
        num_nodes=bundle.num_nodes,
        input_dim=1,
        output_dim=1,
        rnn_units=64,
        horizon=bundle.horizon,
        num_layers=2,
        model_name="combined",
        default_graph=True,
        embed_dim=2,
        cheb_k=2,
        p1=0.05 if bundle.dataset == "PEMS08" else 0.1,
    )
    model = AGCRN_UQ(args).to(device)
    for p in model.parameters():
        if p.ndim > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.zeros_(p)
    averaged = torch.optim.swa_utils.AveragedModel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    starts = bundle.starts["train"]
    if limit:
        starts = starts[: limit * batch]
    scaler = bundle.flow_scaler
    flow = (np.where(bundle.flow_valid, bundle.flow, scaler.mu) - scaler.mu) / scaler.sigma

    def features(origins):
        return torch.tensor(
            flow[origins[:, None] + np.arange(-12, 0)], device=device, dtype=torch.float32
        ).unsqueeze(-1)

    for epoch in range(epochs):
        order = np.random.permutation(starts)
        for start in range(0, len(order), batch):
            origins = order[start : start + batch]
            target = bundle.flow[origins[:, None] + np.arange(bundle.horizon)]
            y = torch.tensor(target, device=device, dtype=torch.float32)
            valid = torch.tensor(
                bundle.flow_valid[origins[:, None] + np.arange(bundle.horizon)], device=device
            ) & torch.isfinite(y)
            if not valid.any():
                continue
            mu, log_var = model(features(origins), None)
            error = mu[..., 0][valid] - y[valid]
            lv = log_var[..., 0][valid].clamp(-15, 20)
            loss = (0.9 * abs(error) + 0.1 * (torch.exp(-lv) * error.square() + lv)).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
        if epoch >= epochs // 2:
            averaged.update_parameters(model)
    averaged.eval()
    for layer in averaged.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()

    @torch.no_grad()
    def moments(origins):
        result = []
        for i in range(0, len(origins), batch):
            x = features(origins[i : i + batch])
            m, v = zip(*(averaged(x, None) for _ in range(draws)), strict=True)
            means = torch.stack(m)
            values = torch.cat(
                [means.mean(0), means.var(0), torch.stack(v).mean(0).clamp(-15, 20).exp()], dim=-1
            )
            result.append(values.cpu().numpy())
        return np.concatenate(result).transpose(3, 0, 1, 2)

    calibration = folds[2]
    center, epistemic, aleatoric = moments(calibration.origins)

    def nll(log_t):
        var = (epistemic + aleatoric / np.exp(log_t))[calibration.valid]
        return np.mean(
            np.log(var) + (calibration.target - center)[calibration.valid] ** 2 / var, dtype=float
        )

    optimum = minimize_scalar(nll, bounds=(-12, 12), method="bounded")
    if not optimum.success:
        raise ValueError("temperature optimization failed")
    mu, epi, alea = moments(folds[-1].origins)
    sigma = np.sqrt(epi + alea / np.exp(optimum.x))
    return (
        mu,
        (mu[..., None] + sigma[..., None] * ndtri(LEVELS).astype(np.float32)),
        float(optimum.x),
    )
