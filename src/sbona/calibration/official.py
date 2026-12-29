"""Pinned author components with an explicit chronological PEMS protocol."""

import copy
import inspect
import json
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .baselines import causal_history
from .metrics import LEVELS


def scale_imports(source):
    # Reuse the import compatibility fix, without importing TSL or PyG.
    import importlib
    import sys
    from types import ModuleType

    name = "conformal_model.scale.arch.backbones"
    directory = source / "conformal_model/scale/arch/backbones"
    if not (directory / "low_freq_spatial.py").exists() and name not in sys.modules:
        module = ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module
        module.LowFreqIdentityBackbone = importlib.import_module(
            name + ".low_freq_identity"
        ).LowFreqIdentityBackbone


def scale_author(source, bundle, folds, device, output, epochs, batch, limit):
    scale_imports(source)
    import conformal_model.scale.arch.spec_decoupled_trainer as author
    from conformal_model.scale.arch.config import QuantileModelConfig

    features, calendar = causal_history(folds)
    fit, audit, _, evaluation = folds
    n_fit, n_audit = len(fit.origins), len(audit.origins)
    residual = np.concatenate([fit.target - fit.mean, audit.target - audit.mean])
    valid = np.concatenate([fit.valid, audit.valid])
    # The author trainer has no mask argument. Exclude incomplete examples.
    fit_indices = np.flatnonzero(valid[:n_fit].all(axis=(1, 2)))
    val_indices = np.flatnonzero(valid[n_fit:].all(axis=(1, 2))) + n_fit
    if limit:
        fit_indices = fit_indices[: limit * batch]
        val_indices = val_indices[: limit * batch]
    if not len(fit_indices) or not len(val_indices):
        raise ValueError("author SCALE trainer requires complete fit and audit examples")
    normalizer = max(float(np.std(residual[fit_indices])), 1e-6)
    u, v = bundle.legacy_graph.edge_index.numpy()
    adjacency = np.zeros((bundle.num_nodes, bundle.num_nodes), np.float32)
    adjacency[u, v] = adjacency[v, u] = 1
    # The upstream manager hardcodes its default seed. Override that constant
    # before construction so initialization, data order and fitting all use 11.
    original = author._DEFAULT_TRAIN
    author._DEFAULT_TRAIN = {**original, "seed": 11}
    try:
        trainer = author.SpectralExchangeablescale(
            QuantileModelConfig(
                12, bundle.num_nodes, LEVELS.tolist(), bundle.horizon, context_exog_dim=2
            ),
            adjacency=adjacency,
            epochs=epochs,
            batch_size=batch,
            device=device,
            best_ckpt_path=output / "scale_best.pt",
        )
    finally:
        author._DEFAULT_TRAIN = original
    trainer.fit(
        torch.tensor(features[: n_fit + n_audit] / normalizer),
        torch.tensor(residual / normalizer, dtype=torch.float32),
        torch.tensor(calendar[: n_fit + n_audit]),
        train_indices=fit_indices,
        val_indices=val_indices,
    )
    q = (
        trainer.predict_residual_quantiles(
            torch.tensor(features[-len(evaluation.origins) :] / normalizer),
            torch.tensor(calendar[-len(evaluation.origins) :]),
        )
        .sort(dim=-1)
        .values.numpy()
    )
    protocol = {
        "network": "official SpectralExchangeableQuantileNet",
        "trainer": "official SpectralExchangeablescale.fit/predict_residual_quantiles",
        "loss": "official pinball + crossing penalty (15)",
        "optimizer": "author AdamW and ReduceLROnPlateau, author early stopping",
        "split": "fit for training; audit for early stopping; no evaluation labels in fitting",
        "normalizer_fit_only": normalizer,
        "fit_examples": len(fit_indices),
        "audit_examples": len(val_indices),
        "seed_override": 11,
        "incomplete_examples": "dropped for author unmasked trainer",
        "quantile_rearrangement": True,
        "scope": "author model/trainer, shared-base PEMS data adaptation; not original full benchmark reproduction",
    }
    return evaluation.mean[..., None] + normalizer * q, None, protocol


def deepstuq_author(source, bundle, folds, device, output, epochs, batch, draws, awa_epochs, limit):
    import model.train_methods as methods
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
        teacher_forcing=False,
        real_value=False,
        device=device,
    )
    model = AGCRN_UQ(args).to(device)
    for p in model.parameters():
        nn.init.xavier_uniform_(p) if p.ndim > 1 else nn.init.uniform_(p)
    mu_train, sigma_train = bundle.flow_scaler.mu, bundle.flow_scaler.sigma
    flow = (np.where(bundle.flow_valid, bundle.flow, mu_train) - mu_train) / sigma_train

    def examples(origins):
        x = flow[origins[:, None] + np.arange(-12, 0)].astype(np.float32)
        y = bundle.flow[origins[:, None] + np.arange(bundle.horizon)].astype(np.float32)
        valid = bundle.flow_valid[origins[:, None] + np.arange(bundle.horizon)]
        good = valid.all(axis=(1, 2)) & np.isfinite(y).all(axis=(1, 2))
        return TensorDataset(
            torch.from_numpy(x[good, ..., None]), torch.from_numpy(y[good, ..., None])
        )

    starts = bundle.starts["train"]
    if limit:
        starts = starts[: limit * batch]
    trainset = examples(starts)
    auditset = examples(folds[1].origins[: limit * batch] if limit else folds[1].origins)
    if not len(trainset) or not len(auditset):
        raise ValueError("no complete author training examples")
    loader = DataLoader(
        trainset, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(11)
    )
    auditloader = DataLoader(auditset, batch_size=batch)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, eps=1e-8, weight_decay=1e-6)
    best = float("inf")
    best_state = None
    stale = 0
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            mu, lv = model(x, None)
            # Same combined heteroscedastic objective as author BasicTrainer.
            loss = 0.9 * abs(mu - y).mean() + 0.1 * (torch.exp(-lv) * (y - mu).square() + lv).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite DeepSTUQ loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        model.eval()
        losses = []
        with torch.no_grad():
            for x, y in auditloader:
                pred, _ = model(x.to(device), None)
                losses.append(float(abs(pred - y.to(device)).mean()))
        validation = float(np.mean(losses))
        history.append(
            {"epoch": epoch + 1, "train_loss": total / len(loader), "audit_mae": validation}
        )
        print(json.dumps(history[-1]), flush=True)
        if validation < best:
            best, stale = validation, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, output / "deepstuq_pretrain_best.pt")
        else:
            stale += 1
        if stale >= 15:
            break
    model.load_state_dict(best_state)
    corrections = []
    if awa_epochs:
        if awa_epochs < 2:
            raise ValueError("AWA needs at least two epochs for an averaging update")
        # Upstream function has undefined model, uses CPU data after creating
        # CUDA inputs, and hardcodes .cuda(). Patch only those transport/name bugs.
        code = inspect.getsource(methods.awa_train_combined)
        replacements = {
            "params=model.parameters()": "params=trainer.model.parameters()",
            "input = input.cuda(non_blocking=True)": "input = input.to(trainer.args.device)",
            "label = label.cuda(non_blocking=True)": "label = label.to(trainer.args.device)",
            "trainer.model.forward(data, target, teacher_forcing_ratio=0.5)": "trainer.model.forward(input, None, teacher_forcing_ratio=0.5)",
        }
        for before, after in replacements.items():
            if before not in code:
                raise ValueError("pinned author AWA code changed; patch requires review")
            code = code.replace(before, after)
            corrections.append({"before": before, "after": after})
        namespace = dict(vars(methods))
        exec(
            compile(code, str(source / "model/train_methods.py") + "[transport fixes]", "exec"),
            namespace,
        )
        trainer = SimpleNamespace(model=model, train_loader=loader, args=args, loss=nn.L1Loss())
        model = namespace["awa_train_combined"](trainer, awa_epochs).to(device)
    torch.save(model.state_dict(), output / "deepstuq_final.pt")
    model.eval()
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()

    @torch.no_grad()
    def moments(origins):
        results = []
        for i in range(0, len(origins), batch):
            o = origins[i : i + batch]
            x = torch.tensor(
                flow[o[:, None] + np.arange(-12, 0)], dtype=torch.float32, device=device
            ).unsqueeze(-1)
            m, lv = zip(*(model(x, None) for _ in range(draws)), strict=True)
            m = torch.stack(m)
            if not torch.isfinite(m).all() or not torch.isfinite(torch.stack(lv)).all():
                raise ValueError("nonfinite DeepSTUQ MC prediction")
            values = torch.cat([m.mean(0), m.var(0), torch.stack(lv).mean(0).exp()], dim=-1)
            results.append(values.cpu().numpy())
        return np.concatenate(results).transpose(3, 0, 1, 2)

    cal = folds[2]
    mu, epi, alea = moments(cal.origins)

    def nll(log_t):
        var = (epi + alea / np.exp(log_t))[cal.valid]
        return np.mean(np.log(var) + (cal.target - mu)[cal.valid] ** 2 / var, dtype=float)

    optimal = minimize_scalar(nll, bounds=(-12, 12), method="bounded")
    if not optimal.success:
        raise ValueError("temperature fitting failed")
    mu, epi, alea = moments(folds[-1].origins)
    q = mu[..., None] + np.sqrt(epi + alea / np.exp(optimal.x))[..., None] * ndtri(LEVELS)
    protocol = {
        "network": "official AGCRN_UQ",
        "pretrain": "author combined loss and Adam; audit early stopping",
        "awa": "author awa_train_combined with recorded bug fixes" if awa_epochs else "disabled",
        "awa_epochs": awa_epochs,
        "author_code_fixes": corrections,
        "history": history,
        "mc_samples": draws,
        "log_temperature": float(optimal.x),
        "temperature": "Gaussian NLL minimized only on calibration segment",
        "intervals": "author combined MC mean variance + exp(mean(log_variance))/temperature",
        "scope": "author model and AWA function, chronological PEMS loader/device adaptation; upstream main.py has unresolved names",
        "fit_examples": len(trainset),
        "audit_examples": len(auditset),
    }
    return q.astype(np.float32), mu, protocol
