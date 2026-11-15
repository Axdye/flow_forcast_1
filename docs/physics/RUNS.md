# Physics route: first executable batch (C1–C5 / E00–E04 inputs)

This runbook covers the code that exists today:

- C1: delivered q/o/v data scripts installed under `scripts/physics_data_v1/`.
- C2: strict physics config, bundle verification, three-variable dataset,
  directed physical graph, shared tensor contracts.
- C3: frozen flow-only Base plus the high-dimensional public correction center.
- C4: frozen-center residual export and train-only PCA diagnostics.
- C5: physics/random/PCA/cluster dictionaries, masked ridge projection,
  physics-guided clustering initialization and history-only coefficient
  prediction (the center/oracle/predicted three-column report).

No GPU training result is claimed here. The local acceptance run was CPU-only.

## 1. Environment

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev,physics]'
python -m pytest -q
```

`physics` is an optional extra that installs scikit-learn; the data bootstrap
itself remains NumPy-only. `torch`, `numpy`, `scipy` and `PyYAML` come from the
base dependencies.

The legacy A/B/C/D pipeline is unchanged. `SCHEMA_VERSION` stays `1`.

## 2. Data bundles (new root, no old artifacts)

Raw sources are pinned in `scripts/physics_data_v1/pems_sources.lock.json`
(ASTGNN commit `9c2e19b9…`). Download and build into a fresh root:

```bash
python scripts/physics_data_v1/rebuild_pems_data.py \
  --datasets PEMS08 PEMS04 \
  --out-root ./data_physics_20261115 \
  --fetch \
  --history 12 \
  --horizons 12 24 48 \
  --window-policy target_only \
  --leakage-check
```

If the raw files are already present, omit `--fetch`. The builder refuses to
replace an existing bundle with a different protocol. Verify without rebuilding:

```bash
python scripts/physics_data_v1/rebuild_pems_data.py \
  --datasets PEMS08 PEMS04 --out-root ./data_physics_20261115 --verify-only
```

Generated layout:

```text
data_physics_20261115/<DATASET>/
  data.npz                 # flow [M,N], mask, node_ids (legacy loader input)
  <DATASET>.csv            # published directed candidate graph
  manifest.json            # fingerprint, hashes, splits, window counts
  configs/staeformer_L{L}_T{T}_s{seed}.json
  physics/
    traffic_raw.npy        # float64 [M,N,3] q/o/v on disk
    traffic_z.npy          # float32 train-only per-channel z-space
    feature_valid.npy      # bool [M,N,3]
    physical_reliability.npy
    graphs.npz             # A_down/A_up/A_ctx, P_down/P_up/P_ctx, costs
    scaler.npz             # q/o/v train-only mean/std
    periodic.npz
    fundamental_diagrams.npz
    windows_L12_T{h}.npz
```

`physical_reliability` is a q=o=0 proxy only. It is never the target validity
mask. Weekdays stay disabled because the bundle has no verified calendar.

## 3. Train the Base from scratch (legacy Stage A)

The physics center never discovers a Base checkpoint automatically. Train the
Base on the **new** bundle first:

```bash
CONFIG=data_physics_20261115/PEMS08/configs/staeformer_L12_T12_s11.json
python -m sbona.cli prepare-data \
  --config "$CONFIG" \
  --data-root ./data_physics_20261115 \
  --output-root ./outputs_physics_20261115

python -m sbona.cli train-base \
  --config "$CONFIG" \
  --data-root ./data_physics_20261115 \
  --output-root ./outputs_physics_20261115 \
  --device cuda
```

Find the selected Stage-A checkpoint explicitly:

```bash
find outputs_physics_20261115 -name checkpoint_best.pt
```

Pass it to the physics route as `--base-checkpoint` (or set `base.checkpoint`).
The physics loader also works if a bare run directory is given: it appends
`checkpoint_best.pt`.

## 4. Verify the new contracts before training

Bundle-only (no checkpoint needed):

```bash
python -m sbona.physics.cli validate-input \
  --config configs/physics/pems08_center_qov.yaml \
  --bundle-only --split val --batch-size 2
```

This verifies the manifest inventory, fingerprint, raw/training hashes, split
and window origins, directed graph invariants and the physical-diagram tables,
then constructs one real batch.

With the trained Base:

```bash
python -m sbona.physics.cli validate-input \
  --config configs/physics/pems08_center_qov.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --split val --batch-size 2
```

`validate-input` checks that the Base checkpoint's `stage` is `A`, its data,
validity, graph, split, scaler and backbone identity hashes match this bundle,
and that the zero-initialized center returns exactly the Base prediction.

## 5. Train the public center

```bash
python -m sbona.physics.cli train-center \
  --config configs/physics/pems08_center_qov.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --run-id pems08_L12_T12_qov_s11 \
  --device cuda
```

Fairness ablation (same architecture, only the encoder input channel changes):

```bash
python -m sbona.physics.cli train-center \
  --config configs/physics/pems08_center_flow.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --run-id pems08_L12_T12_flow_s11 \
  --device cuda
```

Outputs:

```text
outputs_physics_20261115/
  center/<DATASET>/L{L}_T{T}/<kind>/s<seed>/   # or center/<run-id>/
    manifest.json           # environment, identity, hashes
    resolved_config.yaml
    checkpoint_best.pt      # stage PHYS_CENTER
    checkpoint_latest.pt
    metrics.json            # schema physics_metrics_v1
    train.jsonl
    failure.json            # only on failure
  experiments_physics.csv
```

`<kind>` is `flow_residual`, `flow_occ_residual`, `flow_speed_residual` or
`qov_residual`. The new stage name `PHYS_CENTER` means legacy run discovery can
never pick these files up.

Selection is the **deployed center raw MAE on validation** (`raw_mae_all`),
never an oracle reconstruction. `metrics.json` stores Base and Center in the
same document and adds reporting-only deltas; undefined metrics stay `null`.

### CPU wiring smoke (not a scientific result)

A full PEMS08 epoch is minutes-to-hours on a pure-CPU laptop, so use the batch
cap to check that the whole chain (data → frozen Base → center → metrics →
checkpoint → manifest) runs end to end:

```bash
python -m sbona.physics.cli train-center \
  --config configs/physics/pems08_center_qov.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --run-id cpu_smoke \
  --smoke-batches 8 \
  --max-epochs 1 --patience 1 \
  --device cpu
```

`--smoke-batches N` caps training and validation at the first `N` batches per
split. Such a run is written with `evaluation_scope: limited_smoke` and
`scientific: false`, and it deliberately does **not** append to
`experiments_physics.csv`. Never quote its MAE as a result.

## 6. What the center actually is

```text
Backbone node_hidden [B,N,D_b] -> FeatureProjector -> H [B,N,64]
traffic_z [B,L,N,C] -> per-node temporal Conv1d -> Z [B,N,64]
P_ctx @ Z -> S [B,N,64]
concat(H, Z, S) -> LayerNorm -> 192 -> 128 -> T -> delta_z [B,T,N,1]
center_z = base_z + delta_z
center_raw = flow_scaler.inverse(center_z)
```

- The backbone is frozen and always in eval mode.
- The final head layer is zero-initialized, so the initial center is exactly the
  Base.
- The output scale is always the reconstructed **legacy flow** scaler
  (`C_z = Base_z + Δ_z`, `C_raw = flow_scaler.inverse(C_z)`). q/o/v channels are
  inputs only.
- `center.channels` is the single switch. `flow` and `qov` variants share every
  parameter except `Conv1d(in_channels=1|3)`. With `temporal_dim=32` and
  `temporal_kernel=3` that difference is exactly 192 parameters.

## 7. Residual cache and PCA diagnostics (C4)

Export train/val residuals from **one frozen center** (test splits are refused):

```bash
python -m sbona.physics.cli export-residuals \
  --config configs/physics/pems08_center_qov.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --center-checkpoint outputs_physics_20261115/center/<run>/checkpoint_best.pt \
  --splits train val \
  --residual-id pems08_qov_s11
```

Output:

```text
outputs_physics_20261115/residuals/PEMS08/pems08_qov_s11/
  export.json               # command summary
  train/{metadata.json,residuals.npz}
  val/{metadata.json,residuals.npz}
```

`metadata.json` records `center_checkpoint_hash`, `center_config_hash`,
bundle/window/split/graph hashes, the origin hash and the mask policy. A cache
from a different center is rejected by `load_residual_cache`.

PCA is fitted on **train only** and validated on **val**:

```bash
python -m sbona.physics.cli analyze-residuals \
  --train-dir outputs_physics_20261115/residuals/PEMS08/pems08_qov_s11/train \
  --val-dir   outputs_physics_20261115/residuals/PEMS08/pems08_qov_s11/val \
  --dimensions 4,8,16,32,64 \
  --output outputs_physics_20261115/residuals/PEMS08/pems08_qov_s11/analysis
```

The table reports explained energy and val reconstruction MAE/RMSE for each
`M` with and without a mean bias term. Invalid target elements are excluded;
for fitting they are mean-imputed (`MASK_POLICY` is recorded). This curve is an
expression reference, not a deployment gain.

## 8. Dictionary, projection and clustering (C5)

Initialise a dictionary (train residual cache only):

```bash
python -m sbona.physics.cli init-dictionary \
  --config configs/physics/pems08_center_qov.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --train-dir .../residuals/PEMS08/pems08_qov_s11/train \
  --val-dir   .../residuals/PEMS08/pems08_qov_s11/val \
  --kind cluster --mode residual --clusters 16 \
  --output outputs_physics_20261115/dictionaries/pems08_cluster16_s11
```

`--kind`:

- `physics` - interpretable atoms (`trend`, neighbour propagation, pressure,
  capacity recovery, optional phase profile);
- `random` - seeded Gaussian baseline;
- `cluster` - train-residual cluster mean/medoid templates. `--mode physics`
  also uses train future q/o/v descriptors; the deployed model never sees them.

`init-dictionary` writes `dictionary.npz`, `dictionary.json` and (for cluster
mode) `initialization.json` with sizes, medoids, bounded operator-strength
priors, small-residual flags and seed stability (ARI when scikit-learn is
available).

Oracle projection of a fixed dictionary:

```bash
python -m sbona.physics.cli project-residuals \
  --config configs/physics/pems08_center_qov.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --dictionary outputs_physics_20261115/dictionaries/pems08_cluster16_s11 \
  --residuals .../residuals/PEMS08/pems08_qov_s11/val \
  --output outputs_physics_20261115/projection/pems08_cluster16_s11 \
  --ridge 1e-4
```

The masked ridge solve (column-normalised, Cholesky with least-squares
fallback) reports rank/condition/active atoms. `projection.json` stores the
center and oracle metrics in one document.

Optional learned static dictionary:

```bash
python -m sbona.physics.cli fit-dictionary \
  --config configs/physics/pems08_center_qov.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --dictionary outputs_physics_20261115/dictionaries/pems08_cluster16_s11 \
  --train-dir .../residuals/PEMS08/pems08_qov_s11/train \
  --val-dir   .../residuals/PEMS08/pems08_qov_s11/val \
  --output outputs_physics_20261115/dictionaries/pems08_learned16_s11 \
  --epochs 20 --ridge 1e-4
```

## 9. History-only coefficient prediction (C5)

```bash
python -m sbona.physics.cli train-coefficients \
  --config configs/physics/pems08_center_qov.yaml \
  --base-checkpoint outputs_physics_20261115/.../checkpoint_best.pt \
  --dictionary outputs_physics_20261115/dictionaries/pems08_cluster16_s11 \
  --train-dir .../residuals/PEMS08/pems08_qov_s11/train \
  --val-dir   .../residuals/PEMS08/pems08_qov_s11/val \
  --predictor linear \
  --output outputs_physics_20261115/coefficients/pems08_cluster16_linear_s11
```

`--predictor mean|linear|mlp`. The MLP uses output-space loss with the oracle
coefficient only as an auxiliary term and early-stops on validation deployed
raw MAE. The deployed signature is history only; `a*` stays in the trainer.

`coefficients.json` always contains three columns under `methods`:

- `center` - frozen center, no dictionary correction;
- `oracle` - `C + P a*` (expression ceiling);
- `predicted` - `C + P a_hat(history)` (deployment number).

Plus `predictor.pt` for reloading. With `--batch-limit N` the run is marked
`evaluation_scope: limited_smoke` and `scientific: false`.

## 10. Tests

```bash
python -m pytest -q tests/physics
python -m pytest -q                     # legacy + physics
python -m ruff check src/sbona/physics tests/physics
```

The delivered data scripts are copied byte-for-byte; their own 12 unit tests run
with:

```bash
python -m unittest discover -s scripts/physics_data_v1 \
  -p 'test_rebuild_pems_data.py' -v
```

`tests/physics/` builds a synthetic bundle through the delivered
`build_bundle`, then checks identity hashes against the legacy `make_hashes`,
tensor contracts, graph orientation, zero-delta initialization, frozen
backbone, channel parity, metrics/table schema and a one-epoch center smoke run.
C4/C5 tests cover residual identity/rejection, PCA reconstruction rows,
synthetic coefficient recovery, zero/rank-deficient atoms, masked-ridge
geometry, dictionary save/load, train-only clustering and the full CLI pipeline
(export → analyze → init → project → coefficients).

## 11. Known limits of this batch

- Only PEMS08 L=12/T=12 is configured. Copy the YAML and change
  `bundle.dataset`/`horizon` for PEMS04 or T=24/48; the bundle already contains
  those window files.
- `legacy_5d` is not implemented in `PhysicsCenter`. The old `train-single`
  Stage-B model remains the external five-dimensional row.
- Precision is `fp32`; bfloat16 is not enabled for this trainer yet.
- Physics atoms are a first executable set. `definition=difference` is
  supported, but bounded operator parameters `η` are not yet learned jointly;
  the cluster priors only bound the initial atom strength.
- No memory/Retrieve–Adapt, coefficient distribution or analytic moments yet.
- The GPU commands above are the server plan. They have not been executed in
  this working tree, so no accuracy number should be quoted from them yet.
  `--smoke-batches`/`--batch-limit` runs are explicitly non-scientific.
