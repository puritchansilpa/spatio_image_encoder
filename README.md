# spatio_image_encoder

Forecasting from **many correlated exogenous variables with short history** by turning each timestep into an image, so that a model can use *where* variables sit relative to each other.

Status: research prototype, pre-results. Written for handoff, so it says what exists, what is broken, and what to do next, in priority order.

---

## 1. Idea and hypothesis

Each timestep is a vector of many variables (sensors, turbines, weather stations). The pipeline:

1. Places every variable at a 2D position using a similarity-preserving projection (DeepInsight-style: t-SNE / UMAP / kPCA / PaCMAP, then convex-hull rotation onto a pixel grid).
2. Draws each variable as a blob whose colour channels carry **value**, **velocity** and **acceleration** (Savitzky-Golay derivatives, which must be causal).
3. Stacks frames over time into a short "video" and regresses the target at a future horizon.

**Claim to test (and only this):** when exogenous variables have latent similarity structure and history is short, placing variables by similarity beats the same information without that structure.

The paper is about the **representation**. The backbone is deliberately interchangeable. If the layout helps across very different backbones, that is the evidence.

What exists in the literature, for positioning: time-series-to-image methods (GAF, MTF, recurrence plots) encode *temporal* dynamics of one series; DeepInsight / REFINED / IGTD encode *static* feature vectors. Encoding the cross-sectional layout of exogenous variables frame by frame is the gap this repo targets. Always re-check related work before claiming novelty.

---

## 2. Repo contents and status

```
src/spatio_image_encoder/   the encoder package (NumPy/SciPy/scikit-learn; PyTorch optional)
    config.py               EncoderConfig = LayoutConfig + RenderConfig + ChannelConfig
    layout.py               similarity layout, min-area-rectangle rotation, collision-free pixel assignment
    layout_quality.py       layout quality report; tune grid size, perplexity and splat size on train data
    derivatives.py          causal Savitzky-Golay derivatives, causal forward fill
    render.py               variables -> pixels as a sparse linear map (point, disk, Gaussian splat)
    encoder.py              SpatialTimeSeriesEncoder: fit on train rows, transform to frames
    windows.py              chronological split, forecasting windows (frames, target history, targets)
    pipeline.py             prepare_data: split, leakage check, fit on train, encode, window; shuffled_layout control
    synthetic.py            synthetic data with known structure: clusters, moving front (P0 go/no-go)
    tuning.py               hyperparameter search (Optuna) for every model, encoder settings included
    datasets.py             load_wind, load_appliances, load_air_quality: cleaned real datasets (no scaling)
    experiment.py           run_experiment: every baseline and every seed of the backbones, resumable; CLI
    ablation.py             one-change-at-a-time ablations of the representation, paired table
    history.py              history-length sweep: train on the last 100/30/10/3% of the training period
    campaign.py             run_campaign: tuning, benchmark, history sweep and ablations for one dataset, resumable
    plots.py                figures: error vs history length, accuracy vs training cost (matplotlib)
    torch_data.py           PyTorch Dataset adapter
    utils.py                seed_everything
    benchmarks/             baselines scored on exactly the image model's windows
        data.py             BenchmarkData (same anchors, scaling and values), similarity graph
        classical.py        seasonal naive, ridge and LightGBM on lag features
        nn/                 TimeXer, iTransformer, PatchTST, MTGNN (PyTorch) + shared training loop
        runner.py           default_baselines, run_benchmark over seeds, results table
    models/                 the image backbones (PyTorch), trained with the baselines' loop
        common.py           shared forecast head (positions kept), static channels, DropPath
        convlstm.py         ConvLSTM (cell ported from OpenSTL)
        simvp.py            SimVP v2 with gSTA or TAU translator (blocks ported from OpenSTL)
        predformer.py       PredFormer TSST (reimplemented from the paper)
        __init__.py         default_image_models, run_layout_control
tests/                      pytest suite (causality, train-only fitting, layout, windows, leakage)
notebooks/kaggle_baselines.ipynb      baselines on a Kaggle GPU
notebooks/kaggle_image_models.ipynb   the three backbones + shuffled-layout control on a Kaggle GPU
notebooks/kaggle_tuning.ipynb         staged, resumable tuning of every model, then the final run
notebooks/kaggle_benchmark.ipynb      real data (wind, appliances, air quality): all baselines + all seeds of the 3 backbones + layout control
notebooks/kaggle_ablation.ipynb       ablations: layout, splat size, channels, static channels, exogenous on/off
notebooks/kaggle_history.ipynb        history-length sweep, layout gap by history, figure
notebooks/kaggle_run_all.ipynb        everything for one dataset; switch tasks on or off (start here)
notebooks/kaggle_appliances.ipynb     UCI appliances: smaller plan with tuned settings copied from all_xy (CPU or GPU)
notebooks/kaggle_air_quality.ipynb    UCI air quality: full plan with tuned settings copied from all_xy (CPU)
notebooks/                  the two older benchmark notebooks (not yet ported; results invalid, see below)
notebooks/legacy/           the original TensorFlow encoder template, kept for reference
```

| Path | What it is |
|---|---|
| `src/spatio_image_encoder` | The representation. Framework-neutral: frames are float32 NumPy arrays of shape (time, channels, height, width). |
| `notebooks/nrel_wind_power_benchmark.ipynb` | 200 turbines + masts, target = total farm power, horizon 6. ResNet50 (ImageNet) per frame + temporal CNN / transformer / attention heads. |
| `notebooks/electricity_benchmark.ipynb` | Electricity series + 1 lag, 96-step-ahead multi-target, ResNet50 regressor, one PatchTST-style metric cell. |
| `notebooks/legacy/encoder_template.ipynb` | Original TensorFlow template (`SpatialTimeSeriesEncoder`, `EndToEndVideoPipeline`, CNN-TCN). Superseded by the package. |

Code runs on Kaggle GPUs. Datasets are private Kaggle datasets (`puritchansilpa/...`). Add the original sources and licences in section 6 before making the repo public.

### Known problems (fix before any number is reported)

1. **Leakage in both benchmark notebooks.** `MinMaxScaler`, the DeepInsight layout (`it.fit(X_scaled)`), the per-channel scalers and the target scaler are all fitted on the **full** dataset before the chronological split. The package fits everything on training rows only (`prepare_data`). Port the notebooks onto the package and re-run everything. Existing numbers are not valid evidence.
2. **No exogenous/endogenous split.** In both notebooks the target is built from columns that are also in the image (Electricity predicts the series themselves; NREL predicts the sum of `Power` columns that are image inputs). The central claim ("exogenous variables help") cannot be tested until the target's own history is a separate input and the exogenous variables are the image. *Package:* `prepare_data` takes `x_exog` and `y` separately, returns the target history as its own input, and raises `TargetLeakageError` if the target is a linear function of same-timestep exogenous columns (as with the NREL sum of `Power` columns).
3. **No baselines.** There is no LightGBM, linear, or raw-variable-token model on the same split. The only saved NREL result is weak (scaled MAE 0.175, RMSE 40.3 MW, R² 0.054 in the last saved output) and nothing to compare it against.
4. **Pretrained ResNet50 is a confound.** The benchmarks use ImageNet weights, the template uses a from-scratch CNN. Any gain could come from pretraining rather than layout. *Decision:* all backbones train from scratch, which also frees the channel count from RGB.
5. **Derivative causality.** *Fixed in the package.* The template's `savgol_filter` was centred, so velocity and acceleration at t used t+1 and later. `causal_savgol` fits each polynomial on the trailing window and evaluates it at the last point; tests check that changing future rows never changes past frames. (The notebooks' shifted filter was causal but lagged by half a window.)
6. **Housekeeping.** *Mostly done:* notebooks renamed to `.ipynb` under `notebooks/`; kPCA config bugs fixed; `seed_everything`; `pyproject.toml` and `requirements.txt`. Still open: leftover mock-data cells ("8600 rows, 406 columns") in the notebooks.
7. **Other encoder bugs fixed in the package.** Frames were `uint8` after a sigmoid squash (quantised, and a z-score of 0 looked like background); anti-aliased circles blended values into the background; colliding variables overwrote each other; coordinates were scaled with the image height on both axes; and each split was transformed separately, so derivatives at the start of validation and test had no history. Frames are now float32 z-scores, shared pixels average, collisions can be resolved by optimal assignment (`collisions="resolve"`, the default), and the whole series is encoded once with causal operations.

---

## 3. Replacing CNN-TCN

CNN-TCN is two generic pieces glued together and adds nothing to the contribution. Replace it with backbones that (a) model space and time jointly and (b) **know where variables are**. Plain convolutions are translation-equivariant, so a filter cannot tell *which* variable it is looking at.

### Input spec (implemented in `ChannelConfig` and `RenderConfig`)

Per timestep, a small grid (default 32x32; 224x224 mostly wastes capacity on an image with a few hundred isolated blobs).

Dynamic channels, stored per frame (`ChannelConfig.dynamic`):

- `value`: z-score using training mean and std
- `velocity`, `acceleration`: causal Savitzky-Golay derivatives, z-scored on train
- `missing` (optional): 1 where the value was missing and forward-filled

Static channels, identical for every frame and returned once by `static_channels()` (`ChannelConfig.static`):

- `mask`: occupancy (which pixels hold a variable)
- `coord_x`, `coord_y`: CoordConv
- `variance`, `target_corr` (optional): per-variable attributes drawn at each variable's pixel, replacing blob size as a way to show them

Splat (`RenderConfig.splat`, ablate): `point` (default), `disk` with the original size strategies, or `gaussian`.

The target's own recent history goes in as a **separate vector branch** and is given to every model, baselines included, so that "exogenous on/off" is a clean ablation.

### Backbones (decided; PyTorch)

The three differ in how much they rely on neighbouring pixels, which is what the layout controls. The layout's benefit should be largest for ConvLSTM and smallest for PredFormer; a benefit on all three is the strongest evidence.

1. **ConvLSTM** (Shi et al., 2015): recurrent, local convolutions. Established default.
2. **SimVP with gSTA / TAU** (Gao et al., 2022; Tan et al., 2023): recurrent-free, large-kernel gated attention, so distant variables can interact. Implemented in [OpenSTL](https://github.com/chengtan9907/OpenSTL) alongside ConvLSTM.
3. **PredFormer** (Tang et al., 2024): pure transformer, global attention; position enters only through its encoding (add a 2D relative-position bias). New.

All three are in `spatio_image_encoder.models` and end in the same `ForecastHead`: a 1x1 convolution to a few channels, then **flatten, not pool** (pooling would throw away which pixel, i.e. which variable, a feature came from), concatenated with an embedding of the target history, plus a linear autoregressive skip from the history. Static channels (mask, coordinates) are appended to every frame. Implementation notes:

| Model | Input to the head | Defaults | Source |
|---|---|---|---|
| `ConvLSTMForecaster` | last hidden state of the top layer | 3 layers x 64, 5x5 kernels, 2x2 patches (pixel unshuffle) | cell ported from OpenSTL (Apache-2.0) |
| `SimVPForecaster` | translator output at the last step | `model_type="gsta"` (or `"tau"`), hid_S 32, hid_T 128, 2 encoder / 4 translator blocks, mlp ratio 4 | blocks ported from OpenSTL (Apache-2.0) |
| `PredFormerForecaster` | last frame's patch tokens | TSST, 4x4 patches, dim 128, 2 layers, SwiGLU gated transformers, sinusoidal position | reimplemented from the paper (the authors' repo has no licence) |

At 32x32 with 200 variables these are 2.4-3.6M parameters, about 1M of it in the head's flatten layer; shrink `head_channels` or `d_hidden` to match the baselines' size. SimVP's decoder is not needed for forecasting a scalar and is left out, as are ConvLSTM's frame output and PredFormer's patch decoder. Skipped: PredRNN (built for long video, costly to tune), Earthformer, ViViT and VideoMamba (data-hungry), VMRNN (less mature).

**Rules:** match parameter counts and tuning budget across your models and baselines; report mean and std over at least 5 seeds; keep the same backbone for every layout ablation. The main evidence is that the layout benefit appears on two or three very different backbones.

---

## 4. Experiments, in priority order

Everything below is run on every dataset unless noted. "Layout" = DeepInsight (t-SNE/UMAP).

**P0, go/no-go (do first, before building anything else)**
- Layout vs **shuffled layout** (same pixels, variables placed randomly; `encoder.with_shuffled_layout(seed)`) on both synthetic sets (`make_clustered_exogenous`, `make_moving_front`) and one real set. If the layout does not beat shuffled, stop and rethink. This is the single most important result in the project.

**P1, main table**
- Layout vs raw variable tokens with learned identity embeddings (same backbone family, no image).
- Layout vs graph model over a variable-similarity graph (MTGNN-style or a simple GNN). Same neighbourhood information without pixels; if it matches the image, the image adds nothing unique.
- Exogenous variables on vs off (endogenous history only).
- Baselines: seasonal naive, ridge/ARIMAX with lags, **LightGBM on lag features** (most likely to win, so it must be included), TimeXer or a patch transformer with covariates.

**P2, history-length sweep (this is what makes "short history" a result)** (`history.py`, `notebooks/kaggle_history.ipynb`; see "History-length sweep" in section 10)
- Train on 100%, 30%, 10%, 3% of history. Plot each model's error against history length. The expected story is that the layout's benefit grows as history shrinks, or it does not, and the plot says which.

**P3, ablations** (`ablation.py`, `notebooks/kaggle_ablation.ipynb`; see "Ablations" in section 10)
- Layout method: DeepInsight (t-SNE, UMAP, PaCMAP), PCA, correlation-based, random.
- Differential channels on/off; single pixel vs disk vs Gaussian splat; static attribute channels (`variance`, `target_corr`) on/off.
- Grid resolution and collision rate (`Layout.collision_report()`; `collisions="allow"` vs `"resolve"`).
- Layout refit schedule (static vs refit on a rolling window) to test drift.
- Optional extension: layout built from lagged relationships to the target (cross-correlation or Granger-style) instead of plain feature similarity.

**P4, analysis for the paper**
- One figure of the learned layout against real geography (turbine coordinates, if available) or sensor grouping. Which variables ended up adjacent, and does it match the domain?

**Protocol (non-negotiable)**
- Chronological split, then fit scaler, layout and size strategy on train only. Rolling-origin evaluation where possible.
- Past-only exogenous inputs at first (no future covariates). State this plainly.
- Horizons 1, 6 and 24 steps, predicted jointly and reported separately (10 min, 1 h, 4 h for 10-minute data). The exogenous benefit should differ by horizon; report the curve, not one number.
- Report MSE and MAE on a clearly stated scale, plus the shuffled-layout and baseline numbers in the same table.

---

## 5. Baselines (checklist)

Implemented in `spatio_image_encoder.benchmarks`. Every baseline uses the image model's split, anchor times, target scaling and exogenous values (`prepared.x_scaled`, what the `value` channel draws), and all neural baselines share one training loop (`TrainConfig`: Adam, early stopping on validation MSE). The networks are ported from the Time-Series-Library (TimeXer, iTransformer, PatchTST) and the MTGNN authors' code; each file lists its few deviations (horizon head instead of a 1..pred_len path, no timestamp features, patch length for short histories).

Five main baselines, chosen to answer different objections:

- [x] **LightGBM on lag features**: the strong tabular baseline; if it wins, the image adds nothing in practice.
- [x] **TimeXer**: the current exogenous-variable transformer (endogenous patches + exogenous variate tokens).
- [x] **iTransformer**: one token per variable with no positions, so it is the same information as the image without the layout.
- [x] **PatchTST**: channel-independent; on the target alone it measures what the exogenous variables add.
- [x] **MTGNN with a fixed similarity graph** (built from the same training correlations as the layout): the same neighbourhood information without pixels.

Sanity floor (cheap, always report): seasonal naive; ridge with lags. Both implemented.

Control: **iTransformer with identity embeddings** (`itransformer_id`). The published iTransformer and TimeXer build each variable's token from its values alone, so they cannot tell exogenous variables apart (a test checks this: permuting the columns leaves their output unchanged). On the synthetic data, where columns are shuffled and identically distributed, that limits them to about naive accuracy, and a learned per-variable embedding closes most of the gap to ridge. The image gives each variable a fixed position, which also identifies it, so report this control: it separates "knows which variable is which" from "knows which variables are similar". Per-window normalisation (on by default in both, as published) also discards the level of each exogenous variable; try `use_norm=False` where levels carry the signal.

Why ported rather than called from a library (checked in source): in neuralforecast only TSMixerx, TimeXer, TFT, NHITS, NBEATSx and TiDE accept historical exogenous variables (iTransformer, TimesNet and Informer accept future-known ones only; PatchTST and DLinear none), and Time-Series-Library is a script runner with its own data loaders and splits. Porting keeps every model on the same windows. `results_table` states which baselines saw the exogenous variables.

- [ ] Optional context only: zero-shot foundation model with covariates (Chronos-2 or TabPFN-TS). Frame it as context, not a head-to-head claim.

---

## 6. Datasets

Aim for 3 to 4. A negative result on a boundary dataset makes the paper more credible. Verify variable counts, licences and splits at the source before committing.

| Role | Dataset | Notes |
|---|---|---|
| Controlled | **Synthetic clusters** (`make_clustered_exogenous`) | 200 variables in 8 correlated clusters, 8,000 steps. The target follows three clusters with leads 1, 6 and 24 steps (the 6-step one through a wind-power-like curve) plus its own AR noise; columns differ in noise level and texture. Tests whether the layout groups clusters and whether models find the right variables per horizon. Even with the true cluster signals the 24-step gain is small (raise `weights` for the 24-step cluster to change that). |
| Controlled | **Synthetic moving front** (`make_moving_front`) | 200 sensors on a field crossed by a disturbance (frozen turbulence); the target is at the downstream edge, so each sensor leads it by its distance upwind and only sensors in the target's lane matter. Relevance depends on position, as on a wind farm; true coordinates are returned for the `given` layout and for comparing a learned layout with geography. Exogenous sensors cut ridge's 24-step error by about 60%. |
| Real, spatial | **Wind farm** (`load_wind`, private Kaggle dataset `wind-spatio-temporal-dataset-filled`) | Hourly, 200 turbines (power and wind speed) + met masts (speed, direction). Target = total farm power; image = turbine and mast wind speeds and mast direction as sin/cos (`exog="speed"`), so the endogenous/exogenous split of section 2 holds and the leakage check passes. `exog="speed+power"` adds each turbine's power (the target is their sum: report as a separate setting; the leakage check is off for it). No turbine coordinates in the file, so the layout-vs-geography figure needs them from the source; SDWPF (KDD Cup 2022) has coordinates if not. |
| Real, sensors | **UCI Appliances energy** (`load_appliances`) | 19,735 rows of 10 minutes; target appliance energy, log1p(Wh) (heavy-tailed: median 60, max 1080). 26 inputs: lights, T and RH in 9 rooms, outdoor weather, one random noise variable (a good layout should place it apart). Cleaning: the source **linearly interpolates the hourly weather to 10 minutes** (checked: zero deviation), so a row contains up to 50 minutes of the next reading; the loader holds each reading until the next instead (`freq="1h"` gives hourly rows). `rv2` is an exact copy of `rv1` and is dropped. Only 26 variables, so the layout benefit may be modest. |
| Boundary | **Electricity** (already in repo) | Series are mostly self-similar with no true exogenous structure, so expect little or no gain. Keep it as the honest negative case. |
| Boundary | **UCI Air Quality** (`load_air_quality`) | 9,357 hourly rows; target CO(GT) (or C6H6, NOx, NO2). Inputs: 5 metal-oxide sensors, T, RH, AH and the other reference analysers (`exog="sensors"`: sensors and weather only). Cleaning: `;`-separated with decimal commas, empty trailing columns and rows removed; `-200` → missing; rows put on a full hourly grid; columns missing on more than half of the first 70% of rows dropped (`NMHC(GT)`, ~90% missing), decided on training rows only. About 18% of CO(GT) is missing; those windows are skipped. Checked on the real file: the leakage check passes for every target, but same-hour inputs explain C6H6(GT) almost linearly (R² 0.985; CO 0.94, NOx 0.87, NO2 0.79), so prefer CO(GT) or NO2(GT) as the target. |
| Any | **Your own X / y pair** (`load_xy`, `DATASET = "xy"`) | Two CSVs, variables and target(s), e.g. `X_raw.csv` and `y_raw.csv` (found under `/kaggle/input`). Rows in time order, matched on a shared time column or by position. A `time`/`date` column or `year`/`month`/`day`/`hour` columns become the time axis; index columns are dropped; compass directions become sine and cosine; other text columns, constant columns and columns missing on more than half of the first 70% of rows are dropped. Every `y` column is a target unless `target=` picks some (several are predicted jointly). |

Dropped: Tennessee Eastman (needs real adaptation work: choosing a target, reframing as forecasting; not worth it for the Jan deadline).

---

## 7. Plan to the Jan 11 deadline (adjust around exams and thesis)

Deliverable: this repo + a 4-6 page technical note, then an arXiv version if the results are clean. A short complete note beats a long unfinished draft.

| By | Goal |
|---|---|
| ~Dec 20 | ~~Refactor encoder (train-only fits, causal derivatives, exogenous/endogenous split); `.ipynb` renames, seeds, `requirements.txt`.~~ Done in `src/`. Port notebooks; P0 go/no-go on synthetic + NREL. |
| ~Dec 27 | Appliances + Electricity runs; backbone 1 and 2; LightGBM, raw-token and graph baselines. |
| ~Jan 3 | History sweep, remaining ablations, layout figure. **Freeze experiments.** |
| Jan 4-8 | Write the note; clean the repo; README results table. |
| Jan 9-10 | Buffer. No new experiments. |

If P0 fails on the real data, write that up honestly (what regime it helped in, what regime it did not). A rigorous mixed result is still good evidence of research ability.

---

## 8. Related work to read and cite

Exact titles and years need checking when you collect them.

- **Tabular-to-image:** DeepInsight (Sharma 2019), REFINED (Bazgir 2020), IGTD (Zhu 2021), NCTD (2025). Critiques: Grinsztajn et al. (why trees still beat deep learning on tabular data), Borisov et al. (tabular deep learning survey).
- **Time series as images:** GAF / MTF (Wang & Oates), Barra et al. 2020, Semenoglou et al. 2022, Deep-Gap, ViTST, VisionTS.
- **Forecasting with exogenous variables:** N-BEATSx, TFT, TimeXer, DAG, ExoTST, ChronosX, Chronos-2, TabPFN-TS, ApolloPFN.
- **Spatiotemporal prediction:** ConvLSTM, PredRNN, SimVP.
- **Spatial awareness:** CoordConv; relative position bias / ALiBi.
- **Variable graphs:** MTGNN, StemGNN.
- **Evaluation hygiene:** Hewamalage et al. on forecast evaluation; recent discussion of benchmark saturation.

Gap statement for related work: existing image methods encode time, existing exogenous methods use tokens, and spatial layout of exogenous variables has not been tested.

---

## 9. Open questions for the next person

- Are exogenous variables known in advance over the forecast window (calendar, weather forecast) or only observed up to now? This changes which baselines apply and what horizons are defensible. Current plan: past-only.
- Does the NREL dataset include turbine coordinates?
- ~~Stay in TensorFlow or port to PyTorch?~~ PyTorch (OpenSTL and PredFormer are PyTorch). The encoder itself is NumPy and framework-neutral.
- Data licences: confirm that the Kaggle copies may be redistributed or point only to the originals.

## 10. Running

**Everything for one dataset:** `notebooks/kaggle_run_all.ipynb`. Choose `DATASET`, switch the tasks on or off in `RUN` (`tune`, `benchmark`, `history`, `ablation`) and run all. Every session stops before `MAX_HOURS`; add the saved output as an input to the next session and run again to continue. The task notebooks below do the same steps one at a time.

```python
from spatio_image_encoder.campaign import CampaignSettings, campaign_report, run_campaign

status = run_campaign(x, y, spec, split, "/kaggle/working/all_wind", tasks=("tune", "benchmark", "history", "ablation"),
                      settings=CampaignSettings(seeds=range(5)), max_hours=10.5)
print(status.summary())                     # done / incomplete per task
print(campaign_report("/kaggle/working/all_wind", horizons=(1, 6, 24)))
```

The order puts early results first:
1. Tuning. The other tasks wait for it, so that no run is spent on settings that are about to change.
2. Benchmark seed 0.
3. The benchmark seeds that the history sweep shares.
4. The history sweep.
5. The ablations.
6. The remaining benchmark seeds.

Results go to `default/` or `tuned/`, so runs on default and tuned settings never mix.

**Tune once, reuse elsewhere:** `CampaignSettings(tuned_from="<campaign folder>")`, or `TUNED_FROM = "all_xy"` in the notebook. This copies another dataset's tuned settings instead of tuning: no trials run. The layout is still fitted to the new dataset, which trains no model and takes minutes. The image models take the new dataset's grid size; every other setting, the baselines' included, is copied. The report marks the settings as copied.

**Two GPUs** (Kaggle "GPU T4 x2"): `run_campaign(..., workers="auto")`, which is the notebook's default `WORKERS`, starts one process per GPU on the same folder. They split the work instead of splitting each batch: the models are small, so splitting a batch across two GPUs gains little.
- Each Optuna trial, benchmark run, history run, ablation run and best-trial re-run is claimed before it starts, so none runs twice. The claim of a process that has died is free again.
- Two workers stop together at a study's trial budget.
- The other backbones' studies wait for the SimVP study, whose encoder settings they reuse. The baseline studies run in the meantime.
- The best-trial re-runs are saved one by one, in `tuning/reruns/`, so they resume after a stop.
- The logs are prefixed `[gpu0]` / `[gpu1]`. They are also written to `workers/gpu<i>.log`.

**GPU memory:** a training batch that does not fit is split into smaller pieces, and their gradients are added up. The model is trained on the same batch with the same result, only slower. Prediction halves its batch instead.
- A trial that still fails (out of memory or otherwise) is tried again with new parameters. Failures beyond a study's budget count towards it, so a model that always fails still stops.
- If the saved tuning results lack a model because all its trials failed, the next session tunes that model.
- Any runs that model made with untuned defaults move to `results_replaced.csv`, and are run again.

Install (Python 3.10+):

```bash
pip install -e ".[dev]"          # add ,umap and/or ,torch as needed
```

Run the tests:

```bash
pytest
```

Minimal use:

```python
from spatio_image_encoder import (
    ChronologicalSplit, EncoderConfig, LayoutConfig, SpatialTimeSeriesEncoder,
    WindowSpec, make_clustered_exogenous, prepare_data, seed_everything,
)

seed_everything(0)
data = make_clustered_exogenous(seed=0)                     # or make_moving_front(), or your own (T, N) array and (T,) target
encoder = SpatialTimeSeriesEncoder(EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation")))
spec = WindowSpec(seq_len=12, horizons=(1, 6, 24))
split = ChronologicalSplit.from_ratios(len(data.y), train=0.7, val=0.15)

prepared = prepare_data(data.x, data.y, encoder, spec, split)
sample = prepared.windows["train"][0]
sample["frames"].shape    # (seq_len, channels, H, W)
sample["y_hist"].shape    # target history, a separate input
prepared.encoder.static_channels().shape   # (mask, coord_x, coord_y)

shuffled = prepared.encoder.with_shuffled_layout(seed=1)    # P0 control: same pixels, random placement
prepared.encoder.layout_quality(data.x[: split.train_end])  # trustworthiness, neighbour recall, spacing, ...
```

To choose grid size, perplexity and splat size from training data instead of the defaults:

```python
from spatio_image_encoder import tune_layout

tuning = tune_layout(data.x[: split.train_end], EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation")))
print(tuning.summary())                                     # every candidate, the chosen one marked
encoder = SpatialTimeSeriesEncoder(tuning.config)
```

Baselines on the same windows (`pip install -e ".[benchmarks]"` for torch and LightGBM):

```python
from spatio_image_encoder.benchmarks import default_baselines, evaluate, make_benchmark_data, results_table, run_benchmark

data = make_benchmark_data(prepared)                      # same anchors as prepared.windows
rows = run_benchmark(default_baselines(), data, seeds=range(5))
print(results_table(rows, part="test", scale="scaled"))
rows += [dict(model="image", seed=0, uses_exog=True, **r) for r in evaluate(image_pred, data, "test")]
```

`image_pred` is your image model's scaled predictions on `prepared.windows["test"]`, shape (windows, horizons, targets), in window order.

The image backbones, trained with the same loop and settings as the neural baselines, plus the shuffled-layout control:

```python
from spatio_image_encoder.benchmarks.nn import TrainConfig
from spatio_image_encoder.models import default_image_models, run_layout_control

models = default_image_models(TrainConfig(epochs=100, patience=10), include_tau=False)
rows = run_layout_control(models, prepared, data_x, seeds=range(5))  # similarity and shuffled layouts; "+shuffled" rows are the control
# or, similarity layout only: rows = run_benchmark(models, data, seeds=range(5))
print(results_table(rows, part="test", scale="scaled", horizon=6))
```

`data_x` is the raw exogenous matrix that `prepared` was built from (`run_layout_control` re-encodes it with a shuffled layout and keeps every window). On Kaggle use `notebooks/kaggle_image_models.ipynb`.

### Real-data benchmark

`notebooks/kaggle_benchmark.ipynb` (or the command line below) trains every baseline, every seed of ConvLSTM, SimVP and PredFormer, and the shuffled-layout control on one real dataset (`DATASET = "wind"`, `"appliances"` or `"air_quality"`), and prints per-horizon tables and the paired layout-control table. Each run is appended to `results.csv` when it finishes, so a session that hits Kaggle's limit resumes where it stopped (`max_hours` stops before a run that would not finish); `experiment.json` records the data hash, split, windows and encoder, and a mismatch is refused rather than mixed in.

```python
from spatio_image_encoder.datasets import load_wind
from spatio_image_encoder.experiment import default_jobs, layout_control_table, run_experiment
from spatio_image_encoder.tuning import TuningProblem

wind = load_wind()                                          # finds the CSV under /kaggle/input
problem = TuningProblem(wind.x, wind.y, spec, split, encoder_config, check_leakage=wind.check_leakage)
rows = run_experiment(problem, "/kaggle/working/wind_speed", default_jobs(TrainConfig()), seeds=range(5), max_hours=11)
print(layout_control_table(rows))                           # similarity vs shuffled, paired by seed
```

```bash
python -m spatio_image_encoder.experiment --dataset wind --out /kaggle/working/wind_speed --seeds 5 --max-hours 11
```

Use `--dataset appliances` (`--freq 1h` for hourly) or `--dataset air_quality` (`--target NO2(GT)`, `--exog sensors`) for the UCI sets, and `load_dataset(name)` in Python. Pass `--selections selections.json` (or `default_jobs(..., selections=...)`) to use the tuned configurations. All other notebooks also take these three `DATASET` names.

### History-length sweep

`spatio_image_encoder.history` trains every job on the most recent 100%, 30%, 10% and 3% of the training period, with the same validation and test windows (checked). Scalers, the layout, the static channels and the models are all fitted on the shortened history only. Errors are reported on the full-history target z-score (`scale="reference"`): each run's own `scaled` scale is fitted on its own training rows, so it is not comparable across fractions. The leakage check runs once, on the full history, because a few hundred rows can be fitted almost exactly by chance.

The 100% point is an ordinary benchmark run: pass the benchmark's folder as `full_dir` (or `--full-dir`) to reuse it. Runs go seed by seed across fractions and resume like the benchmark.

```bash
python -m spatio_image_encoder.experiment --dataset wind --out /kaggle/working/history_wind --seeds 3 --history 1,0.3,0.1,0.03 --full-dir /kaggle/working/wind_speed --max-hours 11
```

```python
from spatio_image_encoder.history import history_sweep, history_table, layout_gap_by_history
from spatio_image_encoder.plots import plot_history

rows = history_sweep(problem, out, default_jobs(TrainConfig()), seeds=range(3), full_dir=benchmark_out)
print(history_table(rows))            # MSE per fraction, and shortest / full
print(layout_gap_by_history(rows))    # shuffled - similarity per fraction: does the layout help more with less data?
plot_history(rows, ["simvp", "simvp+shuffled", "lightgbm", "itransformer", "seasonal_naive"])
```

### Cost

Every run records `fit_seconds`, `epochs` trained, `predict_seconds` and `n_windows` per part, `peak_gpu_mb` (peak allocated during fit and predict, data on the device included) and `device`. `cost_table(rows)` puts test MSE next to parameters, minutes per run, seconds per epoch, milliseconds per 1,000 predicted windows and peak GPU memory. `plot_cost(rows)` draws MSE against training time. The benchmark notebook and the command line print both. A `results.csv` written before these columns existed still resumes: new rows keep its columns, and the cost columns show `-`.

### Ablations

`spatio_image_encoder.ablation` changes one element of the reference encoder at a time. The backbone, training, windows and seeds stay fixed, so the paired difference against `full` is that element's effect. Ablations that equal the reference are left out, and so are ablations that do not fit on the grid; `ablation_plan(...).summary()` lists both.

| Group | Ablations | Tests |
|---|---|---|
| `layout` | `shuffled`, `random`, `grid`, `pca`, `tsne`, `umap` (if installed) | similarity placement; `shuffled` keeps the same pixels; `grid` is the plain "reshape the vector" image |
| `size` | `point`, `disk-uniform`, `disk-volatility`, `disk-cross_correlation`, `disk-fft`, `gaussian-0.5`, `gaussian-1.0` | how large each variable is drawn, and whether sizing by a property helps |
| `channels` | `value`, `value+velocity`, `value+velocity+acceleration` | the causal derivative channels |
| `static` | `none`, `mask`, `default` (mask + coordinates), `all` (+ variance, target correlation) | the static channels |
| `exog` | `off` | the exogenous variables at all: blank frames, so the model forecasts from the target history only (the history branch of the forecast head is unchanged) |

With the default reference (t-SNE, points, three dynamic channels, mask and coordinates), 17 configurations run (18 if `umap-learn` is installed). With SimVP and 3 seeds that is 51 runs. `--ablation layout,exog` runs only the two most important groups (6 configurations, 18 runs).

```bash
python -m spatio_image_encoder.experiment --dataset wind --out /kaggle/working/ablation_wind --seeds 3 --ablation all --backbones simvp --max-hours 11
```

```python
from spatio_image_encoder.ablation import ablation_jobs, ablation_plan, ablation_table

plan = ablation_plan(encoder_config, problem.n_exog)               # or groups=("layout", "exog"), names=[...]
rows = run_experiment(problem, out, ablation_jobs(plan, ("simvp",), TrainConfig()), seeds=range(3))
print(ablation_table(rows, "simvp"))                               # Δ vs full > 0: the element was helping
```

Labels are `<backbone>@<ablation>` (for example `simvp@layout:grid`). Pass tuned backbone settings with `ablation_jobs(..., model_params={"simvp": selection.params})` or `--selections`; their `enc.*` entries are ignored, so every ablation starts from the same encoder. Results go to a separate folder from the benchmark.

### Tuning

`spatio_image_encoder.tuning` (`pip install -e ".[tuning]"`) runs the same search for every model on the validation windows; only the final step reads test. On Kaggle use `notebooks/kaggle_tuning.ipynb`, which runs these stages in order and resumes across sessions from `tuning.db`.

1. **Layout, no model.** `tune_layout` picks perplexity and grid size from training rows; `candidate_resolutions` keeps the 2 smallest near-best grids.
2. **Search.** `tune(name, problem, n_trials)`: Optuna TPE on validation MSE (scaled, mean over horizons), at most 30 epochs per trial, Hyperband stopping poor trials after 3–9 epochs. Image models also search grid size, channel set and splat, but only the cheapest one (SimVP) does; the others get `fixed=encoder_params(...)`.
3. **Choose.** `rerun_top` re-runs the top trials with a few seeds; the best mean wins, and ties within one seed-std go to the smaller model.
4. **Final.** `run_final` trains each choice with more seeds and the full budget (100 epochs, patience 10) and scores test, once.

The shuffled-layout control must not reuse the similarity layout's winner, which would favour the similarity layout. Cheapest fair option: `rerun_top(study, problem, layout="shuffled")` lets it pick the best of the same top trials on its own frames. Stricter: its own search, `tune(..., layout="shuffled")`. `itransformer_id` and `tau` reuse their parent's choice (`reuse`); say so in the paper.

```python
from spatio_image_encoder.tuning import TuningProblem, candidate_resolutions, encoder_params, rerun_top, run_final, top_trials, tune

problem = TuningProblem(data_x, data_y, spec, split, layout_tuning.config, resolutions=candidate_resolutions(layout_tuning))
simvp = tune("simvp", problem, n_trials=40, storage="sqlite:///tuning.db")
fixed = encoder_params(top_trials(simvp, 1)[0].params)
convlstm = tune("convlstm", problem, n_trials=20, fixed=fixed, storage="sqlite:///tuning.db")
selections = [rerun_top(s, problem, k=2, seeds=(0, 1)) for s in (simvp, convlstm)]
selections += [rerun_top(s, problem, k=2, seeds=(0, 1), layout="shuffled") for s in (simvp, convlstm)]
rows = run_final(selections, problem, seeds=range(5))       # reads test: once
```

**Keeping GPU time down.** All neural models train in float16 mixed precision on CUDA (`TrainConfig(precision="auto")`; `"bf16"` on Ampere or newer, `"fp32"` to turn it off), with fused attention kernels, cuDNN autotuning and the data kept on the GPU. That speeds up the convolutional models most on a T4; a P100 has no tensor cores and gains less. The number of training runs matters more than the speed of each one:

| Plan | Image-model search trials |
|---|---|
| Naive: every model and the shuffled control searched separately, 40 trials each | 320 (4 backbones x 40 trials x 2 layouts), each a full 30-epoch run |
| Default notebook plan (below) | ~85 image trials, about a third of a trial each after pruning |

- Search the encoder settings once (SimVP) and fix them for ConvLSTM and PredFormer.
- Shuffled control by re-running the top trials (`SHUFFLED = "rerun"`), not a second search.
- Re-run the top 2 with 2 seeds; 3 final seeds, 5 only for the headline table.
- Small spaces get small budgets: ridge 3 trials (its penalty is chosen inside `fit`), PatchTST 15 (target only).
- Controls are not tuned (`itransformer_id`, `tau`), and seasonal naive has nothing to tune.
- Tune on one dataset (the real one) and reuse its choices on the synthetic sets, saying so in the paper.
- Drop to one candidate grid size (`candidate_resolutions(..., k=1)`) to remove a search dimension.

For your own PyTorch loop (`pip install -e ".[torch]"`): `from spatio_image_encoder.torch_data import TorchFrameWindows`, then wrap a part with `TorchFrameWindows(prepared.windows["train"])`.

The benchmark notebooks ran on Kaggle with a GPU and `pip install pyDeepInsight grad-cam torchcam pacmap`; they predate the package and are kept until ported.
