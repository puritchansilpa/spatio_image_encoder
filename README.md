# spatio_image_encoder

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

| File | What it is |
|---|---|
| `encoder_template` | Clean reusable code (Jupyter JSON, no extension). `SpatialTimeSeriesEncoder` (layout + SG channels + size strategies), `EndToEndVideoPipeline` (chronological split, encoder fitted on train only, builds `tf.data` videos), `build_video_cnn_tcn` (TimeDistributed CNN + TCN, from scratch), `prepare_for_finetuning`. TensorFlow/Keras. |
| `NREL Wind Power Benchmark` | Notebook. 200 turbines + masts, target = total farm power, horizon 6. ResNet50 (ImageNet) per frame + temporal CNN / transformer / attention heads. |
| `ElectricityL Benchmark` | Notebook. Electricity series + 1 lag, 96-step-ahead multi-target, ResNet50 regressor, one PatchTST-style metric cell. |

Code runs on Kaggle GPUs. Datasets are private Kaggle datasets (`puritchansilpa/...`). Add the original sources and licences in section 6 before making the repo public.

### Known problems (fix before any number is reported)

1. **Leakage in both benchmark notebooks.** `MinMaxScaler`, the DeepInsight layout (`it.fit(X_scaled)`), the per-channel scalers and the target scaler are all fitted on the **full** dataset before the chronological split. `encoder_template` does this correctly (split first, fit on train only). Port the notebooks onto the template and re-run everything. Existing numbers are not valid evidence.
2. **No exogenous/endogenous split.** In both notebooks the target is built from columns that are also in the image (Electricity predicts the series themselves; NREL predicts the sum of `Power` columns that are image inputs). The central claim ("exogenous variables help") cannot be tested until the target's own history is a separate input and the exogenous variables are the image.
3. **No baselines.** There is no LightGBM, linear, or raw-variable-token model on the same split. The only saved NREL result is weak (scaled MAE 0.175, RMSE 40.3 MW, R² 0.054 in the last saved output) and nothing to compare it against.
4. **Pretrained ResNet50 is a confound.** The benchmarks use ImageNet weights, the template uses a from-scratch CNN. Any gain could come from pretraining rather than layout. Ablate it.
5. **Derivative causality.** The notebooks use a shifted (causal) Savitzky-Golay. Verify the template's `savgol_filter` path is also causal, otherwise velocity/acceleration leak the future.
6. **Housekeeping.** Notebooks have no `.ipynb` extension (GitHub will not render them); leftover mock-data cells ("8600 rows, 406 columns"); duplicate `kpca_gamma` key and `kcpa_random_state` typo in the template config; no seeds set globally; no requirements file.

---

## 3. Replacing CNN-TCN

CNN-TCN is two generic pieces glued together and adds nothing to the contribution. Replace it with backbones that (a) model space and time jointly and (b) **know where variables are**. Plain convolutions are translation-equivariant, so a filter cannot tell *which* variable it is looking at.

### Input spec (change from current 224x224 RGB)

Per timestep, a small grid (start 32x32 or 64x64; 224x224 mostly wastes capacity on an image with a few hundred isolated blobs):

- channel 0: value
- channel 1: velocity (causal)
- channel 2: acceleration (causal)
- channel 3: occupancy mask (which pixels hold a variable)
- channels 4-5: CoordConv x, y
- optional: Gaussian splat of each variable instead of a single pixel (ablate)

The target's own recent history goes in as a **separate vector branch** and is given to every model, baselines included, so that "exogenous on/off" is a clean ablation.

### Backbones to implement (in this order)

1. **ConvLSTM + CoordConv (default).** Keras has `ConvLSTM2D` built in, so this is a small change. Global pool, then MLP head to the horizon.
2. **SimVP-style** (conv encoder, translator, decoder/pooled head; no recurrence). Larger receptive field, so distant variables in the layout can interact. No TF reference implementation exists, so write a small one, or port the project to PyTorch (probably worth it if a third backbone is wanted).
3. **Optional: small ViT with distance-biased attention** (2D relative-position bias or ALiBi-style bias from pixel distance). Makes spacing explicit.

Skip PredRNN: it is built for long, complex video and is not worth the tuning cost at short history.

**Rules:** match parameter counts and tuning budget across your models and baselines; report mean and std over at least 5 seeds; keep the same backbone for every layout ablation. The main evidence is that the layout benefit appears on two or three very different backbones.

---

## 4. Experiments, in priority order

Everything below is run on every dataset unless noted. "Layout" = DeepInsight (t-SNE/UMAP).

**P0, go/no-go (do first, before building anything else)**
- Layout vs **shuffled layout** (same pixels, variables placed randomly) on the synthetic set and one real set. If the layout does not beat shuffled, stop and rethink. This is the single most important result in the project.

**P1, main table**
- Layout vs raw variable tokens with learned identity embeddings (same backbone family, no image).
- Layout vs graph model over a variable-similarity graph (MTGNN-style or a simple GNN). Same neighbourhood information without pixels; if it matches the image, the image adds nothing unique.
- Exogenous variables on vs off (endogenous history only).
- Baselines: seasonal naive, ridge/ARIMAX with lags, **LightGBM on lag features** (most likely to win, so it must be included), TimeXer or a patch transformer with covariates.

**P2, history-length sweep (this is what makes "short history" a result)**
- Train on 100%, 30%, 10%, 3% of history. Plot each model's error against history length. The expected story is that the layout's benefit grows as history shrinks, or it does not, and the plot says which.

**P3, ablations**
- Layout method: DeepInsight (t-SNE, UMAP, PaCMAP), PCA, correlation-based, random.
- Differential channels on/off; single pixel vs Gaussian splat.
- Grid resolution and collision rate (the notebooks already have `analyze_overlap`).
- Pretrained vs from-scratch CNN.
- Layout refit schedule (static vs refit on a rolling window) to test drift.
- Optional extension: layout built from lagged relationships to the target (cross-correlation or Granger-style) instead of plain feature similarity.

**P4, analysis for the paper**
- One figure of the learned layout against real geography (turbine coordinates, if available) or sensor grouping. Which variables ended up adjacent, and does it match the domain?

**Protocol (non-negotiable)**
- Chronological split, then fit scaler, layout and size strategy on train only. Rolling-origin evaluation where possible.
- Past-only exogenous inputs at first (no future covariates). State this plainly.
- Horizon short to medium for the sampling rate; avoid claims at long horizons.
- Report MSE and MAE on a clearly stated scale, plus the shuffled-layout and baseline numbers in the same table.

---

## 5. Baselines (checklist)

- [ ] Seasonal naive
- [ ] Ridge / ARIMAX with lags
- [ ] LightGBM on lag features
- [ ] Raw-token transformer with identity embeddings
- [ ] Graph model over similarity graph
- [ ] TimeXer or PatchTST with covariates
- [ ] Optional context only: zero-shot foundation model with covariates (Chronos-2 or TabPFN-TS). Frame it as context, not a head-to-head claim.

---

## 6. Datasets

Aim for 3 to 4. A negative result on a boundary dataset makes the paper more credible. Verify variable counts, licences and splits at the source before committing.

| Role | Dataset | Notes |
|---|---|---|
| Controlled | **Synthetic** (to build) | Exogenous variables generated from latent clusters; the target depends on known clusters. Shows whether the layout helps when it should and whether it recovers the true structure. Cheap, fast, run first. |
| Real, spatial | **NREL wind** (already in repo) | 200 turbines + masts. Check whether turbine coordinates are in the data; if yes, this gives the layout-vs-geography figure. Needs the endogenous/exogenous split in section 2. SDWPF (KDD Cup 2022) is an alternative if coordinates are missing. |
| Real, sensors | **UCI Appliances energy** | Indoor room sensors plus weather, small and quick. Only ~27 variables, so the layout benefit may be modest; check with a cheap run first. |
| Boundary | **Electricity** (already in repo) | Series are mostly self-similar with no true exogenous structure, so expect little or no gain. Keep it as the honest negative case. UCI Air Quality is a second boundary option. |

Dropped: Tennessee Eastman (needs real adaptation work: choosing a target, reframing as forecasting; not worth it for the Jan deadline).

---

## 7. Plan to the Jan 11 deadline (adjust around exams and thesis)

Deliverable: this repo + a 4-6 page technical note, then an arXiv version if the results are clean. A short complete note beats a long unfinished draft.

| By | Goal |
|---|---|
| ~Dec 20 | Refactor onto the template (train-only fits, causal derivatives, exogenous/endogenous split); `.ipynb` renames, seeds, `requirements.txt`. P0 go/no-go on synthetic + NREL. |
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
- Stay in TensorFlow or port to PyTorch? PyTorch is easier for SimVP and attention-bias variants.
- Data licences: confirm that the Kaggle copies may be redistributed or point only to the originals.

## 10. Running

Kaggle notebook with GPU. Notebooks currently `pip install pyDeepInsight grad-cam torchcam pacmap`; `umap-learn` is optional. Pin versions and add a `requirements.txt` as part of the Dec 20 refactor.
