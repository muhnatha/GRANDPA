# GRANDPA

**Restoring Language Grounding in Vision-Language-Action Models via Weight Merging with Pre-trained VLMs**

Code for my undergraduate thesis. Fine-tuned VLA models often ignore the instruction and follow visual
shortcuts instead (*instruction blindness*). GRANDPA linearly interpolates the **language backbone** of a
fine-tuned VLA (π0 / π0.5) back toward its pre-trained VLM (PaliGemma). The interpolation happens after
training and adds **zero inference overhead**: no retraining, no new data, no extra modules.

```
θ_merged = (1 − α) · θ_VLM + α · θ_VLA        (per component)
```

| Component | Coefficient | Main setting |
|---|---|---|
| Language backbone (Gemma, `PaliGemma/llm`) | `α_l` | 0.80 – 1.00 (swept) |
| Vision encoder (SigLIP, `PaliGemma/img`) | `α_v` | 1.00 (kept from the VLA; ablated) |
| Action expert + action/state/time projections | `α_a` | 1.00 (the VLM has none) |

`α = 1` is the original fine-tuned VLA; `α = 0` is the PaliGemma weight.

## Repository layout

```
scr/
  model_merging.py        merge engine + CLI (loads once, writes one openpi checkpoint per α)
  check_model.py          checks every parameter falls in exactly one merge group
  test_merge_local.py     end-to-end CPU test of the merge on a tiny dummy model
  loss_basin.py           offline loss L(α) along the interpolation path (GPU)
  analyze_basin.py        loss barrier, clustered SEs and figures from loss_basin.py output
  langgap_manifest.py     builds the 99-task LangGap list (40 original + 59 extended)
  closed_loop_eval.py     sharded, resumable LIBERO/LangGap rollouts against an openpi server
  closed_loop_progress.py live progress / ETA for a closed-loop run
  colab_merge.sh          Colab CPU runner: merge every α and copy the tars to Drive
  colab_basin.sh          Colab GPU runner for the loss basin
  colab_closed_loop.sh    closed-loop runner (Colab or any Linux GPU box)
  hpc_closed_loop.sbatch  Slurm job: two runners in parallel, one per GPU
notebooks/                analysis of the closed-loop results (thesis tables)
openpi/                   Physical Intelligence's openpi as a submodule (models, policy server, LIBERO client)
```

## Setup

The scripts import `openpi`, so set it up first, following [openpi's README](https://github.com/Physical-Intelligence/openpi):

```bash
git clone --recurse-submodules https://github.com/muhnatha/GRANDPA.git
cd GRANDPA/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && cd ..
```

To run only the merge and its test on CPU (macOS or a Colab CPU runtime) without openpi's CUDA stack,
install `requirements-merge.txt` and then `pip install --no-deps -e openpi` (see the comments in that file).

Checkpoints:
- **VLA:** `gs://openpi-assets/checkpoints/pi0_libero` and `.../pi05_libero` (public, downloaded automatically)
- **VLM:** `paligemma-3b-pt-224.npz` from the gated Hugging Face repo `google/paligemma-3b-pt-224-jax` (needs an HF token)

## Usage

**1. Merge.** This runs on CPU; I used a Colab High-RAM runtime (`scr/colab_merge.sh`). Checkpoints are loaded once and every α is saved as an openpi checkpoint:

```bash
openpi/.venv/bin/python scr/model_merging.py \
  --config-name pi05_libero \
  --vla-checkpoint gs://openpi-assets/checkpoints/pi05_libero \
  --vlm-checkpoint paligemma-3b-pt-224.npz \
  --alpha-l 1.0 0.95 0.9 0.8 0.0 \
  --alpha-v 1.0 \
  --out-root merged/ --tar
```

Sanity-check the merge engine on CPU with a dummy-size Gemma (fits a 16 GB laptop):

```bash
python scr/test_merge_local.py
```

**2. Offline loss basin** (GPU):

```bash
openpi/.venv/bin/python scr/loss_basin.py --config-name pi05_libero --merged-dir merged/ --out-dir results/basin
python scr/analyze_basin.py results/basin --out-dir results/loss_basin
```

**3. Closed-loop evaluation on LangGap.** `colab_closed_loop.sh` installs the LIBERO client venv, clones
[LangGap](https://github.com/YC11Hou/langgap) at a pinned commit, starts one policy server per checkpoint, and runs N clients:

```bash
CKPTS="pi05_libero:1.00 pi05_libero:0.80" BENCHMARK=langgap MERGED=merged OUT=results/closed_loop \
  OPENPI=$PWD/openpi GRANDPA=$PWD bash scr/colab_closed_loop.sh
```

On Slurm, use `sbatch scr/hpc_closed_loop.sbatch`. Every stage can resume after a crash: rerun the same command.

## Results

Setup: π0 and π0.5 (openpi LIBERO checkpoints) merged with PaliGemma-3B pt-224. Closed-loop evaluation
ran on **LangGap**, with 50 episodes per task (4,950 per configuration) and paired initial states:
- **LangGap-Original:** 40 LIBERO tasks (in-distribution).
- **LangGap-Extended:** 59 tasks with the same scenes and a changed instruction (out-of-distribution).

### 1. No loss barrier: VLM and VLA are linearly mode-connected

`L(α)` is the masked flow-matching loss on 1,024 LIBERO frames with fixed noise. Along the whole path the loss stays
*below* the straight line between the endpoints, so the barrier is **B = 0** for both models.

| α_l | π0 L(α) | π0 gap to line | π0.5 L(α) | π0.5 gap to line |
|---:|---:|---:|---:|---:|
| 0.00 | 1.8588 | 0 | 0.6875 | 0 |
| 0.50 | 0.1966 | −0.7610 | 0.1018 | −0.2498 |
| 0.80 | 0.0706 | −0.3464 | 0.0171 | −0.1329 |
| 0.90 | 0.0597 | −0.1770 | 0.0155 | −0.0673 |
| 0.95 | 0.0574 | −0.0893 | 0.0154 | −0.0337 |
| 1.00 | 0.0565 | 0 | 0.0156 | 0 |

![Loss along the interpolation path](docs/figures/fig_loss_curve.png)

The flat region near α = 1 sets the closed-loop candidates: α_l ∈ {0.8, 0.9, 0.95} for π0.5 and {0.9, 0.95} for π0.

### 2. Language-only merging: task success rate (TSR, %)

| Model | α_l | LangGap-Original (ID) | LangGap-Extended (OOD) | All 99 tasks |
|---|---:|---:|---:|---:|
| π0 | 1.00 (baseline) | **92.65** | 16.47 | **47.25** |
| π0 | 0.95 | 91.05 | **16.78** | 46.79 |
| π0 | 0.90 | 90.10 | 15.63 | 45.72 |
| π0.5 | 1.00 (baseline) | 95.15 | 22.44 | 51.82 |
| π0.5 | 0.95 | 95.60 | 23.46 | 52.61 |
| π0.5 | 0.90 | 95.75 | 23.90 | 52.93 |
| π0.5 | **0.80** | **96.20** | **25.69** | **54.18** |

α_l = 0 (pure PaliGemma language model) fails every episode for both models.

![TSR vs alpha](docs/figures/fig_tsr_alpha.png)

Paired changes against the baseline (n₀₁ = fail → success, n₁₀ = success → fail):

| Set | Model | α_l | ΔTSR (pp) | n₀₁ / n₁₀ | Tasks up / down |
|---|---|---:|---:|---:|---:|
| Extended | π0.5 | 0.95 | +1.02 | 90 / 60 | 12 / 6 |
| Extended | π0.5 | 0.90 | +1.46 | 107 / 64 | 14 / 4 |
| Extended | π0.5 | 0.80 | **+3.25** | **155 / 59** | **22 / 3** |
| Original | π0.5 | 0.80 | +1.05 | 57 / 36 | 17 / 7 |
| Extended | π0 | 0.95 | +0.31 | 77 / 68 | 10 / 7 |
| Original | π0 | 0.90 | −2.55 | 84 / 135 | 7 / 25 |

On π0.5, the OOD gain grows steadily as α_l decreases, and ID performance does not drop. Most of the gain comes
from **Change Object Category** tasks (29.68 → 34.53%). **Change Target** tasks stay at about 4%.

![TSR per perturbation dimension](docs/figures/fig_tsr_dim.png)

**Example:** *"Pick the cream cheese and place it in the basket"*, episode 25 of π0.5, with the same initial state in both rows.
The baseline (top) picks the alphabet soup from the original training task. The merged model with α_l = 0.8 (bottom) picks the cream cheese.

| | Reach | Grasp | Carry | Release |
|---|---|---|---|---|
| α_l = 1.00 (fail) | ![](docs/figures/al100_050.png) | ![](docs/figures/al100_101.png) | ![](docs/figures/al100_126.png) | ![](docs/figures/al100_177.png) |
| α_l = 0.80 (success) | ![](docs/figures/al080_045.png) | ![](docs/figures/al080_090.png) | ![](docs/figures/al080_135.png) | ![](docs/figures/al080_165.png) |

### 3. Ablation: merging the vision encoder instead

| Model | Configuration | ΔTSR Original (pp) | ΔTSR Extended (pp) |
|---|---|---:|---:|
| π0 | language, α_l = 0.95 | −1.60 | +0.31 |
| π0 | vision, α_v = 0.8 | −14.60 | +0.10 |
| π0.5 | language, α_l = 0.8 | **+1.05** | **+3.25** |
| π0.5 | vision, α_v = 0.5 | −8.60 | +3.15 |

Both models are much more sensitive to the vision encoder: TSR falls below 2% at α_v ≤ 0.2.
On π0.5, vision merging reaches a similar OOD gain but loses 8.6 pp in-distribution. The gain from language-only merging is
therefore specific to the language component.

### Takeaways

- **Language-only merging partially restores instruction following on π0.5.** OOD success rises by +3.25 pp (+14.5% relative) at α_l = 0.8, mostly because the model picks the object named in the instruction more often. It has no consistent effect on π0.
- **On π0.5, the gain does not cost task performance.** In-distribution success even rises slightly. On π0, it drops by up to 2.55 pp.
- **The VLM and the fine-tuned VLA sit in the same loss basin.** Interpolating between them has no loss barrier (B = 0) for either model. However, a zero barrier alone does not predict a closed-loop benefit.
- **Merging the vision encoder is not a better route.** It hurts in-distribution performance, especially on long-horizon LIBERO-10, so the benefit is specific to the language backbone.

Limitations: the experiments cover two models from one family with the same base VLM, in simulation only. Since the
best π0.5 setting is at the lowest α_l tested (0.8), larger gains may exist below 0.8.

## Acknowledgements

Built on [openpi](https://github.com/Physical-Intelligence/openpi) (π0 / π0.5, Apache-2.0),
[PaliGemma](https://huggingface.co/google/paligemma-3b-pt-224-jax), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
and [LangGap](https://github.com/YC11Hou/langgap).
