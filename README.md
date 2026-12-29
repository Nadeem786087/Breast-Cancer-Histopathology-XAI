# Breast histopathology · attention and Grad-CAM

![Python](https://img.shields.io/badge/Python-3.12-176585) ![Framework](https://img.shields.io/badge/PyTorch-2.16.0-176585) ![License](https://img.shields.io/badge/license-unspecified-526575) [![Checks](https://github.com/Nadeem786087/Breast-Cancer-Histopathology-XAI/actions/workflows/checks.yml/badge.svg)](https://github.com/Nadeem786087/Breast-Cancer-Histopathology-XAI/actions/workflows/checks.yml) [![Explorer](https://img.shields.io/badge/Streamlit-run_locally-087A73)](#run-locally)

**Does spatial attention change the ranking and calibration of case scores?** This small BreaKHis benchmark compares attention pooling with uniform pooling and checks whether Grad-CAM rankings affect the score under masking. The explorer shows aggregate results only. It accepts no patient images.

```mermaid
flowchart TD
 A[Verified 40x images] --> B[Five grouped folds]
 B --> C[Three convolutional blocks]
 C --> D[Spatial attention]
 C --> E[Uniform pooling]
 D --> F[Case means and calibration]
 E --> F
 D --> G[Grad-CAM versus random masking]
```

## Dataset and validation

Source: [BreaKHis, Spanhol et al., IEEE TBME 2016](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/), via a [pinned file mirror](https://github.com/Shubham2503/breakHis_dataset/tree/15fa25a9a2da99c9065e8844630667be36c3d11b). Observe the original non-commercial research conditions. The repository provides a [manifest](configs/images.json) and aggregate outputs. Images are fetched separately.

Up to four 40× images per group were sampled with seed 42. One repeated pixel array with two subtype names was removed within the same group. The final subset contains **276 images from 70 case groups** (54 malignant, 16 benign). Grouping uses the year and numeric case stem, collapsing letter suffixes conservatively. These are proxies for patient identity. No independent patient crosswalk was available.

Each of five stratified folds holds out 14 groups. Test image counts are 56, 56, 52, 56 and 56. Models start from scratch per fold with matching initial encoder weights, a fixed ten epochs of Adam, 96 × 96 RGB images and scaling by 255. No early stopping or tuning uses held-out cases. Predictions are averaged within case before pooling out-of-fold scores.

## Verified pooling ablation

| Pooling | Case ROC AUC | 95% interval | Brier | Five-bin ECE |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 0.619 | 0.457–0.777 | 0.208 | 0.163 |
| Spatial attention | 0.704 | 0.539–0.860 | 0.175 | 0.142 |

Intervals resample fixed case predictions within label 2,000 times. The numerical gap does not establish superiority. ECE weights the absolute gap between mean score and observed fraction in each nonempty equal-width bin by its case count. The attention model assigned a mean score of 0.306 to a bin where five of seven cases were positive.

## Explanation audit

The attention model uses a learned spatial softmax. Grad-CAM independently targets the positive-class logit. Rank 144 patches on a 12 × 12 grid and swap them with the per-image mean colour at 0%, 25%, 50%, 75% and 100%. Scores are averaged over held-out images and integrated by the trapezoid rule. One flat map was retained with deterministic tie ordering.

| Ordering | Deletion area ↓ | Insertion area ↑ |
| --- | ---: | ---: |
| Grad-CAM | 0.766 | 0.789 |
| Seeded random | 0.773 | 0.774 |

The fully masked input averaged 0.864 versus 0.713 for the original images. That reversal suggests a masking artefact. Small differences over a single random ranking do not establish lesion localisation or reliable explanations. Timing covers model fitting and diagnostics after image preparation.
## Run locally

Use CPython 3.12 on Linux x86-64. Start in a new environment. The explorer reads committed artefacts and can run before the benchmark. Run the last two commands separately.

```bash
git clone https://github.com/Nadeem786087/Breast-Cancer-Histopathology-XAI.git
cd Breast-Cancer-Histopathology-XAI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest tests -q
python run.py
python -m streamlit run app.py
```

The CLI downloads and verifies 276 PNGs. Set IMAGE_CACHE to a writable directory. The aggregate explorer requires no image download. No trained clinical checkpoint is distributed.

The recorded CPU run took 190.8 seconds on the development machine. Timing excludes environment setup and varies by host. [Machine-readable results](metrics.json) include unrounded metrics. The initial local suite passed 4 tests. The badge above tracks the independent GitHub workflow.

## Repository guide

| Path | Purpose |
| --- | --- |
| [configs](configs/) | Versioned inputs and integrity checks |
| [src/data.py](src/data.py) | Input validation and loading |
| [src/models.py](src/models.py) | Model definitions |
| [src/evaluation.py](src/evaluation.py) | Splits and uncertainty estimates |
| [src/explainability.py](src/explainability.py) | Attribution diagnostics |
| [tests](tests/) | Offline checks and Streamlit AppTest |
| [notebooks/inspect.ipynb](notebooks/inspect.ipynb) | Read-only benchmark walkthrough |
| [ui](ui/) · [app.py](app.py) | Explorer components and entry point |

## Limits and next checks

Research only. The subset is small and imbalanced. No external cohort, slide annotations or clinical threshold were evaluated. Repeat with verified patient identifiers, multiple seeds, stain variation and several masking baselines. No software licence has been granted for this new repository.

## Credit and citation

This is a software project. Cite the original data source separately. The refactor and reruns used AI assistance. Third-party datasets and pretrained weights retain their own terms.

```bibtex
@misc{nadeem2026h,
  author = {Nadeem, Muhammad},
  title = {Breast histopathology · attention and Grad-CAM},
  year = {2026},
  howpublished = {GitHub software repository},
  url = {https://github.com/Nadeem786087/Breast-Cancer-Histopathology-XAI}
}
```
