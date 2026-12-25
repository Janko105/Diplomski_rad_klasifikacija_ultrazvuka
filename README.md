# Benign vs. malignant breast lesion classification on ultrasound

*Bachelor's thesis code — Faculty of Technical Sciences Čačak, University of Kragujevac, 2026.*
*Srpska verzija je [ispod](#srpski).*

A lightweight CNN with depthwise-separable convolutions (~37k parameters) that
classifies breast ultrasound lesions as benign or malignant, trained on three
public datasets (BUSI, BUS-BRA, BUS-UCLM). The main focus of the work is
**honest evaluation**: leakage-free splitting, measuring run-to-run noise, and
testing generalization to an unseen data source.

> A PyTorch re-implementation is in
> [breast-ultrasound-classification-pytorch](https://github.com/Janko105/breast-ultrasound-classification-pytorch).

## Test set results

Evaluated once, with the threshold frozen on validation. 504 images, 166
malignant, 319 independent lesion groups; 95% confidence intervals from a
grouped bootstrap (2,000 resamples of lesions, not images).

| Metric | Value | 95% CI |
|---|---|---|
| **AUC** (8-model ensemble) | **0.880** | 0.838 – 0.916 |
| Sensitivity @ threshold 0.2894 | 0.922 | 0.869 – 0.967 |
| Specificity @ threshold 0.2894 | 0.630 | 0.567 – 0.691 |
| PPV / NPV | 0.550 / 0.943 | |
| AUC on BUS-BRA (373 images, 211 groups) | 0.861 | 0.809 – 0.908 |
| AUC on BUSI (131 images, 108 groups) | 0.932 | 0.884 – 0.970 |

- The threshold targeted 0.90 sensitivity on validation and gave 0.92 on test (specificity +0.03 vs. validation).
- 13 of 166 malignant lesions missed; 125 of 338 benign lesions flagged. At this operating point the model is a rule-out aid (NPV 0.94), not a diagnosis.
- On the same 373 BUS-BRA test images, the radiologist's **BI-RADS category alone reaches AUC 0.893**, versus 0.861 for the model: the model does not beat the clinical reference, it reaches a similar range from the image alone.
- All 37 BI-RADS 5 cases were classified correctly. Errors concentrate in BI-RADS 2–4 and are mostly false alarms (BI-RADS 3: 49% correct), the price of the high-sensitivity threshold.

## Key findings

| | |
|---|---|
| **Data leakage in naive splits** | With a random (non-grouped) split, **44.4% ± 1.8%** of validation images have a near-duplicate of the same lesion in the training set (5 split seeds). Grouped split: 0 / 516. |
| **Seed-to-seed noise** | Validation AUC std ≈ 0.017 across seeds → with 3 runs per arm, only differences ≥ ~0.038 AUC are detectable. Architecture comparisons were interpreted with that threshold. |
| **Ensemble** | 8 independently initialized models: individual val AUC 0.809–0.849, **ensemble val AUC 0.862**. |
| **Operating point** | Decision threshold (0.2894) chosen on validation for 0.90 target sensitivity, then frozen before touching the test set. |
| **Domain shift** | Leave-one-source-out: holding out BUS-BRA drops external AUC to **~0.60** (internal ~0.85). A data-size control (training on 747 random images from all sources) separates the effect of less data from the effect of an unseen source. |

## Method

**Data**
- Unified manifest over 3,338 images from three sources (normal class excluded for the binary task → 2,786 images).
- Near-duplicate detection with perceptual hashing (dHash) and grouping of images of the same lesion / patient → 1,723 groups.
- Lesion bounding boxes derived from segmentation masks, used for lesion-centred cropping experiments.

**Splitting**
- `StratifiedGroupKFold` 60/20/20, stratified by source × class, grouped by lesion; automatic checks that no group crosses split boundaries.
- BUS-UCLM used for training only (36 groups — too few for a reliable test set).

**Model & training** (TensorFlow / Keras)
- Separable-conv CNN, BatchNorm, GlobalAveragePooling, dropout.
- Domain-aware augmentation: horizontal flip only (acoustic shadow is always below the lesion), black fill instead of reflection, `resize_with_pad` to preserve lesion aspect ratio.
- MixUp, class weights, weight decay, cosine decay with warmup, mixed precision, deterministic ops.

**Evaluation**
- Power analysis of seed noise, 8-model ensemble, threshold selection on validation only.
- Grouped bootstrap confidence intervals.
- Leave-one-source-out generalization + data-size control experiment.

<p align="center">
  <img src="figures/params_vs_auc.png" width="48%" alt="Validation AUC vs. number of parameters">
  <img src="figures/learning_curves.png" width="48%" alt="Training curves">
</p>

## Repository

- `diplomski_rad_klasifikacija.ipynb` — full workflow: data preparation, training, experiments, evaluation (thesis chapters 4 and 5).
- `requirements.txt` — library versions.
- `figures/` — figures used in this README.

## Environment

Built on **Kaggle Notebooks** (Python 3.12, NVIDIA Tesla T4). Library versions
are listed in `requirements.txt`. Running elsewhere requires the same versions,
a CUDA-capable GPU, and changing the data paths in the first cell.

## Data

The datasets are **not** included due to their terms of use. Download them from
the official sources:

- **BUSI** — https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
- **BUS-BRA** — https://www.kaggle.com/datasets/orvile/bus-bra-a-breast-ultrasound-dataset
- **BUS-UCLM** — https://www.kaggle.com/datasets/orvile/bus-uclm-breast-ultrasound-dataset/data

On Kaggle, add them as *Input datasets*; paths are configured in the first cell.

## Running

1. Open `diplomski_rad_klasifikacija.ipynb` in Kaggle Notebooks.
2. Add the three datasets (Add Input).
3. Enable GPU (Settings → Accelerator → GPU T4).
4. Run cells top to bottom. Long experiments are behind flags (`RUN_NOISE`, `RUN_LEAK`, `RUN_LOSO`, `RUN_TEST`) and are off by default.

## Reproducibility

- Randomness is controlled by fixed seeds and deterministic TensorFlow ops.
- The final model is an ensemble of eight independent initializations.

---

<a id="srpski"></a>
## Srpski

# Razlikovanje benignih i malignih lezija na ultrazvučnim snimcima dojke

Kod uz diplomski rad. Sistem razlikuje benigne od malignih lezija na
ultrazvučnim snimcima dojke pomoću konvolucione neuronske mreže sa
separabilnim konvolucijama, obučen nad tri javno dostupna skupa
(BUSI, BUS-BRA, BUS-UCLM).

Autor: Janko Joksimović
Mentor: prof. dr Danijela Milošević
Fakultet tehničkih nauka u Čačku, Univerzitet u Kragujevcu, 2026.

### Ključni nalazi

- Kod nasumične podele **44,4% ± 1,8%** validacionih slika ima skoro identičan snimak iste lezije u treningu; grupna podela to svodi na 0.
- Šum između inicijalizacija: sd ≈ 0,017 AUC, pa se sa tri pokretanja po grani pouzdano otkriva tek razlika od ~0,038.
- Ansambl osam modela: AUC na validaciji **0,862**; prag odluke 0,2894 izabran na validaciji za senzitivnost 0,90.
- **Test skup** (504 snimka, 319 grupa, jednokratna evaluacija): AUC **0,880** (95% IP 0,838–0,916), senzitivnost 0,922 (0,869–0,967), specifičnost 0,630 (0,567–0,691), NPV 0,943. Po izvoru: BUS-BRA 0,861, BUSI 0,932.
- Na istim BUS-BRA snimcima sama BI-RADS kategorija radiologa daje AUC 0,893, a model 0,861: model ne nadmašuje kliničku referencu, ali joj se približava samo na osnovu slike.
- Izostavljanje izvora BUS-BRA spušta eksterni AUC na ~0,60; kontrolni eksperiment razdvaja uticaj količine podataka od uticaja domena.

### Sadržaj repozitorijuma

- `diplomski_rad_klasifikacija.ipynb` — kompletan radni tok: priprema podataka,
  obučavanje, eksperimenti i evaluacija (poglavlja 4 i 5 rada).
- `requirements.txt` — verzije korišćenih biblioteka.
- `figures/` — slike korišćene u ovom README-u.

### Okruženje

Rad je izrađen u okruženju **Kaggle Notebooks** (Python 3.12.13,
GPU NVIDIA Tesla T4). Sve verzije biblioteka odgovaraju Kaggle
Docker image-u navedenom u `requirements.txt`.

Pokretanje van Kaggle-a moguće je uz iste verzije biblioteka i
CUDA-kompatibilan GPU, uz izmenu putanja do podataka.

### Podaci

Skupovi podataka **nisu** deo repozitorijuma zbog uslova korišćenja.
Preuzimaju se sa zvaničnih izvora navedenih iznad (BUSI, BUS-BRA, BUS-UCLM).
Na Kaggle-u se skupovi dodaju kao *Input datasets*; putanje se podešavaju
u prvoj ćeliji sveske (odeljak „1. Priprema okruženja").

### Pokretanje

1. Otvoriti `diplomski_rad_klasifikacija.ipynb` u Kaggle Notebooks.
2. Dodati tri skupa kao ulazne skupove (Add Input).
3. Uključiti GPU (Settings → Accelerator → GPU T4).
4. Pokrenuti ćelije redom, odozgo (Run All).

### Napomene o reprodukciji

- Nasumičnost je fiksirana inicijalizatorom (`seed`), pa su rezultati
  ponovljivi u granicama opisanim u poglavlju 5.3.
- Konačni model je ansambl osam nezavisnih inicijalizacija (poglavlje 5.5).
