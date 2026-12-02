# Benign vs. malignant breast lesion classification on ultrasound

*Bachelor's thesis code — Faculty of Technical Sciences Čačak, University of Kragujevac, 2026.*
*Srpska verzija je [ispod](#srpski).*

A lightweight CNN with depthwise-separable convolutions (~37k parameters) that
classifies breast ultrasound lesions as benign or malignant, trained on three
public datasets (BUSI, BUS-BRA, BUS-UCLM). The main focus of the work is
**honest evaluation**: leakage-free splitting, measuring run-to-run noise, and
testing generalization to an unseen data source.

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
