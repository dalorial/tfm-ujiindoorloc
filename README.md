# Wi-Fi fingerprinting indoor positioning with machine learning (UJIIndoorLoc)

Code and results of the master's thesis *Sistema de posicionamiento en interiores basado en la aplicación de Machine Learning sobre señales Wi-Fi* (Máster Universitario en Ciencia de Datos, Universitat Oberta de Catalunya, 2026-2027). Author: David Trillo Gacio. Supervisor: Joaquín Torres-Sospedra.

The project compares five models that estimate the building, floor and coordinates of a Wi-Fi fingerprint on UJIIndoorLoc: a tuned k-NN baseline, a random forest, XGBoost, a multilayer perceptron and an SVM. All of them are tuned with the same protocol and evaluated once on the official validation set.

## Results on the validation set (1,111 fingerprints)

| Model | Building hit | Floor hit | Mean 2D error | Mean EvAAL error | EvAAL P75 |
|---|---:|---:|---:|---:|---:|
| k-NN (k = 11, Bray-Curtis) | 99.91 % | 92.26 % | 6.67 m | **7.68 m** | 9.76 m |
| Random forest | 99.91 % | 91.27 % | 9.32 m | 10.74 m | 13.92 m |
| MLP (seed 40) | 99.82 % | 91.36 % | 9.75 m | 10.86 m | 13.96 m |
| XGBoost | 99.82 % | 90.28 % | 10.36 m | 12.02 m | 15.08 m |
| SVM (RBF) | 99.82 % | 92.89 % | 17.66 m | 18.70 m | 24.86 m |

- EvAAL error = 2D error + 4 m per floor of difference + 50 m if the building is wrong.
- The 2D error column only counts fingerprints with building and floor right, as in the original UJIIndoorLoc paper.
- The MLP's mean over ten seeds is 10.78 m.
- The full results, statistical tests and computational cost are in `results/` and `tables/`.

## Repository structure

```
src/          model and evaluation code (imported by the notebooks)
  data.py         loading, UJI 1 cleaning, signal representations
  metrics.py      EvAAL error, 2D error, building and floor hit
  evaluation.py   grouped cross-validation and cross-validation with new phones
  models.py       PositioningModel: separate building, floor and coordinate models
  knn.py          KNNPositioning: k-NN that predicts the four outputs from one neighbour search
  mlp.py          MLPPositioning: multi-output perceptron in PyTorch
notebooks/    the analysis, to be run in order
  01_eda            exploratory analysis
  02_protocol       information leakage and evaluation protocol
  03_knn            k-NN baseline
  04_classic_models random forest and XGBoost
  05_mlp            multilayer perceptron
  06_svm            SVM
  07_blind_test     predictions for the 5,179 blind test fingerprints
  08_cost           training and prediction time
  09_comparison     statistical comparison on the validation set
  10_tables         tables of the thesis
  11_figures        figures of the thesis
results/      every sweep, validation predictions and blind test predictions (CSV)
tables/       tables used in the thesis (CSV)
figures/      figures used in the thesis (PNG)
```

## Setup

```
conda env create -f environment.yml
conda activate tfm
```

The environment installs PyTorch with CUDA. XGBoost and the MLP were trained on a GPU (NVIDIA RTX 3060, 12 GB). They also run on a CPU, but much more slowly, and the results differ slightly (see `08_cost`).

## Data

`data/` is not in the repository. Download UJIIndoorLoc from the UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/310/ujiindoorloc) and place the files like this:

```
data/raw/trainingData.csv
data/raw/validationData.csv
data/raw/testData.csv
```

`testData.csv` contains the 5,179 blind test fingerprints of the EvAAL-ETRI 2015 competition, without their positions. It is not part of the UCI download.

## Reproducing the results

1. Run the notebooks in order, from `01` to `11`. Later notebooks read files written by earlier ones.
2. The random seed is 40 everywhere.
3. The searches take a long time. The cross-validation with new phones takes about one to two hours per configuration for XGBoost and the SVM.

The blind test predictions are in `results/blind_test_<model>.csv`, with columns `LONGITUDE, LATITUDE, FLOOR, BUILDINGID` in the order of `testData.csv`. The chosen system is the k-NN (`results/blind_test_knn.csv`).

## License

- **Code:** MIT License (see `LICENSE`).
- **Data:** the UJIIndoorLoc data belong to their authors and are distributed by UCI under CC BY 4.0. Please cite:

> J. Torres-Sospedra, R. Montoliu, A. Martínez-Usó, J. P. Avariento, T. J. Arnau, M. Benedito-Bordonau and J. Huerta, "UJIIndoorLoc: A new multi-building and multi-floor database for WLAN fingerprint-based indoor localization problems", in *2014 International Conference on Indoor Positioning and Indoor Navigation (IPIN)*, 2014, pp. 261-270. doi: 10.1109/IPIN.2014.7275492.
