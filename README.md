# Bearing Fault Diagnosis Project

This project implements a complete pipeline for your conference-paper method:

**1D-CNN + LSTM + Attention + LDA + SVM**

It is adapted to your Tianchi bearing dataset stored in:

- `/mnt/data/轴承数据.zip`

## Project structure

- `config.py`: project configuration
- `data_utils.py`: data loading, preprocessing, dataset definition
- `models.py`: 1D-CNN + LSTM + Attention network
- `trainer.py`: PyTorch training and deep feature extraction
- `train_cv.py`: 5-fold cross-validation experiment
- `train_full_and_predict.py`: full training + test prediction
- `run_all.py`: run CV first, then train on all data and predict test
- `requirements.txt`: package list

## Dataset format used

The zip file contains:

- `train.xls` (actually CSV-format text)
- `test_data.xls` (actually CSV-format text)

The code assumes:

- first column: `id`
- feature columns: `1` ... `6000`
- training label column: `label`

## Environment

Recommended Python: 3.10+

Install packages:

```bash
pip install -r requirements.txt
```

## How to run

### 1) Run cross-validation

```bash
python train_cv.py
```

Outputs are saved to:

- `/mnt/data/bearing_fault_project_outputs/cv_runs/`

Main files include:

- `cv_metrics.csv`
- `cv_summary.json`
- `cv_confusion_matrix.npy`

### 2) Train on all training data and predict the test set

```bash
python train_full_and_predict.py
```

Outputs are saved to:

- `/mnt/data/bearing_fault_project_outputs/final_model/`

Main files include:

- `deep_model.pt`
- `standard_scaler.joblib`
- `lda.joblib`
- `svm.joblib`
- `test_predictions.csv`

### 3) Run everything

```bash
python run_all.py
```

## Notes

1. The current implementation uses:
   - deep network for feature extraction
   - LDA for discriminative dimensionality reduction
   - SVM as the final classifier

2. This is a practical project version for your paper. It does **not** reproduce the original `M3HS2VM` classifier from the railway paper. That choice keeps the implementation stable and easier to run for your bearing dataset.

3. If your machine has a GPU, PyTorch will automatically use it.

## Suggested paper baselines

You can compare the final method with:

- CNN
- LSTM
- CNN-LSTM
- CNN-LSTM-Attention
- CNN-LSTM-Attention-LDA-SVM (this project)

## Suggested output for the paper

Report:

- Accuracy
- Precision (macro)
- Recall (macro)
- F1-score (macro)
- confusion matrix

