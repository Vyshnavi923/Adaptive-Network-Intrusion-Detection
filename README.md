# Adaptive Network Intrusion Detection System (RF + LSTM)

## Dataset
Place the original, headerless NSL-KDD files here:
- `dataset/original/KDDTrain+.txt`
- `dataset/original/KDDTest+.txt`

Each file must contain 41 feature columns, `label`, and `difficulty` (43 columns total).
The official UNB/CIC page documents the dataset but currently says the files are no longer hosted there:
https://www.unb.ca/cic/datasets/nsl.html
A mirror may be used for academic experiments; record its source in your report.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Workflow
1. Dataset page: verify the two NSL-KDD files.
2. Training page: train preprocessing + Random Forest feature selection + LSTM.
3. Detection page: predict records from a supplied NSL-KDD-format file.
4. Monitoring page: compare reference and new batches using KS tests on numeric features.
5. Adaptive update page: supply a NEW labelled batch, update the training data, retrain, and evaluate on a separate holdout batch.
6. Evaluation page: inspect metrics and confusion matrix.

## Important scientific limitations
- NSL-KDD is a historical tabular benchmark, not live packet capture.
- The LSTM code groups consecutive rows in file order into fixed windows. NSL-KDD does not provide timestamps proving that these rows are chronological. Therefore, these are experimental row windows, NOT genuine temporal network sessions. State this limitation in the dissertation and viva.
- The update workflow is an offline controlled experiment using verified labels. It is not automatic live deployment.
- Keep the official KDDTest+ set out of training and adaptive updates if you want to report it as a final untouched test set.
- The dashboard defaults to binary classification: `normal` vs `attack`. Multiclass should be added only after binary results are reliable.
