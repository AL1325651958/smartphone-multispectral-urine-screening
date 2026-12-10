# Smartphone multispectral urine screening

This repository contains the runnable software and deployment model for a smartphone multispectral urine screening prototype.

## Contents

- `app/`: .NET MAUI application source for BLE acquisition, spectrum records, visualization, and on-device classification.
- `model/UrinaryClassificationEnsemble.json`: deployment model consumed by the app.
- `model/classification_ensemble_model.pkl`: Python inference model used for offline reproduction.
- `model/python/`: offline prediction entry point and preprocessing helper.
- `data/example_channels.csv`: synthetic-format example containing only spectral channel columns.

No patient-identifying records, manuscript files, review/QA logs, build outputs, archives, or model-comparison experiments are included.

## Python inference

```powershell
python -m pip install -r model/python/requirements.txt
python model/python/predict_classification_ensemble.py `
  --input data/example_channels.csv `
  --output data/predictions.csv
```

The input CSV must contain `F1`–`F8` and `IR` as finite, non-negative numeric columns. The output path must be a new CSV file.

## Mobile application

Open `app/APP7341.slnx` with .NET 10 and the .NET MAUI workload installed. The app includes the JSON deployment model as a MAUI raw asset and performs the same nine-channel classification locally.

This software is a research prototype and is not a standalone clinical diagnostic device.
