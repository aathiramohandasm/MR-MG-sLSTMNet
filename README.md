# MR-MG-sLSTMNet

Official implementation of MR-MG-sLSTMNet for time-series forecasting (IoT applications).

## Requirements
```bash
pip install -r requirements.txt
```

## Dataset
The experiments are conducted on publicly available datasets benchmarked in Time-Series-Library. Datasets can be downloaded following the instructions at:

- [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
- [iTransformer](https://github.com/thuml/iTransformer)

Datasets used: ETTm1, ETTm2, ETTh1, ETTh2, Electricity, Weather, Solar-Energy, PEMS03, PEMS04, PEMS07, PEMS08.
After downloading, place the datasets in the `./dataset/` folder.

## Training & Evaluation
All experiments are run using the scripts in `scripts/MG-sLSTM/`. Each script trains the model and evaluates it on the test set.

```bash
# ETTm1
bash ./scripts/MG-sLSTM/ettm1.sh

# Electricity
bash ./scripts/MG-sLSTM/electricity.sh

# Weather
bash ./scripts/MG-sLSTM/weather.sh

# Solar-Energy
bash ./scripts/MG-sLSTM/solar.sh

# PEMS03
bash ./scripts/MG-sLSTM/PEMS_03.sh
```

Hyperparameters for each dataset are set in the corresponding script. The main entry point is `run_longExp.py`.

- `data_provider/`: data loaders for MG-sLSTM
- `data_provider_mr/`: data loaders for MR-MG-sLSTMNet

## Citation
Paper details will be added after publication.

## Contact
Aathira – aathiramohandasm@gmail.com
