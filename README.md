# CropSense-AI
CropSense-AI explores crop-yield prediction through two machine-learning experiments: a US soybean study and an Indian crop study for Punjab and Haryana.

## Experiments

**Soybean:** `part1_soybean.py` uses Corn Belt data, including 52-week weather and soil/practice features. It compares XGBoost, DNN, CNN-DNN, CNN-LSTM and CNN-XGBoost models and includes a feature-engineering study.

**India:** `part2_india.py` combines district crop-yield data with NASA POWER weather and crop-specific growing-season features. It evaluates models with and without yield-lag features and includes time-based and cross-state tests.

Results depend on the data, split and training run.

## Setup

From the project directory, create a virtual environment with `python -m venv .venv`. On Windows, activate it with `.venv\Scripts\activate`, then install dependencies with `pip install -r requirements.txt`.

## Data

Download soybean data with `python get_data.py soybean`. The source is the [US Corn Belt crop-yield dataset on Hugging Face](https://huggingface.co/datasets/notadib/usa-corn-belt-crop-yield).

For India, run `python get_data.py india`. If the portal download fails, download the crop-wise area, production and yield CSV from the [India Data Portal](https://ckandev.indiadataportal.com/dataset/area-production-yield-apy) and run `python get_data.py india --file "path/to/crop-wise-area-production-yield.csv"`.

The scripts expect data under `data/soybean/` and `data/india/`. The India experiment also downloads weather data from NASA POWER, so an internet connection is needed for data retrieval.

## Run

Run `python part1_soybean.py` for the soybean experiment and `python part2_india.py` for the India experiment. For both India configurations, run once with `USE_LAG = True` and again with `USE_LAG = False` at the top of `part2_india.py`.

Tables and plots are written under `results/part1/` and `results/part2/`. Running the scripts again may replace existing outputs.

## Project files

`get_data.py` downloads or prepares input data. `districts.py` supplies district information for the India experiment. `requirements.txt` lists dependencies.