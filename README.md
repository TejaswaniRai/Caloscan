# Foodie

Upload a food photo, check the suggested food, enter the portion weight, and get an approximate calorie estimate.

## Dataset and model

Food recognition uses the pretrained [EfficientNetB0-Food101 model](https://huggingface.co/ml-debi/EfficientNetB0-Food101). Accuracy reports use the [Food-101 dataset](https://huggingface.co/datasets/ethz/food101), which has 101 food categories and about 101,000 images. The app also checks ImageNet for common whole fruits, since Food-101 focuses on prepared dishes.

## Run the app

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The models download the first time they are used. The Food-101 validation split is downloaded when you generate accuracy reports, not when the app starts.

## Accuracy charts

Run this to create charts and metrics in `reports/food101/`:

```powershell
python generate_analytics.py
```

The default report evaluates 25 images per class. For the full validation set, run `python generate_analytics.py --examples-per-class 250`.

The current sample scores **74.8% Top-1** and **92.7% Top-5** accuracy. Results are based on the selected validation sample, not a guarantee for every photo.

[Accuracy summary](./reports/food101/accuracy_summary.png) · [Per-class accuracy](./reports/food101/per_class_accuracy.png) · [Confusion matrix](./reports/food101/confusion_matrix.png) · [Top confusions](./reports/food101/top_confusions.png) · [Confidence calibration](./reports/food101/confidence_calibration.png) · [Confidence distribution](./reports/food101/confidence_distribution.png)

## How it works

```mermaid
flowchart TD
    A([Start]) --> B[Upload food photo and enter portion weight]
    B --> C{Image valid?}
    C -->|No| D[Show error]
    C -->|Yes| E[Prepare image]
    E --> F[Food-101 dish model]
    E --> G[ImageNet produce check]
    F --> H[Choose food suggestion]
    G --> H
    H --> I[Review or correct food]
    I --> J[Look up kcal per 100 g]
    J --> K[Estimate calories using portion weight]
    K --> L[Show result]
    L --> M{Save result?}
    M -->|Yes| N[Save estimate details to SQLite]
    M -->|No| O([Done])
    N --> O
```

Calories are estimated from the selected food's kcal per 100 g and the portion weight. The app saves the result details locally; it does not save uploaded photos.

## Tests

```powershell
python -m unittest discover -s tests
```
