# Caloscan

Upload a food photo, check the suggested food, enter the portion weight, and get an approximate calorie estimate.

## Dataset and model

Food recognition uses the pretrained [EfficientNetB0-Food101 model](https://huggingface.co/ml-debi/EfficientNetB0-Food101). Accuracy reports use the [Food-101 dataset](https://huggingface.co/datasets/ethz/food101), with 101 food categories and about 101,000 images. The app also checks ImageNet for common fruits, since Food-101 focuses on prepared dishes.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown in the terminal. Upload a food photo, enter its weight, and select **Recognize food and estimate calories**. On the first recognition, the Food-101 model downloads from Hugging Face and Keras downloads the ImageNet weights. The validation dataset is only downloaded when generating accuracy reports.

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
2. Select **Create app**, then choose `TejaswaniRai/Caloscan`, branch `main`, and `app.py`.
3. In **Advanced settings**, choose Python 3.12, then deploy. Dependencies are installed from the root `requirements.txt`.

The model and dataset are public, so no Hugging Face token is needed. The first recognition may take longer while the model weights download. The app's SQLite file stores history and nutrition edits locally; Community Cloud does not guarantee local files persist across restarts. Use a hosted database if that data must be kept.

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
