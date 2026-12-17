# Foodie: Food recognition and calorie estimation

Foodie classifies a single uploaded food photo with the pretrained
[`ml-debi/EfficientNetB0-Food101`](https://huggingface.co/ml-debi/EfficientNetB0-Food101)
Keras model. Since Food-101 only contains dishes (for example, apple pie, not
plain apples), the app also checks ImageNet predictions for common whole-fruit
classes such as apples, bananas, and oranges. It estimates calories from the
selected class, an editable local nutrition value in kcal per 100 g, and the
portion weight entered by the user.

## Run

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The model and its label configuration are downloaded from Hugging Face the
first time recognition is used. ImageNet EfficientNet weights are also
downloaded on the first run. A TensorFlow-compatible runtime is required.
The repository model is an older mixed-precision TensorFlow SavedModel. The
app loads it with `tf-keras` and reconstructs its trained EfficientNetB0 and
classifier weights in float32 so inference returns finite results on CPU.

## Food-101 dataset

The optional dataset loader in `dataset.py` uses
`load_dataset("ethz/food101")`. Food-101 contains about 101,000 images and the
published dataset is roughly 5 GB, so it is intentionally not downloaded when
the app starts. Use `load_food101_dataset("train")` or
`load_food101_dataset("validation")` in a training/evaluation workflow to load
one split, or call `load_food101_dataset()` for both splits.

The app's inference does not need the training images: the selected Hugging
Face model is already trained for the Food-101 classes.

## Static validation charts and reports

Run the standalone evaluator to save charts and metric files in
`reports/food101/`. This is a local report generator; it does not add charts or
evaluation controls to the Streamlit website.

```powershell
python -m pip install -r requirements.txt
python generate_analytics.py
```

By default, the report uses a deterministic, class-balanced sample of 25
validation images per class (2,525 total). To evaluate all 250 validation
images per class (25,250 total), run:

```powershell
python generate_analytics.py --examples-per-class 250
```

The generated folder contains PNG charts for overall Top-1/Top-5 and macro
accuracy, per-class accuracy, the confusion matrix, the most common class
confusions, confidence calibration, and confidence distribution. It also
contains `evaluation_summary.json`, per-class precision/recall/F1 and accuracy
in `per_class_metrics.csv`, and `top_confusions.csv`. The first dataset run
downloads the validation split (about 1.3 GB) if it is not already cached.
Metrics describe this validation sample and should not be presented as the
ImageNet produce fallback's accuracy. Confidence is not an accuracy rate.

The current local report uses seed 42 and 25 images per class: Top-1 accuracy
74.8%, Top-5 accuracy 92.7%, macro F1 74.7%, and expected calibration error
7.6%. Open the [accuracy summary](./reports/food101/accuracy_summary.png),
[per-class accuracy](./reports/food101/per_class_accuracy.png),
[confusion matrix](./reports/food101/confusion_matrix.png),
[top confusions](./reports/food101/top_confusions.png),
[confidence calibration](./reports/food101/confidence_calibration.png), or
[confidence distribution](./reports/food101/confidence_distribution.png).
These sample results are local evaluation measurements, not guaranteed model
accuracy on arbitrary photos; rerunning the report replaces them.

## Image-to-result flow

```mermaid
flowchart TD
    A([Start]) --> B[Upload food image and enter portion weight]
    B --> C{Valid image type, size, and dimensions?}
    C -->|No| D[Show validation error]
    C -->|Yes| E[Decode image, apply EXIF orientation, convert to RGB, resize to 224 by 224]
    E --> F[Run Food-101 and ImageNet models]
    F --> G[Food-101 dish predictions]
    F --> H[ImageNet general-image predictions]
    G --> I{Mapped produce prediction with at least 15 percent confidence?}
    H --> I
    I -->|Yes| J[Offer mapped produce prediction]
    I -->|No| K[Use Food-101 dish predictions]
    J --> L[Review suggestions and select or correct food]
    K --> L
    L --> M[Look up nutrition value in kcal per 100 g]
    M --> N[Calculate portion grams times kcal per 100 g divided by 100]
    N --> O[Display food, confidence or manual selection, and calorie estimate]
    O --> P{Save result?}
    P -->|Yes| Q[Store result fields in local SQLite; image is not stored]
    P -->|No| R([Done])
    Q --> R
```

The app accepts JPG, PNG, and WebP files up to 10 MB and 40 megapixels. The
user can correct the predicted food before the estimate is calculated.

## Database and estimate limitations

The app creates `foodie.sqlite3` on first launch. It contains nutrition
reference values for all 101 Food-101 classes, selected whole fruits, and saved
prediction results. Nutrition values can be adjusted in the app and persist
locally. Bundled values are approximate generic references, not official or
recipe-specific nutrition facts. The calorie result is therefore an estimate,
and its accuracy depends on both the selected class and the portion weight.

## Tests

```powershell
python -m unittest discover -s tests
```
