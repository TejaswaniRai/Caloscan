"""Image preprocessing and inference for the Hugging Face Food-101 model."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

MODEL_ID = "ml-debi/EfficientNetB0-Food101"
IMAGENET_FOOD_LABELS = {
    "granny smith": "apple",
    "red apple": "apple",
    "apple": "apple",
    "banana": "banana",
    "orange": "orange",
    "lemon": "lemon",
    "strawberry": "strawberry",
    "pineapple": "pineapple",
    "peach": "peach",
    "pear": "pear",
    "pomegranate": "pomegranate",
    "artichoke": "artichoke",
    "acorn squash": "acorn_squash",
    "bell pepper": "bell_pepper",
    "broccoli": "broccoli",
    "butternut squash": "butternut_squash",
    "cauliflower": "cauliflower",
    "cucumber": "cucumber",
    "head cabbage": "cabbage",
    "potato": "potato",
    "spaghetti squash": "spaghetti_squash",
    "zucchini": "zucchini",
}
MIN_PRODUCE_CONFIDENCE = 0.15
MIN_FOOD101_CONFIDENCE = 0.5
MIN_IMAGENET_DISAGREEMENT_CONFIDENCE = 0.6


def load_food_models_and_labels() -> tuple[Any, list[str], Any]:
    os.environ["KERAS_BACKEND"] = "tensorflow"
    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    import tensorflow as tf
    from huggingface_hub import hf_hub_download
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(repo_id=MODEL_ID)
    original_model = tf.keras.models.load_model(model_path, compile=False)

    input_shape = tuple(original_model.input_shape[1:])
    if input_shape != (224, 224, 3):
        raise ValueError(f"Unsupported Food-101 model input shape: {input_shape}")

    # The published model uses mixed_float16; rebuilding its layers in float32
    # avoids non-finite CPU predictions while preserving all learned weights.
    tf.keras.mixed_precision.set_global_policy("float32")
    original_backbone = original_model.get_layer("efficientnetb0")
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=input_shape,
    )
    backbone.set_weights(original_backbone.get_weights())

    model_input = tf.keras.Input(shape=input_shape, dtype=tf.float32)
    features = backbone(model_input, training=False)
    pooled = tf.keras.layers.GlobalAveragePooling2D(name="pooling_layer")(features)
    original_classifier = original_model.get_layer("dense_1")
    classifier_config = original_classifier.get_config()
    classifier_config["dtype"] = "float32"
    classifier = tf.keras.layers.Dense.from_config(classifier_config)
    logits = classifier(pooled)
    classifier.set_weights(original_classifier.get_weights())
    model_output = tf.keras.layers.Activation("softmax", dtype="float32")(logits)
    model = tf.keras.Model(inputs=model_input, outputs=model_output)
    general_model = tf.keras.applications.EfficientNetB0(weights="imagenet")

    config_path = Path(
        hf_hub_download(repo_id=MODEL_ID, filename="config.json")
    )
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    id_to_label = config.get("id2label")
    if not isinstance(id_to_label, dict):
        raise ValueError(f"{MODEL_ID} config.json does not contain id2label")
    labels = [id_to_label[str(index)] for index in range(len(id_to_label))]
    if len(labels) != 101:
        raise ValueError(f"Expected 101 Food-101 labels, got {len(labels)}")
    return model, labels, general_model


def preprocess_image(image: Image.Image, model: Any) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError("The Food-101 model must have exactly one input")
        input_shape = input_shape[0]
    if len(input_shape) != 4:
        raise ValueError(f"Expected a batched image input shape, got {input_shape}")

    height, width, channels = input_shape[1], input_shape[2], input_shape[3]
    if height is None or width is None or channels != 3:
        raise ValueError(f"Unsupported Food-101 model input shape: {input_shape}")

    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    # Keras EfficientNet includes its pixel rescaling in the model graph.
    image_array = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def predict_top_k(
    image: Image.Image, model: Any, labels: list[str], top_k: int = 5
) -> list[tuple[str, float]]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    batch = preprocess_image(image, model)
    scores = np.asarray(model.predict(batch, verbose=0))
    if scores.ndim != 2 or scores.shape[0] != 1:
        raise ValueError(f"Expected one classification result, got {scores.shape}")
    scores = scores[0].astype(np.float64)
    if len(labels) != scores.size:
        raise ValueError(
            f"Model returned {scores.size} scores for {len(labels)} labels"
        )
    if not np.all(np.isfinite(scores)):
        raise ValueError("Model returned non-finite prediction scores")

    total = scores.sum()
    if np.any(scores < 0) or not np.isclose(total, 1.0, atol=1e-3):
        shifted_scores = scores - scores.max()
        exponentials = np.exp(shifted_scores)
        scores = exponentials / exponentials.sum()

    indices = np.argsort(scores)[::-1][: min(top_k, len(labels))]
    return [(labels[index], float(scores[index])) for index in indices]


def predict_imagenet_top_k(
    image: Image.Image, model: Any, top_k: int = 5
) -> list[tuple[str, float]]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    scores = np.asarray(model.predict(preprocess_image(image, model), verbose=0))
    if scores.ndim != 2 or scores.shape[0] != 1 or scores.shape[1] != 1000:
        raise ValueError(f"Expected one 1000-class result, got {scores.shape}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("ImageNet model returned non-finite prediction scores")

    import tensorflow as tf

    decoded = tf.keras.applications.imagenet_utils.decode_predictions(
        scores, top=min(top_k, scores.shape[1])
    )[0]
    return [(label.replace("_", " "), float(score)) for _, label, score in decoded]


def select_food_predictions(
    food101_predictions: list[tuple[str, float]],
    imagenet_predictions: list[tuple[str, float]],
) -> tuple[list[tuple[str, float]], str]:
    produce_predictions = []
    seen_labels = set()
    for imagenet_label, confidence in imagenet_predictions:
        nutrition_label = IMAGENET_FOOD_LABELS.get(imagenet_label.casefold())
        if (
            nutrition_label
            and nutrition_label not in seen_labels
            and confidence >= MIN_PRODUCE_CONFIDENCE
        ):
            produce_predictions.append((nutrition_label, confidence))
            seen_labels.add(nutrition_label)
    if produce_predictions:
        return produce_predictions[:3], "ImageNet produce check"
    if not food101_predictions:
        return [], "Unknown food"
    if imagenet_predictions:
        imagenet_label = "_".join(
            imagenet_predictions[0][0].casefold().replace("-", " ").split()
        )
        food101_label = "_".join(
            food101_predictions[0][0].casefold().replace("-", " ").split()
        )
        if (
            imagenet_predictions[0][1] >= MIN_IMAGENET_DISAGREEMENT_CONFIDENCE
            and imagenet_label != food101_label
        ):
            return [], "Unknown food"
    if food101_predictions[0][1] < MIN_FOOD101_CONFIDENCE:
        return [], "Unknown food"
    return food101_predictions[:3], "Food-101 dish classifier"
