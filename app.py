"""Streamlit app for Food-101 recognition and portion-based calorie estimates."""

import io

import streamlit as st
from PIL import Image, UnidentifiedImageError

from database import (
    calculate_calories,
    get_nutrition,
    get_recent_predictions,
    initialize_database,
    list_nutrition,
    record_prediction,
    update_nutrition,
)
from inference import (
    load_food_models_and_labels,
    predict_imagenet_top_k,
    predict_top_k,
    select_food_predictions,
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]


st.set_page_config(page_title="Foodie | Food & Calories", page_icon="🍽️")
initialize_database()


@st.cache_resource(show_spinner="Loading Food-101 and produce models...")
def get_model_and_labels():
    return load_food_models_and_labels()


st.title("Food recognition & calorie estimator")
st.write(
    "Upload one food photo, review the model's best matches, and estimate "
    "calories using the portion weight you enter."
)
st.info(
    "Calorie values are approximate reference values per 100 g, not a "
    "laboratory measurement. Actual recipes and preparation methods vary."
)

with st.form("food_recognition_form"):
    uploaded_file = st.file_uploader(
        "Choose a food image",
        type=ALLOWED_IMAGE_TYPES,
        help="Upload one JPG, PNG, or WebP image (maximum 10 MB).",
    )
    portion_grams = st.number_input(
        "Portion weight (grams)",
        min_value=1,
        max_value=5000,
        value=250,
        step=25,
    )
    submitted = st.form_submit_button("Recognize food and estimate calories")

if submitted:
    st.session_state.pop("food_predictions", None)
    st.session_state.pop("food_image", None)
    st.session_state.pop("food_portion_grams", None)
    st.session_state.pop("saved_result", None)
    st.session_state.pop("food_estimate_selection", None)
    if uploaded_file is None:
        st.error("Choose an image before starting recognition.")
    elif uploaded_file.size > MAX_IMAGE_BYTES:
        st.error("Image is larger than 10 MB. Choose a smaller image.")
    else:
        try:
            image = Image.open(io.BytesIO(uploaded_file.getvalue()))
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed the 40-megapixel limit.")
            image.load()
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
            st.error("The uploaded file could not be decoded as an image.")
        except ValueError as error:
            st.error(str(error))
        else:
            try:
                model, labels, general_model = get_model_and_labels()
                food101_predictions = predict_top_k(image, model, labels, top_k=3)
                imagenet_predictions = predict_imagenet_top_k(
                    image, general_model, top_k=5
                )
                predictions, prediction_source = select_food_predictions(
                    food101_predictions, imagenet_predictions
                )
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                st.error(f"Food recognition failed: {error}")
            else:
                st.session_state["food_image"] = image
                st.session_state["food_predictions"] = predictions
                st.session_state["food_portion_grams"] = portion_grams
                st.session_state["prediction_source"] = prediction_source
                st.session_state["food101_alternatives"] = food101_predictions
                st.session_state["imagenet_alternatives"] = imagenet_predictions

if "food_predictions" in st.session_state:
    st.image(
        st.session_state["food_image"],
        caption="Uploaded image",
        use_container_width=True,
    )
    predictions = st.session_state["food_predictions"]
    portion_grams = st.session_state["food_portion_grams"]
    prediction_source = st.session_state.get(
        "prediction_source", "Food-101 dish classifier"
    )
    st.subheader("Recognition results")
    st.caption(f"Recognition source: {prediction_source}")
    if not predictions:
        st.warning("Food not recognised. Please upload another image.")
        st.caption(
            "The models could not confidently agree on a supported food. "
            "No calorie estimate was generated."
        )
        st.caption("Food-101 dish-model guesses (not confirmed):")
        st.dataframe(
            [
                {
                    "Food": label.replace("_", " ").title(),
                    "Confidence": f"{confidence:.1%}",
                }
                for label, confidence in st.session_state.get(
                    "food101_alternatives", []
                )[:3]
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.dataframe(
            [
                {
                    "Food": label.replace("_", " ").title(),
                    "Confidence": f"{confidence:.1%}",
                }
                for label, confidence in predictions
            ],
            hide_index=True,
            use_container_width=True,
        )
    if predictions and prediction_source == "ImageNet produce check":
        with st.expander("Food-101 dish-model guesses"):
            st.caption(
                "Food-101 recognizes dishes, not whole fruit; these are shown "
                "for comparison and may not apply to this image."
            )
            st.dataframe(
                [
                    {
                        "Dish": label.replace("_", " ").title(),
                        "Confidence": f"{confidence:.1%}",
                    }
                    for label, confidence in st.session_state.get(
                        "food101_alternatives", []
                    )
                ],
                hide_index=True,
                use_container_width=True,
            )
    with st.expander("General ImageNet model suggestions"):
        st.dataframe(
            [
                {
                    "Class": label.replace("_", " ").title(),
                    "Confidence": f"{confidence:.1%}",
                }
                for label, confidence in st.session_state.get(
                    "imagenet_alternatives", []
                )[:3]
            ],
            hide_index=True,
            use_container_width=True,
        )
    if predictions:
        prediction_labels = [label for label, _ in predictions]
        available_foods = list(
            dict.fromkeys(
                prediction_labels
                + [record["food_label"] for record in list_nutrition()]
            )
        )
    if predictions:
        selected_label = st.selectbox(
            "Food used for calorie estimate",
            options=available_foods,
            format_func=lambda label: label.replace("_", " ").title(),
            key="food_estimate_selection",
        )
        selected_confidence = dict(predictions).get(selected_label)
        nutrition = get_nutrition(selected_label)
        if nutrition is None:
            st.error(
                "No nutrition record exists for this food. Add it to the "
                "local nutrition database before estimating calories."
            )
        else:
            estimated_kcal = calculate_calories(
                float(portion_grams), float(nutrition["kcal_per_100g"])
            )
            st.metric(
                "Estimated calories",
                f"{estimated_kcal:.0f} kcal",
                help=(
                    f"{portion_grams} g × "
                    f"{nutrition['kcal_per_100g']:.0f} kcal / 100 g"
                ),
            )
            confidence_note = (
                f"{selected_confidence:.1%} model confidence"
                if selected_confidence is not None
                else "manually selected"
            )
            st.caption(
                f"{selected_label.replace('_', ' ').title()} · {confidence_note} · "
                f"{nutrition['kcal_per_100g']:.0f} kcal per 100 g"
            )
            if selected_confidence is not None and selected_confidence < 0.5:
                st.warning(
                    "The model is uncertain. Correct the food choice above before "
                    "using this calorie estimate."
                )
            current_result = (selected_label, selected_confidence, portion_grams)
            if st.button("Save result to history"):
                record_prediction(
                    selected_label,
                    selected_confidence or 0.0,
                    float(portion_grams),
                    estimated_kcal,
                )
                st.session_state["saved_result"] = current_result
            if st.session_state.get("saved_result") == current_result:
                st.success("Result saved. The uploaded image is not stored.")

with st.expander("Nutrition database"):
    st.caption(
        "Edit the reference kcal per 100 g for supported dishes and produce. "
        "Changes are stored in the local SQLite database."
    )
    nutrition_records = list_nutrition()
    if nutrition_records:
        food_labels = [record["food_label"] for record in nutrition_records]
        selected_food = st.selectbox(
            "Food to edit",
            options=food_labels,
            format_func=lambda label: label.replace("_", " ").title(),
        )
        current_record = get_nutrition(selected_food)
        with st.form("nutrition_update_form"):
            updated_kcal = st.number_input(
                "Reference calories (kcal per 100 g)",
                min_value=1.0,
                max_value=1000.0,
                value=float(current_record["kcal_per_100g"]),
                step=1.0,
            )
            update_submitted = st.form_submit_button("Update nutrition value")
        if update_submitted:
            update_nutrition(selected_food, updated_kcal)
            st.success("Nutrition value updated.")

with st.expander("Recent saved results"):
    recent_predictions = get_recent_predictions()
    if recent_predictions:
        st.dataframe(
            [
                {
                    "Food": row["food_label"].replace("_", " ").title(),
                    "Confidence": (
                        f"{row['confidence']:.1%}"
                        if row["confidence"] > 0
                        else "Manual selection"
                    ),
                    "Portion (g)": row["portion_grams"],
                    "Estimated kcal": row["estimated_kcal"],
                    "Saved at (UTC)": row["created_at"],
                }
                for row in recent_predictions
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("No results saved yet.")
