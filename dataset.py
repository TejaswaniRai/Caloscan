"""Optional Food-101 dataset access for training and evaluation workflows."""

from datasets import load_dataset

DATASET_ID = "ethz/food101"


def load_food101_dataset(split: str | None = None):
    """Load Food-101, optionally selecting the train or validation split.

    Loading the full dataset downloads about 5 GB. The prediction app does not
    need this download because it uses the pretrained Food-101 model.
    """
    if split is not None and split not in {"train", "validation"}:
        raise ValueError("split must be 'train', 'validation', or None")
    if split is None:
        return load_dataset("ethz/food101")
    return load_dataset("ethz/food101", split=split)
