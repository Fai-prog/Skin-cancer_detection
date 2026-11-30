import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import config
from data_loader import load_metadata


def sample_by_patient(df, target_size, seed):
    """Pick whole patients at random until we reach the target number of images."""
    counts = df.groupby("patient_id").size()
    rng = np.random.default_rng(seed)
    patients = rng.permutation(counts.index.to_numpy())   # returns a new shuffled copy

    selected, total = [], 0
    for p in patients:
        selected.append(p)
        total += counts[p]
        if total >= target_size:
            break
    return df[df["patient_id"].isin(selected)].reset_index(drop=True)


def group_split(df, n_splits, seed):
    """Split so that no patient appears on both sides, keeping label ratio similar."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    big_idx, small_idx = next(sgkf.split(df, df["label"], groups=df["patient_id"]))
    return df.iloc[big_idx].reset_index(drop=True), df.iloc[small_idx].reset_index(drop=True)


def create_advanced_split():
    df = load_metadata()
    df = df.dropna(subset=["patient_id"])

    # 1. Patient-based sample of about 6000 images
    sample = sample_by_patient(df, config.ADV_SAMPLE_SIZE, config.RANDOM_STATE)
    print(f"\nSampled {len(sample)} images from {sample['patient_id'].nunique()} patients")

    # 2. Test = 20% of the sample (1 out of 5 folds)
    train_val, test = group_split(sample, n_splits=5, seed=config.RANDOM_STATE)

    # 3. Validation = 25% of the remaining 80% -> 20% of total
    train, val = group_split(train_val, n_splits=4, seed=config.RANDOM_STATE)

    # 4. Safety check: no patient should appear in two splits
    tr, va, te = set(train["patient_id"]), set(val["patient_id"]), set(test["patient_id"])
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te), "Patient leakage!"
    print("No patient overlap between train, validation and test ✅")

    # 5. Save the split
    train = train.assign(split="train")
    val = val.assign(split="val")
    test = test.assign(split="test")
    split_df = pd.concat([train, val, test])
    split_df[["image_name", "patient_id", "image_path", "label", "split"]].to_csv(
        config.ADV_SPLIT_FILE, index=False
    )

    # 6. Summary
    print("\nSplit summary:")
    for name, part in [("Train", train), ("Val", val), ("Test", test)]:
        print(f"{name:5}: {len(part):5} images | {part['patient_id'].nunique():4} patients"
              f" | malignant: {part['label'].sum()}")
    print("\nSaved to:", config.ADV_SPLIT_FILE)


if __name__ == "__main__":
    create_advanced_split()