import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import config


def get_dataset_path():
    with open(config.PATH_FILE) as f:
        return f.read().strip()


def find_csv(path):
    csvs = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
    print("CSV files :", csvs)
    train_csvs = [c for c in csvs if "train" in os.path.basename(c).lower()]
    return train_csvs[0] if train_csvs else csvs[0]


def build_image_index(path):
    images = glob.glob(os.path.join(path, "**", "*.jpg"), recursive=True)
    print("Total images mili:", len(images))
    return {os.path.splitext(os.path.basename(p))[0]: p for p in images}


def load_metadata():
    path = get_dataset_path()
    df = pd.read_csv(find_csv(path))
    print("CSV columns:", list(df.columns))
       
    if "isic_id" in df.columns:
        df = df.rename(columns={"isic_id": "image_name"})

    # Label encoding (report: LabelEncoder) → benign=0, malignant=1
    le = LabelEncoder()
    if "benign_malignant" in df.columns:
        df["label"] = le.fit_transform(df["benign_malignant"])
    else:
        df["label"] = le.fit_transform(df["target"])

    index = build_image_index(path)
    df["image_path"] = df["image_name"].map(index)
    df = df.dropna(subset=["image_path"]).reset_index(drop=True)
    return df


def create_split():
    df = load_metadata()
    print("\nLabels in whole dataset:")
    print(df["label"].value_counts())

    
    sample, _ = train_test_split(
        df, train_size=config.SAMPLE_SIZE,
        stratify=df["label"], random_state=config.RANDOM_STATE
    )

    
    train_df, test_df = train_test_split(
        sample, test_size=config.TEST_SIZE,
        stratify=sample["label"], random_state=config.RANDOM_STATE
    )
    train_df = train_df.assign(split="train")
    test_df = test_df.assign(split="test")

    split_df = pd.concat([train_df, test_df])
    split_df[["image_name", "image_path", "label", "split"]].to_csv(
        config.SPLIT_FILE, index=False
    )

    print("\nTrain:", len(train_df), "| malignant:", train_df["label"].sum())
    print("Test :", len(test_df), "| malignant:", test_df["label"].sum())
    print("Split save :", config.SPLIT_FILE)


if __name__ == "__main__":
    create_split()