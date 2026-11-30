import math
import numpy as np
import tensorflow as tf
from preprocess import load_image


class ImageBatchGenerator(tf.keras.utils.Sequence):
    """Loads images batch by batch so all images are not held in memory."""

    def __init__(self, df, batch_size, img_size, shuffle=False, **kwargs):
        super().__init__(**kwargs)
        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        if self.shuffle:
            self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.df) / self.batch_size)

    def __getitem__(self, idx):
        batch = self.df.iloc[idx * self.batch_size:(idx + 1) * self.batch_size]
        X = np.stack([load_image(p, self.img_size) for p in batch["image_path"]])
        y = batch["label"].values.astype("float32")
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            self.df = self.df.sample(frac=1).reset_index(drop=True)