'''
data_cleaning.py

The current FMNIST data available also contains the letters. We only want the numbers. To that end, we write a small function to only have the digits.
'''

import numpy as np
from pathlib import Path

### Paths
DATA = Path(__file__).resolve().parent.parent / "data"

def data_cleaning():
    '''
        Given the entire FMNIST dataset, pre-split into train and test, only keep the digits.
    '''
    train = np.load(DATA / "train_data.npy", allow_pickle=True)
    test = np.load(DATA / "test_data.npy", allow_pickle=True)

    def filter_digits(dataset):
        all_images = []
        all_labels = []

        for client in dataset:
            images = np.array(client["images"])
            labels = np.array(client["labels"])

            mask = (labels >= 0) & (labels <= 9)

            all_images.append(images[mask])
            all_labels.append(labels[mask])

        return np.concatenate(all_images), np.concatenate(all_labels)

    train_images, train_labels = filter_digits(train)
    test_images, test_labels = filter_digits(test)
    
    print("Training images:", train_images.shape)
    print("Training labels:", train_labels.shape)
    print("Unique labels:", np.unique(train_labels))

    
    return train_images, train_labels, test_images, test_labels
