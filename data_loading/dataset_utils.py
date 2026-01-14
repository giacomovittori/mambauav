import pathlib
import random
import re
from typing import List, Tuple, Dict, Optional, Union
import logging
import matplotlib
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import os
import torch
from torch.utils.data import IterableDataset, DataLoader

matplotlib.use("TkAgg")
logger = logging.getLogger(__name__)


def remove_white_frame(image: tf.Tensor, threshold: float = 0.95) -> tf.Tensor:
    """ Removes the white frame from an image tensor by converting the image to grey scale to create a mask of white pixels.
    On a 0 -> 1 scaled image white pixels are represented by near to 1 value. A mask is created marking by 1 the pixels
    less than the threshold and by 0 the near to white pixels. Then the coordinates of the bounding are retrieved and
    the image is cropped.

    Args:
        image (tf.Tensor): Tensor image of size [height, width, channels].
        threshold (float): Threshold to remove white pixels.

    Returns
        tf.Tensor: Cropped image tensor.
    """
    # Convert image to grayscale
    gray = tf.image.rgb_to_grayscale(image)

    # Create a mask of white areas
    mask = tf.where(gray < threshold, 1.0, 0.0)

    # Find bounding box coordinates
    mask = tf.reduce_max(mask, axis=-1)  # remove the last dimension
    rows = tf.reduce_max(mask, axis=1)  # max along width
    cols = tf.reduce_max(mask, axis=0)  # max along height
    row_start = tf.argmax(rows, output_type=tf.int32)  # first non-white row
    row_end = tf.shape(rows)[0] - tf.argmax(tf.reverse(rows, axis=[0]), output_type=tf.int32)  # last non-white row
    col_start = tf.argmax(cols, output_type=tf.int32)  # first non-white column
    col_end = tf.shape(cols)[0] - tf.argmax(tf.reverse(cols, axis=[0]), output_type=tf.int32)  # last non-white column

    return image[row_start:row_end, col_start:col_end, :]


def load_and_preprocess_image(image_path: str,
                              resize: Tuple[int, int] = (224, 224),
                              normalization: bool = False) -> tf.Tensor:
    """Loads an image from file, decodes it as JPEG, remove white frames, normalizes pixel values and resize it.

    Args:
        image_path (str): Path to the image file.
        resize (Tuple[int, int], optional): Target size for the image in the format (height, width).
            Defaults to (224,224).
        normalization (bool, optional): Whether to normalize the image. Defaults to False.

    Returns:
        tf.Tensor: Preprocessed image tensor with shape (height, width, 3).
    """
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.cast(image, tf.float32) / 255.0  # normalization to [0,1]
    image = remove_white_frame(image)  # remove white frames
    if not normalization:
        image *= 255
    image = tf.image.resize(image, resize)  # resize spectrogram_images
    return image


def label_to_index_dictionary(data_root: str,
                              exclude_multiple: bool = False) -> Dict:
    """Return a dictionary to map from real name class to index

    Args:
        - data_root: root directory of dataset
        - exclude_multiple: whether to exclude multiple class (2_bird_heli) or not
    Returns:
         A dictionary to map from real name class to index
        """
    data_root = pathlib.Path(data_root)

    # exclude 2_bird_heli if requested
    all_image_paths = [str(path) for path in data_root.glob('*/*') if
                       not (exclude_multiple and pathlib.Path(path).parent.name.startswith('2_bird_heli'))]
    label_names = sorted(set(pathlib.Path(path).parent.name for path in all_image_paths))
    return {name: index for index, name in enumerate(label_names)}


def extract_index(filename: str) -> int:
    """Extract last integer number found in filename.

    Args:
        filename (str): filename to extract last integer number from.

    Returns:
        int: last integer number found in filename.
    """
    numbers = re.findall(r'(\d+)', filename)
    return int(numbers[-1]) if numbers else -1


def retrieve_aligned_image_paths(spectrogram_root: str,
                                 scalogram_root: str,
                                 seed: int = 123,
                                 shuffle: bool = True,
                                 exclude_multiple: bool = False) -> Tuple[
    Tuple[List[str], List[int]], Tuple[List[str], List[int]]]:
    """Loads and aligns pairs of image paths from spectrogram_images and scalogram_images directories.

    For each matching subdirectory (e.g., 1_bird, 2_bird_heli, etc.), aligns files based on the
    numerical index in the filenames (e.g., figure5.jpg and bird5.jpg).

    Args:
        spectrogram_root (str): Root path to the spectrogram image folders.
        scalogram_root (str): Root path to the scalogram image folders.
        seed (int): Random seed for reproducible shuffling. Defaults to 123.
        shuffle (bool): Whether to shuffle the aligned lists. Defaults to True.
        exclude_multiple(bool): Whether to exclude 2_bird_heli class. Defaults to False.

    Returns:
        Two tuples containing (spectrogram_path, spectrogram_labels), (scalogram_path, scalogram_labels)
    """
    spectrogram_root = pathlib.Path(spectrogram_root)
    scalogram_root = pathlib.Path(scalogram_root)

    aligned_pairs = []

    # Explore classes
    for spectrogram_subfolder in sorted(spectrogram_root.iterdir()):
        if not spectrogram_subfolder.is_dir():
            continue

        scalogram_subfolder = scalogram_root / spectrogram_subfolder.name  # remove name
        if not scalogram_subfolder.exists():
            logger.warning(f"Missing matching folder for {spectrogram_subfolder.name} in scalogram root.")
            continue

        # Sort by file number
        spectrogram_files = sorted(spectrogram_subfolder.glob('*.jpg'), key=lambda p: extract_index(p.name))
        logger.info(msg=f'Retrieved {len(spectrogram_files)} spectrogram paths from {spectrogram_subfolder.name}')
        scalogram_files = sorted(scalogram_subfolder.glob('*.jpg'), key=lambda p: extract_index(p.name))
        logger.info(msg=f'Retrieved {len(scalogram_files)} scalogram paths from {scalogram_subfolder.name}')

        for spectrogram, scalogram in zip(spectrogram_files, scalogram_files):
            aligned_pairs.append((spectrogram, scalogram))

    if shuffle:
        random.seed(seed)
        random.shuffle(aligned_pairs)

    # Images paths
    spectrogram_paths = [str(pair[0]) for pair in aligned_pairs if
                         not (exclude_multiple and pathlib.Path(pair[0]).parent.name.startswith('2_bird_heli'))]
    scalogram_paths = [str(pair[1]) for pair in aligned_pairs]

    # Labels
    name_dictionary = label_to_index_dictionary(str(spectrogram_root), exclude_multiple=exclude_multiple)

    spectrogram_labels = [name_dictionary[pathlib.Path(path).parent.name] for path in spectrogram_paths]
    scalogram_labels = [name_dictionary[pathlib.Path(path).parent.name] for path in scalogram_paths]

    return (spectrogram_paths, spectrogram_labels), (scalogram_paths, scalogram_labels)



def create_aligned_datasets(spectrogram_root: str,
                            scalogram_root: str,
                            train_ratio: float = 0.8,
                            test_ratio: float = 0.2,
                            val_ratio: Optional[float] = None,
                            resize: Tuple[int, int] = (1050, 1400),
                            batch_size: Optional[int] = None,
                            shuffle: bool = True,
                            exclude_multiclass: bool = False,
                            normalization: bool = False,
                            seed: int = 123,
                            pytorch: bool = False,
                            verbose: bool = True) -> Tuple[Dict, Dict]:
    """Creates aligned spectrogram and scalogram tf datasets.

    Args:
        spectrogram_root(str): Directory where spectrograms are stored.
        scalogram_root(str): Directory where scalograms are stored.
        train_ratio(float): The proportion of the dataset to include in the train split.
        test_ratio(float): The proportion of the dataset to include in the test split.
        val_ratio(Optional[float]): The proportion of the dataset to include in the validation split. Defaults to None.
        resize(Tuple[int, int], optional): Target size for the spectrogram_images in the format (height, width).
        batch_size(int): Batch size. Defaults to None.
        shuffle(bool): Whether to shuffle the list of image paths. Defaults to True.
        exclude_multiclass(bool): Whether to exclude '1_bird+2_Blade_rotor' classes.
        normalization (bool): Whether to normalize the image from [0,255] to [0,1]. Defaults to False.
        seed(int): Seed for reproducible shuffling. Defaults to 123.
        pytorch (bool): Whether to return pytorch dataset. Defaults to False.
        verbose(bool): logging information to check if the datasets are aligned. Defaults to True.

    Returns:
        Tuple[Dict, Dict]: Two dictionaries (keys: 'train', 'val', 'test') containing training, test and validation
        datasets.

    Raises:
        ValueError: If the sum of train, validation and test ratio is not equal to 1.
    """

    # Validate ratio sum
    total_ratio = train_ratio + test_ratio if val_ratio is None else train_ratio + val_ratio + test_ratio
    if not abs(total_ratio - 1.0) < 1e-6:
        raise ValueError("Train, validation, and test ratios must sum to 1.")

    # Retrieve paths
    spectrogram_data, scalogram_data = retrieve_aligned_image_paths(spectrogram_root=spectrogram_root,
                                                                    scalogram_root=scalogram_root,
                                                                    shuffle=shuffle,
                                                                    exclude_multiple=exclude_multiclass,
                                                                    seed=seed)
    spectrogram_paths, spectrogram_labels = spectrogram_data
    scalogram_paths, scalogram_labels = scalogram_data
    total_spectrogram = len(spectrogram_paths)
    total_scalogram = len(scalogram_paths)

    # Split indices
    def split_dataset(paths: List[str], labels: List[int], total: int) -> Tuple:
        train_end = int(train_ratio * total)
        val_end = train_end + int(val_ratio * total) if val_ratio else train_end

        train_data = (paths[:train_end], labels[:train_end])
        val_data = (paths[train_end:val_end], labels[train_end:val_end]) if val_ratio else None
        test_data = (paths[val_end:], labels[val_end:]) if val_ratio else (paths[train_end:], labels[train_end:])
        return train_data, val_data, test_data

    train_spectrogram, val_spectrogram, test_spectrogram = split_dataset(spectrogram_paths, spectrogram_labels,
                                                                         total_spectrogram)
    train_scalogram, val_scalogram, test_scalogram = split_dataset(scalogram_paths, scalogram_labels, total_scalogram)

    def build_dataset(paths: List[str], labels: List[int], pytorch: bool = False) -> tf.data.Dataset:
        path_ds = tf.data.Dataset.from_tensor_slices(paths)
        label_ds = tf.data.Dataset.from_tensor_slices(tf.cast(labels, tf.int64))
        image_ds = path_ds.map(
            lambda p: load_and_preprocess_image(p, resize=resize, normalization=normalization),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        dataset = tf.data.Dataset.zip((image_ds, label_ds))
        if pytorch:
            return dataset
        return dataset.batch(batch_size) if batch_size else dataset

    # Build datasets
    spectrogram_ds = {'train': build_dataset(*train_spectrogram, pytorch=pytorch),
                      'val': build_dataset(*val_spectrogram, pytorch=pytorch) if val_spectrogram else None,
                      'test': build_dataset(*test_spectrogram, pytorch=pytorch)}

    scalogram_ds = {'train': build_dataset(*train_scalogram, pytorch=pytorch),
                    'val': build_dataset(*val_scalogram, pytorch=pytorch) if val_scalogram else None,
                    'test': build_dataset(*test_scalogram, pytorch=pytorch)}

    # Logging
    logger.info(
        f"Spectrogram Dataset split - Train: {len(train_spectrogram[0])}, "
        f"{'Validation: ' + str(len(val_spectrogram[0])) + ', ' if val_spectrogram else ''}"
        f"Test: {len(test_spectrogram[0])}, Total: {total_spectrogram}"
    )
    logger.info(
        f"Scalogram Dataset split - Train: {len(train_scalogram[0])}, "
        f"{'Validation: ' + str(len(val_scalogram[0])) + ', ' if val_scalogram else ''}"
        f"Test: {len(test_scalogram[0])}, Total: {total_scalogram}"
    )
    if verbose:
        logger.info(
            f"Spectrogram first 5 paths: {spectrogram_paths[:5]}")
        logger.info(
            f"Scalogram first 5 paths: {scalogram_paths[:5]} \n")

    if pytorch:
        from torch.utils.data import IterableDataset, DataLoader

        class TFIterable(IterableDataset):
            def __init__(self, tf_dataset: tf.data.Dataset, batch_size: Optional[int]):
                super().__init__()
                self.tf_dataset = tf_dataset
                self.batch_size = batch_size

            def __iter__(self):
                ds = self.tf_dataset
                if self.batch_size:
                    ds = ds.batch(self.batch_size)

                for img, lbl in tfds.as_numpy(ds):
                    # img: (H,W,C) oppure (B,H,W,C)
                    t_img = torch.as_tensor(img).float()

                    if t_img.ndim == 3:
                        t_img = t_img.permute(2, 0, 1).contiguous()  # (C,H,W)
                    else:
                        t_img = t_img.permute(0, 3, 1, 2).contiguous()  # (B,C,H,W)

                    # lbl può essere numpy.int64 (scalare) o ndarray: as_tensor gestisce entrambi
                    t_lbl = torch.as_tensor(lbl, dtype=torch.long)
                    yield t_img, t_lbl

        def to_loader(ds: Optional[tf.data.Dataset]) -> Optional[DataLoader]:
            if ds is None:
                return None
            it = TFIterable(ds, batch_size=batch_size)
            # batch_size=None perché batching lo gestisce TFIterable (se batch_size è settato)
            return DataLoader(it, batch_size=None)

        spectrogram_loader = {k: to_loader(v) for k, v in spectrogram_ds.items()}
        scalogram_loader = {k: to_loader(v) for k, v in scalogram_ds.items()}
        return spectrogram_loader, scalogram_loader

    return spectrogram_ds, scalogram_ds

if __name__ == '__main__':
    DATASETS = {
        "spectrogram": "/Users/jackvittori/Desktop/uav-classification/spectrogram_images",
        "scalogram": "/Users/jackvittori/Desktop/uav-classification/scalogram_images"
    }

    spec_ds, scal_ds = create_aligned_datasets(
        spectrogram_root=DATASETS['spectrogram'],
        scalogram_root=DATASETS['scalogram'],
        train_ratio=0.8, val_ratio=0.1, test_ratio=0.1,
        resize=(224, 224), batch_size=64,
        shuffle=True,
        exclude_multiclass=False,
        seed=123,
        verbose=False,
        pytorch=True
    )

    print(type(spec_ds['train']))

    import matplotlib.pyplot as plt

    loader = spec_ds['train']
    print("DataLoader batch_size:", loader.batch_size)
    x, y = next(iter(loader))
    print("min:", x.min().item(), "max:", x.max().item())
    print("x shape:", x.shape, "y:", y, "y shape:", y.shape)

    img = x.permute(1, 2, 0).cpu().numpy() if x.ndim == 3 else x[0].permute(1, 2, 0).cpu().numpy()
    lab = y.item() if y.ndim == 0 else y[0].item()

    plt.imshow(img.astype("uint8"))
    plt.title(f"Label: {lab}")
    plt.axis("off")
    plt.show()

    device = torch.device("mps")
    import torch.nn as nn
    import torch.optim as optim

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    train_loader = spec_ds["train"]
    val_loader = spec_ds["val"]
    test_loader = spec_ds["test"]

    num_classes = len(label_to_index_dictionary(DATASETS["spectrogram"], exclude_multiple=False))
    print("num_classes:", num_classes)


    # Simple model
    class SmallCNN(nn.Module):
        def __init__(self, num_classes: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            return self.net(x)


    model = SmallCNN(num_classes).to(device)

    # loss + optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)


    # accuracy
    @torch.no_grad()
    def accuracy_from_logits(logits, y):
        preds = logits.argmax(dim=-1)
        return (preds == y).float().mean().item()

    #TRAIN LOOP
    from tqdm import tqdm
    def train_one_epoch(model, loader, optimizer, criterion, device):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        steps = 0

        pbar = tqdm(loader, desc="Train", leave=False)

        for x, y in pbar:
            if x.ndim == 3:
                x = x.unsqueeze(0)
            if y.ndim == 0:
                y = y.unsqueeze(0)

            x = x.to(device)
            y = y.to(device)

            x = x / 255.0

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            acc = (logits.argmax(dim=-1) == y).float().mean().item()

            total_loss += loss.item()
            total_acc += acc
            steps += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

        return total_loss / steps, total_acc / steps

    # Evaluation
    @torch.no_grad()
    def evaluate(model, loader, criterion, device, split_name="Val"):
        if loader is None:
            return None, None

        model.eval()
        total_loss = 0.0
        total_acc = 0.0
        steps = 0

        pbar = tqdm(loader, desc=split_name, leave=False)

        for x, y in pbar:
            if x.ndim == 3:
                x = x.unsqueeze(0)
            if y.ndim == 0:
                y = y.unsqueeze(0)

            x = x.to(device)
            y = y.to(device)
            x = x / 255.0

            logits = model(x)
            loss = criterion(logits, y)
            acc = (logits.argmax(dim=-1) == y).float().mean().item()

            total_loss += loss.item()
            total_acc += acc
            steps += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

        return total_loss / steps, total_acc / steps


    # RUN
    epochs = 5
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        va_loss, va_acc = evaluate(
            model, val_loader, criterion, device, split_name="Val"
        )

        if va_loss is None:
            print(f"Train loss {tr_loss:.4f} | Train acc {tr_acc:.4f}")
        else:
            print(
                f"Train loss {tr_loss:.4f} | Train acc {tr_acc:.4f} | "
                f"Val loss {va_loss:.4f} | Val acc {va_acc:.4f}"
            )

    # Test
    te_loss, te_acc = evaluate(
        model, test_loader, criterion, device, split_name="Test"
    )
    print(f"\nTest loss {te_loss:.4f} | Test acc {te_acc:.4f}")