"""Shared notebook helpers: inputs, progress, splits, statistics and export."""

import json
import pickle
import tarfile
from urllib.request import urlretrieve
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split


def to_lowercase(frame):
    frame.columns = frame.columns.str.lower()
    for col in frame.select_dtypes(include="object"):
        frame[col] = frame[col].str.lower()


def get_dynamic_format(frame, col_time, vocabulary):
    dynamic = frame[[col_time, "value", "label"]].copy()
    dynamic.columns = ["time", "value", "label"]
    dynamic["label"] = dynamic["label"].map(vocabulary["label"])
    return dynamic


def split_records(records, parent=lambda rid: rid):
    ids = list({parent(rid) for rid in records})
    try:
        ids.sort(key=lambda rid: (0, int(rid)))
    except (TypeError, ValueError):
        ids.sort(key=str)
    seen, test = train_test_split(ids, train_size=0.8, random_state=42, shuffle=True)
    train, val = train_test_split(seen, train_size=0.75, random_state=42, shuffle=False)
    where = {
        rid: split
        for split, part in (("train", train), ("val", val), ("test", test))
        for rid in part
    }
    result = {"train": {}, "val": {}, "test": {}}
    for rid, record in records.items():
        result[where[parent(rid)]][rid] = record
    return result


def fit_statistics(frame, vocabulary, label_column):
    discrete = set(vocabulary["discrete_static_labels"]) | set(
        vocabulary["discrete_dynamic_labels"]
    )
    selected = frame[~frame[label_column].isin(discrete)]
    stats = selected.groupby(label_column)["value"].describe()[["mean", "std", "min", "max"]]
    stats.insert(0, "label_map", stats.index.map(vocabulary["label"]))
    return stats.sort_values("label_map").reset_index()


def save_records(folder, records, vocabulary, stats):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "records.pkl").open("wb") as handle:
        pickle.dump(records, handle, protocol=pickle.HIGHEST_PROTOCOL)
    (folder / "vocabulary.json").write_text(json.dumps(vocabulary, indent=2) + "\n")
    stats.to_csv(folder / "stats.csv", index=False)
    print(f"Saved {folder}: " + str({split: len(part) for split, part in records.items()}))


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        print(f"Downloading {destination.name}")
        temporary = destination.with_name(destination.name + ".part")
        urlretrieve(url, temporary)
        temporary.replace(destination)


def public_inputs(dataset, raw, classification):
    if dataset == "activity":
        download(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00196/ConfLongDemo_JSI.txt",
            raw / "ConfLongDemo_JSI.txt",
        )
    elif dataset == "ushcn":
        download(
            "https://raw.githubusercontent.com/usail-hkust/t-PatchGNN/main/data/ushcn/raw/small_chunked_sporadic.csv",
            raw / "small_chunked_sporadic.csv",
        )
    elif dataset == "physionet":
        base = "https://physionet.org/files/challenge-2012/1.0.0/"
        for subset in ("a", "b", "c"):
            if not (raw / f"set-{subset}").is_dir():
                archive = raw / f"set-{subset}.tar.gz"
                download(base + archive.name, archive)
                with tarfile.open(archive) as handle:
                    for member in handle.getmembers():
                        target = (raw / member.name).resolve()
                        if (
                            not target.is_relative_to(raw.resolve())
                            or member.issym()
                            or member.islnk()
                        ):
                            raise ValueError("Unsafe archive member")
                    handle.extractall(raw, filter="data")
            if classification:
                download(base + f"Outcomes-{subset}.txt", raw / f"Outcomes-{subset}.txt")


class notebook_tqdm(tqdm):
    """Update one notebook display; only its final state is saved, without widgets."""

    def __init__(self, *args, **kwargs):
        self._display_handle = None
        super().__init__(*args, **kwargs)

    def display(self, msg=None, pos=None):
        from IPython.display import display

        content = {"text/plain": str(self) if msg is None else msg}
        if self._display_handle is None:
            self._display_handle = display(content, raw=True, display_id=True)
        else:
            self._display_handle.update(content, raw=True)
