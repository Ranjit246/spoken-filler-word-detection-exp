"""Check that no UUID appears in more than one split.

Filenames look like:
  <uuid>_<timestamp>_<offset>_<aug_tag>.wav
e.g. cbddb711-71d8-471b-98d9-fd6953f8ad91_1776688806_005212_aug1_noise.wav

If the same UUID appears in both train and val (or test), the four
augmentations of one source clip are scattered across splits and every
metric we report is inflated by memorization.
"""

from __future__ import annotations

import os
import re
from collections import Counter

import pandas as pd

DATASET_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/dataset"
UUID_RE = re.compile(r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_")


def uuid_from_path(path: str) -> str:
    fname = os.path.basename(path)
    m = UUID_RE.match(fname)
    if not m:
        raise ValueError(f"could not extract UUID from {fname!r}")
    return m.group(1)


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATASET_DIR, f"{name}.csv"))
    df["uuid"] = df["path"].map(uuid_from_path)
    df["split"] = name
    return df


def main() -> None:
    splits = {name: load_split(name) for name in ("train", "val", "test")}

    print("=" * 60)
    print("Per-split summary")
    print("=" * 60)
    for name, df in splits.items():
        n_rows = len(df)
        n_uuids = df["uuid"].nunique()
        per_label = df.groupby("label").size().to_dict()
        rows_per_uuid = Counter(df.groupby("uuid").size().values)
        print(
            f"{name:5s}  rows={n_rows:6d}  uuids={n_uuids:6d}  labels={per_label}  "
            f"rows_per_uuid={dict(sorted(rows_per_uuid.items()))}"
        )

    all_df = pd.concat(splits.values(), ignore_index=True)
    uuid_to_splits = all_df.groupby("uuid")["split"].agg(lambda s: tuple(sorted(set(s))))

    cross = uuid_to_splits[uuid_to_splits.map(len) > 1]

    print()
    print("=" * 60)
    print("Cross-split UUID leakage check")
    print("=" * 60)
    if cross.empty:
        print("OK: no UUID appears in more than one split.")
    else:
        print(f"LEAK: {len(cross)} UUID(s) appear in multiple splits.")
        leak_combos = Counter(cross.values)
        for combo, n in sorted(leak_combos.items(), key=lambda x: -x[1]):
            print(f"  {combo}: {n} uuids")
        print()
        print("First 5 leaking UUIDs and where they appear:")
        for uid, combo in list(cross.items())[:5]:
            rows = all_df[all_df["uuid"] == uid][["split", "path", "label"]]
            print(f"  uuid={uid}  splits={combo}")
            for _, r in rows.iterrows():
                print(f"    [{r['split']:5s}] label={r['label']} {r['path']}")

    print()
    print("=" * 60)
    print("Label/UUID consistency (a UUID should have a single label)")
    print("=" * 60)
    uuid_label_var = all_df.groupby("uuid")["label"].nunique()
    inconsistent = uuid_label_var[uuid_label_var > 1]
    if inconsistent.empty:
        print("OK: every UUID has a single label across all its rows.")
    else:
        print(f"WARN: {len(inconsistent)} UUID(s) carry more than one label.")
        for uid in list(inconsistent.index)[:5]:
            rows = all_df[all_df["uuid"] == uid][["split", "path", "label"]]
            print(f"  uuid={uid}")
            for _, r in rows.iterrows():
                print(f"    [{r['split']:5s}] label={r['label']} {r['path']}")


if __name__ == "__main__":
    main()
