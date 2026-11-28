"""Loading and cleaning the viewing-session file.

The xlsx has one row per viewing session and one title per cell (no header,
ragged rows). Titles are messy: inconsistent casing, trailing spaces, typos and
a handful of tokens with grocery words glued on ("whole wheat Star Wars ...",
"nonfat The Intouchables"). See docs/report.md, section 2, for why I think
those are there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
RAW_XLSX = ROOT / "data" / "raw" / "Netflix_Movie_Recommendation.xlsx"
TITLES_CSV = ROOT / "data" / "titles.csv"

# raw token (after strip) -> canonical title.  Anything not listed here is kept
# as-is and must exist in data/titles.csv.
ALIASES = {
    "inception": "Inception",
    "psycho": "Psycho",
    "coco": "Coco",
    "crimes of grindelwald": "Fantastic Beasts: The Crimes of Grindelwald",
    "Game of thrones": "Game of Thrones",
    "Prision Break": "Prison Break",
    "Comedy nights with Kapil": "Comedy Nights with Kapil",
    "The Lord of the rings": "The Lord of the Rings",
    # grocery residue
    "whole wheat Star Wars: Episode V - The Empire Strikes Back": "Star Wars: Episode V - The Empire Strikes Back",
    "extra dark The Silence of the Lambs": "The Silence of the Lambs",
    "The Silence of the Lambs bread": "The Silence of the Lambs",
    "nonfat The Intouchables": "The Intouchables",
    "hand The Lives of Others": "The Lives of Others",
    "sLéon: The Professionalpoo": "Léon: The Professional",
}

# Can't tell which title this was meant to be (two titles fused), so it's dropped.
DROP = {"The Green Mile Whiplash"}


def read_raw(path: Path | str = RAW_XLSX) -> list[list[str]]:
    df = pd.read_excel(path, header=None, dtype=object)
    rows = []
    for row in df.itertuples(index=False):
        rows.append([str(v) for v in row if isinstance(v, str) and v.strip()])
    return rows


def clean_title(token: str) -> str | None:
    t = " ".join(token.split())  # also collapses double spaces
    if t in DROP:
        return None
    return ALIASES.get(t, t)


def clean_sessions(raw_rows: list[list[str]]) -> list[list[str]]:
    sessions = []
    for row in raw_rows:
        seen = []
        for tok in row:
            t = clean_title(tok)
            if t is not None and t not in seen:
                seen.append(t)
        if seen:
            sessions.append(seen)
    return sessions


def load_titles(path: Path | str = TITLES_CSV) -> pd.DataFrame:
    meta = pd.read_csv(path)
    meta["genres"] = meta["genres"].str.split("|")
    return meta.set_index("title")


@dataclass
class Dataset:
    sessions: list[list[str]]
    items: list[str]
    meta: pd.DataFrame
    item_index: dict = field(init=False)

    def __post_init__(self):
        self.item_index = {t: i for i, t in enumerate(self.items)}

    @property
    def n_items(self):
        return len(self.items)

    def to_matrix(self, sessions=None) -> sp.csr_matrix:
        """Binary session x item matrix."""
        sessions = self.sessions if sessions is None else sessions
        rows, cols = [], []
        for r, s in enumerate(sessions):
            for t in s:
                rows.append(r)
                cols.append(self.item_index[t])
        data = np.ones(len(rows), dtype=np.float32)
        return sp.csr_matrix((data, (rows, cols)), shape=(len(sessions), self.n_items))

    def encode(self, titles) -> list[int]:
        return [self.item_index[t] for t in titles]


def load_dataset(xlsx=RAW_XLSX, titles_csv=TITLES_CSV) -> Dataset:
    sessions = clean_sessions(read_raw(xlsx))
    meta = load_titles(titles_csv)
    unknown = {t for s in sessions for t in s} - set(meta.index)
    if unknown:
        raise ValueError(f"titles missing from {titles_csv}: {sorted(unknown)}")
    items = sorted(meta.index)
    return Dataset(sessions=sessions, items=items, meta=meta.loc[items])


def split_sessions(n_sessions: int, seed: int, val_frac=0.1, test_frac=0.2):
    """Random session-level split. Returns index arrays (train, val, test)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_sessions)
    n_test = int(round(test_frac * n_sessions))
    n_val = int(round(val_frac * n_sessions))
    return perm[n_test + n_val:], perm[n_test:n_test + n_val], perm[:n_test]
