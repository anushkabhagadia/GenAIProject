"""Synthetic reviews with KNOWN ground truth, for tests and offline demos.

Never use these numbers in the report: they exist so that counting logic can be
verified against an answer we planted ourselves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import finalize
from .config import Config, DEFAULT

DAY = 24 * 3600 * 1000
POS = ["Great value for the price.", "Easy to set up and use.", "Works as described.", "Love the compact size.",
       "Arrived quickly and well packaged.", "Quiet compared to my old one.", "Sturdy build and nice finish.",
       "Handles pet hair on carpet well.", "Battery lasts a good while.", "Would recommend to friends."]
NEG = ["A bit pricey.", "The manual is confusing.", "Dust bin is small.", "Cord is short.", "Feels slightly plasticky."]
SUCTION = ["After a few months it lost suction and barely picks anything up.",
           "Suction loss started around month six, very disappointing.",
           "Lost suction after the filter clogged, now it is weak."]
FIRE = ["The battery overheated and the charger caught fire, scary.",
        "Smoke came out of the charging dock and it smelled of burning plastic."]
NEGATED_FIRE = ["Runs cool, it never overheats even after an hour.", "No smoke, no weird smell, nothing like that."]
DEAD = ["Dead on arrival, would not power on."]


def make_product(pid: str = "VAC1", n: int = 380, n_suction_early: int = 10, n_suction_late: int = 31,
                 n_fire: int = 3, seed: int = 0, cfg: Config = DEFAULT) -> tuple[pd.DataFrame, dict]:
    """One product, `n` reviews. Half the reviews are early, half late (median split)."""
    rng = np.random.default_rng(seed)
    half = n // 2
    kinds = ["plain"] * n
    early_slots, late_slots = list(range(0, half)), list(range(half, n))
    rng.shuffle(early_slots), rng.shuffle(late_slots)
    for i in early_slots[:n_suction_early]:
        kinds[i] = "suction"
    for i in late_slots[:n_suction_late]:
        kinds[i] = "suction"
    plain_late = [i for i in late_slots if kinds[i] == "plain"]
    for i in plain_late[:n_fire]:
        kinds[i] = "fire"
    plain_early = [i for i in early_slots if kinds[i] == "plain"]
    kinds[plain_early[0]], kinds[plain_early[1]] = "neg_fire", "neg_fire"
    kinds[plain_early[2]] = "dead"
    rows = []
    for i, k in enumerate(kinds):
        base = " ".join(rng.choice(POS, size=3, replace=False)) + " " + str(rng.choice(NEG))
        extra = {"suction": str(rng.choice(SUCTION)), "fire": FIRE[i % 2], "neg_fire": NEGATED_FIRE[i % 2],
                 "dead": DEAD[0], "plain": ""}[k]
        text = (base + " " + extra).strip() + f" Review number {i}."  # unique -> no duplicate down-weighting
        rating = {"suction": 2.0, "fire": 1.0, "dead": 1.0}.get(k, float(rng.choice([4, 5, 5, 4, 3])))
        rows.append(dict(product_id=pid, user_id=f"U{pid}{i}", rating=rating, title="", text=text,
                         timestamp=int((1_600_000_000_000 + i * 2 * DAY)), verified=True,
                         helpful=int(rng.integers(0, 4)) + (5 if k == "fire" else 0)))
    df = finalize(pd.DataFrame(rows), cfg)
    truth = dict(suction_early=n_suction_early, suction_late=n_suction_late,
                 suction_total=n_suction_early + n_suction_late, fire=n_fire, dead=1, n=n)
    return df, truth


def make_corpus(n_products: int = 3, n: int = 120, seed: int = 0) -> pd.DataFrame:
    parts = [make_product(f"P{j}", n=n, n_suction_early=3, n_suction_late=9, n_fire=2, seed=seed + j)[0]
             for j in range(n_products)]
    df = pd.concat(parts, ignore_index=True)
    df["review_id"] = [f"R{i}" for i in range(len(df))]
    return df
