"""Differentially private synthetic data with MST (McKenna et al., 2021) from the SmartNoise library.

Numeric columns are first cut into fixed public bins, and the category lists are fixed in advance
from the public codebook, so the only use of the private table is the MST fit itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import COLUMNS, NUMERIC, bin_labels, to_bins

DELTA = 1e-9


def public_domain(categories: dict[str, list[str]]) -> dict[str, list[str]]:
    dom = {c: list(v) for c, v in categories.items()}
    dom.update({c: bin_labels(c) for c in NUMERIC})
    return {c: dom[c] for c in COLUMNS}


def _transformer(domain: dict[str, list[str]]):
    from snsynth.transform import LabelTransformer, TableTransformer

    longest = max(len(v) for v in domain.values())
    frame = pd.DataFrame({c: [v[i % len(v)] for i in range(longest)] for c, v in domain.items()})
    t = TableTransformer([LabelTransformer() for _ in domain])
    t.fit(frame)  # fitted on the public category lists only, never on the private rows
    return t


def mst_release(members: pd.DataFrame, domain: dict[str, list[str]], epsilon: float, run: int) -> pd.DataFrame:
    from snsynth.mst import MSTSynthesizer

    binned = to_bins(members)[COLUMNS]
    # The measurement noise comes from OpenDP's secure generator, which cannot be seeded on purpose.
    # Seeding NumPy only fixes the parts that use it (pair selection and sampling); runs still differ.
    np.random.seed(run)
    synth = MSTSynthesizer(epsilon=epsilon, delta=DELTA)
    synth.fit(binned, transformer=_transformer(domain), categorical_columns=list(COLUMNS))
    return _sample(synth, len(members))[COLUMNS].astype(str)


def _sample(synth, rows: int) -> pd.DataFrame:
    """Same as MSTSynthesizer.sample(), but drawing rows i.i.d. from the fitted model.

    The library's default ("round", in mbi 1.1.0) fills each column in row order within every
    parent group, so two columns that share a parent become artificially monotone in each other:
    in a check on this data, 56% of synthetic widowed people earned over 50K (8% in the real data)
    while every single-column distribution still matched. Sampling is post-processing of the
    fitted model, so it does not change the privacy guarantee.
    """
    data = synth.synthesizer.synthetic_data(rows=rows, method="sample")
    decompressed = synth.undo_compress_fn(data)
    records = [tuple(t[1:]) for t in decompressed.df.itertuples()]
    out = synth._transformer.inverse_transform(records)
    return pd.DataFrame(out, columns=COLUMNS) if not isinstance(out, pd.DataFrame) else out
