import random

from static_frame import Frame

N_INDEX = 250
N_COLUMN = 40
DENSITY = 0.9


def setup() -> dict:
    rng = random.Random(0)
    records = []
    for i in range(N_INDEX):
        for j in range(N_COLUMN):
            if rng.random() < DENSITY:
                records.append(
                    [f'k{i:04d}', 10 + j, rng.random() * 10, rng.random() * 10]
                )
    f1 = Frame.from_records(records)
    return {'f1': f1, 'records': records, 'result': None}


def run(state: dict) -> None:
    f1 = state['f1']
    state['result'] = f1.pivot(
        index_fields=0, columns_fields=1, fill_value=-1, func=None
    )


def verify(state: dict) -> None:
    records = state['records']
    f2 = state['result']
    expected = {}
    for idx, col, v1, v2 in records:
        expected[(idx, col)] = (v1, v2)
    index_labels = sorted({r[0] for r in records})
    column_labels = sorted({r[1] for r in records})
    assert f2.shape == (len(index_labels), 2 * len(column_labels)), f2.shape
    assert list(f2.index) == index_labels
    cols = list(f2.columns)
    expected_cols = [(c, k) for c in column_labels for k in (2, 3)]
    assert cols == expected_cols
    # spot-check values across the full grid
    for r_i, idx in enumerate(index_labels):
        row = f2.iloc[r_i].values.tolist()
        for c_i, col in enumerate(column_labels):
            pair = expected.get((idx, col))
            v_a = row[2 * c_i]
            v_b = row[2 * c_i + 1]
            if pair is None:
                assert v_a == -1 and v_b == -1, (idx, col, v_a, v_b)
            else:
                assert v_a == pair[0] and v_b == pair[1], (idx, col, v_a, v_b)
