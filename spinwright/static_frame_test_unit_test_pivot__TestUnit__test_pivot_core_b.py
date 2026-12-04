import numpy as np

import static_frame as sf

N_INDEX = 400
N_COLUMNS = 40
FILL_PROB = 0.7
SEED = 42


def setup() -> dict:
    rng = np.random.default_rng(SEED)
    records = []
    for i in range(N_INDEX):
        label = f'a{i:04d}'
        for c in range(N_COLUMNS):
            if rng.random() < FILL_PROB:
                v1 = float(rng.random() * 10)
                v2 = float(rng.random() * 10)
                records.append([label, c, v1, v2])
    frame = sf.Frame.from_records(records)
    return {'frame': frame, 'records': records}


def run(state: dict) -> None:
    f2 = state['frame'].pivot(
        index_fields=0,
        columns_fields=1,
        fill_value=-1,
        func=None,
    )
    state['result'] = f2


def verify(state: dict) -> None:
    f2 = state['result']
    records = state['records']
    assert f2.shape == (N_INDEX, N_COLUMNS * 2), f2.shape

    labels = [f'a{i:04d}' for i in range(N_INDEX)]
    assert list(f2.index.values) == labels, 'index labels mismatch'

    expected_columns = [(c, k) for c in range(N_COLUMNS) for k in (2, 3)]
    assert f2.columns.depth == 2, f2.columns.depth
    assert [tuple(x) for x in f2.columns] == expected_columns, 'column labels mismatch'

    # Expected value for every (index label, column label) cell; absent cells are fill_value.
    expected = {}
    for label in labels:
        for c, k in expected_columns:
            expected[(label, c, k)] = -1.0
    for label, col, v1, v2 in records:
        expected[(label, col, 2)] = v1
        expected[(label, col, 3)] = v2

    # Compare by label via to_pairs(): (column_label, ((index_label, value), ...)).
    got = {}
    for col_label, pairs in f2.to_pairs():
        c, k = int(col_label[0]), int(col_label[1])
        for idx_label, value in pairs:
            got[(str(idx_label), c, k)] = float(value)
    assert len(got) == len(expected), (len(got), len(expected))
    assert got == expected, 'cell values mismatch'
