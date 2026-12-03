import static_frame as sf
from static_frame import Frame


def setup() -> dict:
    # Deterministic, fixed input from the original test; no RNG involved.
    f1 = Frame.from_records(
        [['a', 10, 1.0, 2.0], ['a', 11, 3.5, 4.5], ['b', 11, 8.2, 7.3]]
    )
    return {'frame': f1, 'result': None}


def run(state: dict) -> None:
    state['result'] = state['frame'].pivot(
        index_fields=0,
        columns_fields=1,
        fill_value=-1,
        func=None,
    )


def verify(state: dict) -> None:
    f2 = state['result']
    assert f2 is not None, 'run() did not produce a result'
    expected = (
        ((10, 2), (('a', 1.0), ('b', -1))),
        ((10, 3), (('a', 2.0), ('b', -1))),
        ((11, 2), (('a', 3.5), ('b', 8.2))),
        ((11, 3), (('a', 4.5), ('b', 7.3))),
    )
    actual = f2.to_pairs()
    assert actual == expected, f'pivot mismatch: {actual!r} != {expected!r}'
