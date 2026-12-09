from __future__ import annotations

from string import ascii_letters

from static_frame.core.index_base import IndexBase
from static_frame.core.index_hierarchy import IndexHierarchy
from static_frame.core.index_hierarchy_set_utils import index_hierarchy_intersection
from static_frame.core.util import SortStatus


def setup() -> dict:
    ih = IndexHierarchy.from_product(tuple(ascii_letters), range(100), [True, False])

    indices = []
    for i in range(100):
        indices.append(ih.iloc[i:])

    return {'indices': indices, 'result': None}


def run(state: dict) -> None:
    indices = state['indices']
    state['result'] = index_hierarchy_intersection(IndexHierarchy, *indices).sort()


def verify(state: dict) -> None:
    indices = state['indices']
    expected = IndexBase.intersection(*indices).sort()  # type: ignore
    assert expected._sort_status is SortStatus.ASC

    actual = state['result']
    assert actual is not None
    assert actual._sort_status is SortStatus.ASC
    assert actual.equals(expected), (
        expected.rename('expected'),
        actual.rename('actual'),
    )
