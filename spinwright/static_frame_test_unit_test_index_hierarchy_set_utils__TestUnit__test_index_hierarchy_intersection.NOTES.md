# Extraction notes for `static_frame/test/unit/test_index_hierarchy_set_utils.py::TestUnit::test_index_hierarchy_intersection`

- Source nodeid: `static_frame/test/unit/test_index_hierarchy_set_utils.py::TestUnit::test_index_hierarchy_intersection`
- Source path (repo-relative): `static_frame/test/unit/test_index_hierarchy_set_utils.py`
- Source kind: method
- Source commit SHA: `35625b559aade704c1d62cd6ff4f5fdf997034c3`
- Extraction date (UTC): 2026-12-09T22:07:27+00:00
- Spinwright version: 1.1.0
- Written by (worker): `anthropic/claude-haiku-5-5`
- Reviewed by (supervisor): `anthropic/claude-opus-5-5`
- run() per call: 202.564 ms (minimum 1 ms; sizing rounds: 0)
- Lint (`ruff check --output-format concise`): clean

## Supervisor review

- Verdict: **approve**
- Revision rounds: 0

run() times the function under test, index_hierarchy_intersection followed by .sort(), on the same 100 sliced IndexHierarchy inputs as the test. The slow legacy IndexBase.intersection (about 4.4 s per call) is only a reference oracle, so moving it to verify() makes sense, and verify() keeps all three original assertions (ASC sort status on both results and equals). setup() is deterministic with no I/O, and run() writes only to state['result'] without mutating the input indices.
