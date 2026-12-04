# Extraction notes for `static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b`

- Source nodeid: `static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b`
- Source path (repo-relative): `static_frame/test/unit/test_pivot.py`
- Source kind: method
- Source commit SHA: `35625b559aade704c1d62cd6ff4f5fdf997034c3`
- Extraction date (UTC): 2026-12-04T03:47:15+00:00
- Spinwright version: 1.1.0
- Written by (worker): `anthropic/claude-haiku-5-5`
- Reviewed by (supervisor): `anthropic/claude-opus-5-5`
- run() per call: 31.520 ms (minimum 1 ms; sizing rounds: 0)
- Lint (`ruff check --output-format concise`): clean

## Supervisor review

- Verdict: **approve**
- Revision rounds: 1

run() calls Frame.pivot with the same arguments as the test (one index field, one columns field, two data fields, func=None, fill_value=-1). Scaled up, this still takes the same pivot_core branch: the outer/inner group-by through pivot_records_items_to_blocks, with missing cells getting the fill value. Setup is seeded with no I/O. verify() checks the shape, the index, the hierarchical column order and every cell value, including the fill, against expectations built from the records. That is a fair generalization of the original to_pairs assertion.
