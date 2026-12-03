# Extraction notes for `static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b`

- Source nodeid: `static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b`
- Source path (repo-relative): `static_frame/test/unit/test_pivot.py`
- Source kind: method
- Source commit SHA: `93e9b3c737dd580ff56f8358de4c66657b1beaf3`
- Extraction date (UTC): 2026-12-03T22:16:39+00:00
- Spinwright version: 1.1.0
- Written by (worker): `anthropic/claude-haiku-5-5`
- Reviewed by (supervisor): `anthropic/claude-opus-5-5`
- run() per call: 20.778 ms (minimum 1 ms; sizing rounds: 0)

## Supervisor review

- Verdict: **approve**
- Revision rounds: 0

run() calls Frame.pivot with index_fields=0, columns_fields=1, fill_value=-1 and func=None, the same as the test. With func=None the bincount fast path is skipped, so it goes through the same outer/inner group-by and pivot_records_items_to_blocks path. The 90% density leaves some cells empty, so fill_value still gets used. verify() checks the hierarchical (col, field) columns, the index labels and every cell value or fill value. That covers what the original assertions checked, at a larger size.
