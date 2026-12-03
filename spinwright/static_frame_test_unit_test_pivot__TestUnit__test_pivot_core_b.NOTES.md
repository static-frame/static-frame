# Extraction notes for `static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b`

- Source nodeid: `static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b`
- Source path (repo-relative): `static_frame/test/unit/test_pivot.py`
- Source kind: method
- Source commit SHA: `47a72361cd518b4c00efb09e92a8c369b4517954`
- Extraction date (UTC): 2026-12-03T21:17:45+00:00
- Spinwright version: 1.1.0
- Written by (worker): `anthropic/claude-haiku-5-5`
- Reviewed by (supervisor): `anthropic/claude-opus-5-5`

## Supervisor review

- Verdict: **approve**
- Revision rounds: 0

run() makes the same Frame.pivot call as the test, with the same arguments (index_fields=0, columns_fields=1, fill_value=-1, func=None). verify() checks the exact to_pairs() result. setup() is deterministic. run() only stores its output, and the Frame is immutable, so repeated calls behave the same.
