# Extraction notes for `static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b`

- Source nodeid: `static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b`
- Source path (repo-relative): `static_frame/test/unit/test_pivot.py`
- Source kind: method
- Source commit SHA: `2dfbd2b0ee46a91c5f0a8c8208c3b8d8e77ea817`
- Extraction date (UTC): 2026-12-03T00:43:20+00:00
- Spinwright version: 1.1.0
- Written by (worker): `anthropic/claude-haiku-5-5`
- Reviewed by (supervisor): `anthropic/claude-opus-5-5`

## Supervisor review

- Verdict: **approve**
- Revision rounds: 0

run() makes the same Frame.pivot call as the test, with the same arguments (index_fields=0, columns_fields=1, fill_value=-1, func=None), on the same fixed input. Frames are immutable, so repeated calls don't change the state. verify() checks the full expected to_pairs() output, just like the original assertion. setup() has no randomness and does no I/O, and the inputs weren't scaled up.
