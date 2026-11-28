#!/usr/bin/env python3
"""Source contract: a direct-stage fill whose source is a cache entry holds that
entry's lease until the fill's event.

The fill's source is read by a copy that runs after the call returns, so a cache
reclaim that frees the source early would corrupt the copy. Each caller therefore
builds an owner handoff for its source and retains it to the stage result's event.
A new direct-stage caller with a cache-entry source has to add its own handoff, and
then the site count below changes on purpose.

SYCL_SOURCE overrides the ggml-sycl.cpp path so a mutated scratch copy can be checked.
"""
import os
from pathlib import Path

from sycl_gate import finish, gate, strip_comments

ROOT = Path(__file__).resolve().parents[1]
# Comments are blanked (line breaks kept), so a commented-out retain does not count and line numbers stay true.
SYCL = strip_comments(
    Path(os.environ.get("SYCL_SOURCE", ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp")).read_text(encoding="utf-8"))
PREFETCH = strip_comments((ROOT / "ggml/src/ggml-sycl/expert-prefetch.cpp").read_text(encoding="utf-8"))

HANDOFF = "ggml_sycl_direct_stage_owner_handoff handoff("
RETAIN = "ggml_sycl_retain_direct_stage_owners(handoff, "
sites = [i for i in range(len(SYCL)) if SYCL.startswith(HANDOFF, i)]
with gate("three direct-stage call sites build a source handoff"):
    assert len(sites) == 3
for begin in sites:
    window = SYCL[begin:begin + 3000]
    with gate("handoff at line %d is retained to the stage result" % (SYCL.count("\n", 0, begin) + 1)):
        assert "direct_stage_expert(" in window and RETAIN in window
        assert window.index("direct_stage_expert(") < window.index(RETAIN)
with gate("the handoff's retain is event-bound to the stage result"):
    assert "retain_handles_until_event_transactional(handoff.owners, result.event," in SYCL
with gate("prefetch keeps its source owner with its event"):
    assert "req.source_owner      = std::move(info.source_owner);" in PREFETCH
    assert "req.event             = sr.event;" in PREFETCH

finish("direct-stage source lease contract: PASS", min_checks=6)
