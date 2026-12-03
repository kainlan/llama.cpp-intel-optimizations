from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GGML_SYCL = ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp"
UNIFIED_CACHE = ROOT / "ggml/src/ggml-sycl/unified-cache.cpp"


def matching_brace(source: str, open_brace: int) -> int:
    depth = 0
    for index in range(open_brace, len(source)):
        char = source[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    raise AssertionError("no matching brace")


def assert_no_waits(source: str) -> None:
    assert ".wait(" not in source
    assert "wait_and_throw" not in source


def positions(source: str, needle: str) -> list[int]:
    result: list[int] = []
    start = 0
    while True:
        try:
            index = source.index(needle, start)
        except ValueError:
            return result
        result.append(index)
        start = index + len(needle)


def assert_record_is_gated(source: str, record_pos: int) -> tuple[int, int]:
    gate = source.rindex("if (e2e_tg_profile_enabled())", 0, record_pos)
    gate_close = matching_brace(source, source.index("{", gate))
    assert gate < record_pos < gate_close
    assert_no_waits(source[gate:gate_close])
    return gate, gate_close


def call_argument(source: str, call_pos: int) -> str:
    open_paren = source.index("(", call_pos)
    close_paren = source.index(")", open_paren)
    return source[open_paren + 1 : close_paren].strip()


def host_fallback_counter_sites(source: str) -> list[int]:
    needle = "offload_stats_note_host_fallback_attempt("
    return [pos for pos in positions(source, needle) if "void " not in source[max(0, pos - 8) : pos]]


def test_unified_cache_records_host_fallback() -> None:
    src = UNIFIED_CACHE.read_text(encoding="utf-8")
    assert '#include "e2e-profile.hpp"' in src

    host_calls = host_fallback_counter_sites(src)
    host_records = positions(src, 'e2e_tg_profile_record_cache_event("host_fallback"')
    assert len(host_calls) == len(host_records)
    assert len(host_calls) >= 9
    for call in host_calls:
        bytes_arg = call_argument(src, call)
        record = src.index('e2e_tg_profile_record_cache_event("host_fallback"', call)
        assert record - call < 300
        _, gate_close = assert_record_is_gated(src, record)
        assert f'e2e_tg_profile_record_cache_event("host_fallback", {bytes_arg}, 0.0)' in src[record:gate_close]


ZONE_ALLOC = "void * unified_cache::zone_alloc("
ZONE_ALLOC_ONCE = "void * unified_cache::zone_alloc_once("
NOTE_REFUSED = "static void zone_alloc_note_refused("
NOTE_RECLAIMED = "static void zone_alloc_note_reclaimed("
REFUSED_RECORD = 'e2e_tg_profile_record_cache_event("zone_alloc_failed", size, 0.0)'
RECLAIMED_RECORD = 'e2e_tg_profile_record_cache_event("zone_alloc_reclaimed", size, 0.0)'
REFUSED_CALL = "zone_alloc_note_refused(zone, size);"
RECLAIMED_CALL = "zone_alloc_note_reclaimed(size, reclaimed);"
RESCUED_TEST = "if (ptr != nullptr && reclaimed != 0) {"


def function_body(source: str, signature: str) -> str:
    begin = source.find(signature)
    if begin < 0:
        return ""
    return source[begin : matching_brace(source, source.index("{", begin)) + 1]


def gated_records(body: str, record: str) -> bool:
    """Whether `body` makes `record` once, inside an `if (e2e_tg_profile_enabled())` block that waits for nothing.
    An ungated record answers False rather than raising, so the caller names the claim it breaks."""
    found = positions(body, record)
    if len(found) != 1:
        return False
    try:
        _, gate_close = assert_record_is_gated(body, found[0])
    except (AssertionError, ValueError):
        return False
    return record in body[found[0] : gate_close]


def zone_record_violations(src: str) -> list[str]:
    """A zone placement is recorded once. The attempt runs again after a reclaim that gave room back, so it records no
    failure: zone_alloc() records a refusal once, after the reclaim gave nothing, and a placement a reclaim rescued
    once, as reclaimed."""
    entry = function_body(src, ZONE_ALLOC)
    attempt = function_body(src, ZONE_ALLOC_ONCE)
    refused = function_body(src, NOTE_REFUSED)
    reclaimed = function_body(src, NOTE_RECLAIMED)
    if not (entry and attempt and refused and reclaimed):
        return ["zone_alloc, its attempt or one of its two record helpers is missing"]
    found = []
    if "zone_alloc_failures" in attempt or "e2e_tg_profile_record_cache_event" in attempt:
        found.append("the attempt records a failure, so a placement a reclaim rescued is also recorded as failed")
    if refused.count("zone_alloc_failures") != 1 or not gated_records(refused, REFUSED_RECORD):
        found.append("the refusal helper does not count one failure and make one gated record")
    if src.count('e2e_tg_profile_record_cache_event("zone_alloc_failed"') != 1:
        found.append("a zone refusal is recorded at a site other than the refusal helper")
    if not gated_records(reclaimed, RECLAIMED_RECORD):
        found.append("the reclaimed-placement helper does not make one gated record")
    give_up = entry.find(REFUSED_CALL)
    if entry.count(REFUSED_CALL) != 1 or not (
        0 <= entry.find("reclaim_retired_room(zone, size)") < give_up < entry.find("return nullptr;", give_up)
    ):
        found.append("zone_alloc does not record its refusal once, after the reclaim, before it answers nullptr")
    rescued = entry.find(RESCUED_TEST)
    if (
        entry.count(RECLAIMED_CALL) != 1
        or rescued < 0
        or entry.find(RECLAIMED_CALL) > matching_brace(entry, entry.index("{", rescued))
    ):
        found.append("zone_alloc does not record a placement a reclaim rescued once, and only that placement")
    return found


def test_a_zone_placement_is_recorded_once() -> None:
    assert zone_record_violations(UNIFIED_CACHE.read_text(encoding="utf-8")) == []


def _mutated(old: str, new: str) -> str:
    src = UNIFIED_CACHE.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"witness anchor {old!r} is not in the source once"
    return src.replace(old, new, 1)


def test_witness_the_attempt_records_its_failure() -> None:
    # the record before the reclaim: a placement the reclaim rescues is a failure and a placement both
    mutated = _mutated("        *miss = zone_alloc_miss::NO_ROOM;\n        if (profile_active) {",
                       "        *miss = zone_alloc_miss::NO_ROOM;\n        if (e2e_tg_profile_enabled()) {\n"
                       "            " + REFUSED_RECORD + ";\n        }\n        if (profile_active) {")
    assert "the attempt records a failure" in " ".join(zone_record_violations(mutated))


def test_witness_every_placement_is_recorded_as_reclaimed() -> None:
    mutated = _mutated(RESCUED_TEST, "if (ptr != nullptr) {")
    assert "rescued once" in " ".join(zone_record_violations(mutated))


def test_witness_the_refusal_is_not_recorded() -> None:
    mutated = _mutated("            " + REFUSED_CALL + "\n", "")
    assert "does not record its refusal" in " ".join(zone_record_violations(mutated))


def test_witness_the_refusal_record_is_not_gated() -> None:
    # the refusal recorded whether or not the profile is on
    mutated = _mutated("    if (e2e_tg_profile_enabled()) {\n        " + REFUSED_RECORD + ";\n    }\n",
                       "    " + REFUSED_RECORD + ";\n")
    assert "one gated record" in " ".join(zone_record_violations(mutated))


def test_peer_host_bounce_measure_records_transfer_stage() -> None:
    src = GGML_SYCL.read_text(encoding="utf-8")
    begin = src.index("static void ggml_sycl_measure_peer_host_bounce")
    end = src.index("static void ggml_sycl_log_peer_link_info", begin)
    body = src[begin:end]
    host_us = body.index("link.host_bounce_us")
    record = body.index('e2e_tg_profile_record_transfer("peer_host_bounce_measure"', host_us)
    gate = body.rindex("if (ggml_sycl::e2e_tg_profile_enabled())", 0, record)
    gate_close = matching_brace(body, body.index("{", gate))
    assert host_us < gate < record < gate_close
    record_call = body[record:gate_close]
    assert 'e2e_tg_profile_record_transfer("peer_host_bounce_measure", bytes, 0.0' in record_call
    assert "link.host_bounce_us" in record_call
    assert "link.host_bounce_d2h_us" in body[:record]
    assert "link.host_bounce_h2d_us" in body[:record]
    assert_no_waits(body[host_us:gate_close])


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
