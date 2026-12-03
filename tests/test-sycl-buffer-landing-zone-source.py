"""Source contract: a backend buffer's landing report names where its bytes are, read from the buffer's own handle.

`ggml_backend_sycl_buffer_publish` prints one `[SYCL-REPORT] landing` line per backend buffer when the counter dump is
armed. Each caller passes a literal that names the route that produced the buffer ("arena RUNTIME zone", "arena KV
zone", "arena SCRATCH zone", "device", "TP shared compute"). A route is what was asked, not where the allocator placed
the bytes: `unified_alloc` serves a RUNTIME-zone request from the arena's KV zone or from raw device memory outside the
arena when the zone cannot hold it, and the handle it returns says which. A report that printed the route as the
landing said "arena RUNTIME zone" for a compute buffer that the same run traced as a raw exit. These checks pin that
the line carries the landing as a field of its own, and where that field comes from:

- the buffer context's metadata records the landing zone, and `metadata_for_alloc` is the one place that writes it,
  from the allocation handle, through `ggml_sycl_compute_buffer_zone` (the function the `[SCRATCH-STATS]` line reads),
  which names the handle's own tier and zone; the metadata itself is assigned in one place, from that function;
- the landing line prints the caller's literal as `route=` and the recorded zone as `zone=`, and no longer calls the
  literal an origin;
- every publish call names its route with a string literal, and no literal is a zone name, so `route=` says what was
  asked and only `zone=` says where the bytes went;
- the zone vocabulary has one definition.

Host-only text assertions, no SYCL device. llama_test_pytest hands this file to pytest.main(), so the checks live
inside test_*() functions. Checks read COMMENT-STRIPPED, whitespace-normalised text. Each check has a mutation witness
that applies the regression it guards inside the one function it names and must make the check fail.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = (ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp").read_text()

_LEXEME_RE = re.compile(
    r'"(?:\\.|[^"\\\n])*"'  # string literal (kept)
    r"|'(?:\\.|[^'\\\n])*'"  # char literal (kept)
    r"|//[^\n]*"  # line comment (dropped)
    r"|/\*.*?\*/",  # block comment (dropped)
    flags=re.DOTALL,
)


def strip_comments(src: str) -> str:
    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok[0] in "\"'":
            return tok
        return "\n" * tok.count("\n")

    return _LEXEME_RE.sub(repl, src)


def code(src: str) -> str:
    """Comment-stripped text with every run of whitespace made one space. Idempotent."""
    return re.sub(r"\s+", " ", strip_comments(src))


def block_at(text: str, start: int) -> str:
    """The brace block that opens at the first '{' at or after `start`, skipping string and char literals."""
    o = text.find("{", start) if start >= 0 else -1
    if o == -1:
        return ""
    depth, i = 0, o
    while i < len(text):
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < len(text) and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[o : i + 1]
        i += 1
    return ""


def fn_body(text: str, sig: str) -> str:
    s = text.find(sig)
    return block_at(text, s + len(sig)) if s != -1 else ""


def mutate_in_func(src: str, sig: str, old: str, new: str, nth: int = 0) -> str:
    """`src` as code() with the nth `old` inside the function `sig` replaced by `new`; never text outside it."""
    c = code(src)
    s = c.find(sig)
    body = block_at(c, s + len(sig)) if s != -1 else ""
    assert body and body.count(old) > nth, f"witness anchor {old!r} (occurrence {nth}) is not in {sig!r}"
    k = -1
    for _ in range(nth + 1):
        k = body.find(old, k + 1)
    b = c.find(body, s)
    return c[:b] + body[:k] + new + body[k + len(old) :] + c[b + len(body) :]


META_SIG = "struct allocation_metadata"
FOR_ALLOC_SIG = "static allocation_metadata metadata_for_alloc(const ggml_sycl::alloc_handle & h)"
SET_OWNER_SIG = "void set_managed_owner(ggml_sycl::alloc_handle h)"
PUBLISH_SIG = "static ggml_backend_buffer_t ggml_backend_sycl_buffer_publish("
ZONE_FN_SIG = "static const char * ggml_sycl_compute_buffer_zone(const ggml_sycl::alloc_handle & handle) {"
ZONE_FIELD = 'const char * zone = "none";'
ZONE_WRITE = "meta.zone = ggml_sycl_compute_buffer_zone(h);"
LANDING_FORMAT = r'"landing dev=%d buft=%s size=%zu route=\"%s\" zone=%s tier=%s"'
LANDING_ARGS = (
    "ctx->device, ggml_backend_sycl_buffer_type_get_name(buft), size, origin, ctx->managed_meta.zone, "
    "ggml_sycl_alloc_tier_name(ctx->managed_meta.tier));"
)
ZONE_FN_READS = (
    "if (handle.ptr) {",
    "if (handle.tier == ggml_sycl::alloc_tier::HOST_PINNED) {",
    "switch (handle.vram_zone) {",
)
ALLOC_SIG = "static ggml_backend_buffer_t ggml_backend_sycl_buffer_type_alloc_buffer("
TP_ALLOC_SIG = "static ggml_backend_buffer_t ggml_backend_sycl_host_compute_buffer_alloc("
ZONE_NAMES = ("host-pinned", "kv", "weight", "onednn", "runtime", "scratch", "raw")
# A call of the publish, not its definition or a declaration.
PUBLISH_CALL_RE = re.compile(r"(?<!ggml_backend_buffer_t )\bggml_backend_sycl_buffer_publish\(")
# A call whose last argument is a string literal: the literal is the route.
PUBLISH_ROUTE_RE = re.compile(r'\bggml_backend_sycl_buffer_publish\([^;"]*?, "([^"]*)"\)')


def claim_metadata_records_the_landing_zone(backend: str) -> bool:
    c = code(backend)
    if ZONE_FIELD not in fn_body(c, META_SIG):
        return False
    for_alloc = fn_body(c, FOR_ALLOC_SIG)
    if ZONE_WRITE not in for_alloc or "meta.tier = h.tier;" not in for_alloc:
        return False
    # set_managed_owner reads the handle before it moves it into the owner.
    owner = fn_body(c, SET_OWNER_SIG)
    read_at = owner.find("managed_meta = metadata_for_alloc(h);")
    move_at = owner.find("std::move(h)")
    if read_at == -1 or move_at == -1 or read_at > move_at:
        return False
    # The name comes from the handle's own fields, not from a constant or the request.
    zone_fn = block_at(c, c.find(ZONE_FN_SIG))
    if any(t not in zone_fn for t in ZONE_FN_READS):
        return False
    # One writer: nothing else assigns the recorded zone, and the buffer's metadata is assigned whole only from the
    # handle, so the line cannot be handed a zone the handle did not carry, however the assignment is spelled.
    return (
        len(re.findall(r"\bmeta\.zone\s*=(?!=)", c)) == 1
        and re.search(r"managed_meta\.zone\s*=(?!=)", c) is None
        and len(re.findall(r"\bmanaged_meta\s*=(?!=)", c)) == 1
    )


def claim_landing_line_prints_route_and_zone(backend: str) -> bool:
    body = fn_body(code(backend), PUBLISH_SIG)
    at = body.find("std::snprintf(line, sizeof(line), " + LANDING_FORMAT + ", " + LANDING_ARGS)
    if at == -1:
        return False
    # The caller's literal is a route. No string in the publish calls it an origin or prints it as the landing.
    return "origin=" not in body and body.find("ggml_sycl::unified_cache_dump_report(line);", at) != -1


def claim_every_route_is_a_literal_at_a_publish_call(backend: str) -> bool:
    c = code(backend)
    routes = PUBLISH_ROUTE_RE.findall(c)
    calls = len(PUBLISH_CALL_RE.findall(c))
    return calls > 0 and len(routes) == calls and not any(r in ZONE_NAMES or r == "none" for r in routes)


def claim_zone_vocabulary_has_one_definition(backend: str) -> bool:
    c = code(backend)
    if c.count(ZONE_FN_SIG) != 1:
        return False
    # The signature is also a forward declaration earlier in the file: take the block of the definition.
    zone_fn = block_at(c, c.find(ZONE_FN_SIG))
    return all(f'zone = "{n}";' in zone_fn for n in ZONE_NAMES) and c.count('zone = "raw";') == 1


def test_metadata_records_the_landing_zone():
    assert claim_metadata_records_the_landing_zone(BACKEND), (
        "the backend buffer's metadata does not record the zone its allocation handle landed in "
        "(allocation_metadata::zone, written once by metadata_for_alloc through ggml_sycl_compute_buffer_zone)"
    )


def test_landing_line_prints_route_and_zone():
    assert claim_landing_line_prints_route_and_zone(BACKEND), (
        "the [SYCL-REPORT] landing line does not print the caller's literal as route= and the buffer's recorded "
        "zone as zone=: a RUNTIME-zone request that left the arena would still read as landed in the zone"
    )


def test_every_route_is_a_literal_at_a_publish_call():
    assert claim_every_route_is_a_literal_at_a_publish_call(BACKEND), (
        "a ggml_backend_sycl_buffer_publish call passes a route that is not a string literal, or a literal that is a "
        "zone name: route= must say what was asked, and only zone= where the bytes went"
    )


def test_zone_vocabulary_has_one_definition():
    assert claim_zone_vocabulary_has_one_definition(BACKEND), (
        "the zone names are not all defined in ggml_sycl_compute_buffer_zone, or a second function spells them: the "
        "landing line and the [SCRATCH-STATS] line must read one vocabulary"
    )


def test_witness_zone_not_recorded():
    assert not claim_metadata_records_the_landing_zone(mutate_in_func(BACKEND, FOR_ALLOC_SIG, ZONE_WRITE, ""))


def test_witness_zone_written_by_a_second_site():
    second = mutate_in_func(
        BACKEND, SET_OWNER_SIG, "managed_meta = metadata_for_alloc(h);",
        'managed_meta = metadata_for_alloc(h); managed_meta.zone = "runtime";',
    )
    assert not claim_metadata_records_the_landing_zone(second)


def test_witness_zone_written_without_spaces():
    tight = mutate_in_func(BACKEND, FOR_ALLOC_SIG, ZONE_WRITE, ZONE_WRITE + ' meta.zone="runtime";')
    assert not claim_metadata_records_the_landing_zone(tight)


def test_witness_metadata_assigned_whole_by_a_second_site():
    whole = mutate_in_func(
        BACKEND, SET_OWNER_SIG, "managed_meta = metadata_for_alloc(h);",
        "managed_meta = metadata_for_alloc(h); allocation_metadata asked = managed_meta; "
        'asked.zone = "runtime"; managed_meta = asked;',
    )
    assert not claim_metadata_records_the_landing_zone(whole)


def test_witness_zone_function_ignores_the_handle():
    blind = mutate_in_func(
        BACKEND, ZONE_FN_SIG[:-1], "switch (handle.vram_zone) {", "switch (ggml_sycl::vram_zone_id::RUNTIME) {"
    )
    assert not claim_metadata_records_the_landing_zone(blind)


def test_witness_owner_reads_a_moved_handle():
    owner = fn_body(code(BACKEND), SET_OWNER_SIG)
    read = "managed_meta = metadata_for_alloc(h);"
    assert read in owner, f"witness anchor {read!r} is not in {SET_OWNER_SIG!r}"
    moved = mutate_in_func(BACKEND, SET_OWNER_SIG, read, "")
    moved = mutate_in_func(code(moved), SET_OWNER_SIG, "GGML_LAYOUT_AOS);", "GGML_LAYOUT_AOS); " + read)
    assert not claim_metadata_records_the_landing_zone(moved)


def test_witness_landing_prints_the_route_as_the_zone():
    assert not claim_landing_line_prints_route_and_zone(
        mutate_in_func(BACKEND, PUBLISH_SIG, "size, origin, ctx->managed_meta.zone,", "size, origin, origin,")
    )


def test_witness_landing_calls_the_route_an_origin():
    assert not claim_landing_line_prints_route_and_zone(
        mutate_in_func(BACKEND, PUBLISH_SIG, r"route=\"%s\"", r"origin=\"%s\"")
    )


def test_witness_route_is_not_a_literal():
    computed = mutate_in_func(BACKEND, TP_ALLOC_SIG, '"TP shared compute")', "ctx->managed_meta.zone)")
    assert not claim_every_route_is_a_literal_at_a_publish_call(computed)


def test_witness_route_is_a_zone_name():
    zone_named = mutate_in_func(BACKEND, ALLOC_SIG, '"device")', '"raw")')
    assert not claim_every_route_is_a_literal_at_a_publish_call(zone_named)


def test_witness_second_zone_vocabulary():
    stub = (
        "\nstatic const char * ggml_sycl_other_zone(const ggml_sycl::alloc_handle & handle) {"
        ' const char * zone = "none"; if (handle.ptr) { zone = "raw"; } return zone; }\n'
    )
    assert not claim_zone_vocabulary_has_one_definition(BACKEND + stub)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
