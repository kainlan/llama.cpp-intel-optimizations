#!/usr/bin/env python3
"""The dense route record is the one answer to "which route does this product take" (llama.cpp-17wy).

THE DEFECT.  The dispatcher, the fusions, the walks that size buffers and the zone planner each decided for
themselves whether a dense MUL_MAT takes a route. A buffer was then reserved for a route that declines, or a fusion
took a node the dispatch would have given to another kernel.

THE CONTRACT.  ggml/src/ggml-sycl/dense-route.hpp says what each route accepts; tests/test-sycl-dense-route checks
what it says. This gate checks who asks it.
  E. (one rule) zone_q8_0_woq_takes_rows and zone_mmvq_takes_rows, the two row rules of the record, are called
     once each, in dense-route.hpp.
  R. (readers) each decision function of ggml-sycl.cpp returns ggml_sycl_dense_route_accepts for its route and
     nothing of its own, and nothing else in the file asks the record.
  C. (consumers) the dispatcher, the fusion, the buffer walks and the int4 and prompt routes ask those readers. The
     RMSNorm fusion asks the WoQ rows as if no kernel were forced, so a forced kernel leaves the product unfused.
  P. (planner) the f16 slots of a dense weight are reserved from the record, at the load's largest micro-batch, and
     the claim predicates of the f16 arm have one caller in each of the planner and the backend.
  D. (debug switch) the dispatch facts and the planner take the routes switched off from one getter, so a plan
     does not reserve for a route the dispatch has off, or drop a reservation the dispatch still reads.

NOT VACUOUS.  --self-test runs the gate on in-memory mutants of the real sources and requires each to FAIL on its
own pin, then requires the unmodified tree to pass.
"""

from __future__ import annotations

import functools
import re
import sys
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "ggml" / "src" / "ggml-sycl"
TAG     = "(llama.cpp-17wy)"

MAIN    = "ggml-sycl.cpp"
PLANNER = "unified-cache.cpp"
RECORD  = "dense-route.hpp"
RULES   = "zone-sizing.hpp"

ACCEPTS = "ggml_sycl_dense_route_accepts"

# reader -> the route it returns the record's answer for
READERS = {
    "ggml_sycl_q8_0_woq_takes_rows":     "GGML_SYCL_DENSE_ROUTE_WOQ_ROWS",
    "ggml_sycl_dense_f16_arm_serves_pp": "GGML_SYCL_DENSE_ROUTE_F16_ARM",
    "ggml_sycl_mmvq_takes_rows":         "GGML_SYCL_DENSE_ROUTE_MMVQ_ROWS",
    "ggml_sycl_q4_int4_claims":          "GGML_SYCL_DENSE_ROUTE_INT4_ROWS",
}
PROMPT_READER = "ggml_sycl_q4_prompt_takes"  # takes the route as a parameter
PROMPT_ROUTES = ("GGML_SYCL_DENSE_ROUTE_PROMPT_INT8", "GGML_SYCL_DENSE_ROUTE_PROMPT_F16")

# consumer -> the readers it must ask
CONSUMERS = {
    "ggml_sycl_select_preferred_kernel":       ("ggml_sycl_q8_0_woq_takes_rows", "ggml_sycl_dense_f16_arm_serves_pp"),
    "UnifiedMatmulOrchestrator::select":       ("ggml_sycl_q8_0_woq_takes_rows", "ggml_sycl_dense_f16_arm_serves_pp",
                                                "ggml_sycl_mmvq_takes_rows"),
    "ggml_sycl_can_fuse_rmsnorm_mulmat":       ("ggml_sycl_q8_0_woq_takes_rows", "ggml_sycl_mmvq_takes_rows"),
    "ggml_sycl_mmq_src1_ensure_for_graph":     ("ggml_sycl_mmvq_takes_rows", "ggml_sycl_q4_int4_claims"),
    "ggml_sycl_mmvq_soa_pre_allocate_buffers": ("ggml_sycl_mmvq_takes_rows",),
    "ggml_sycl_q4_int4_try":                   ("ggml_sycl_q4_int4_claims",),
    "ggml_sycl_q4_prompt_plan":                (PROMPT_READER,),
    "ggml_sycl_q4_prompt_plan_out":            (PROMPT_READER,),
}


class ContractError(Exception):
    pass


def fail(pin: str, msg: str) -> None:
    raise ContractError(f"FAIL [pin {pin}]: {msg} {TAG}")


_TOKENS = re.compile(r"(\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*')|//[^\n]*|/\*.*?\*/", re.S)


@functools.lru_cache(maxsize=None)  # a mutant changes one file of the many
def blank_comments(src: str) -> str:
    """Drop // and /* */ comments so a pin cannot be satisfied by prose. String and char literals are kept, so a
    "//" inside a literal is not taken for a comment."""
    return _TOKENS.sub(lambda m: m.group(1) if m.group(1) is not None else " ", src)


def closing(code: str, start: int, pair: str) -> int:
    """The index of the character that closes the one at `start`, string and char literals skipped; -1 if none."""
    depth = 0
    i, n = start, len(code)
    while i < n:
        c = code[i]
        if c == '"' or c == "'":
            j = i + 1
            while j < n and code[j] != c:
                j += 2 if code[j] == "\\" else 1
            i = j + 1
            continue
        if c == pair[0]:
            depth += 1
        elif c == pair[1]:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


@functools.lru_cache(maxsize=None)
def definition(code: str, name: str, pin: str) -> str:
    """The body of the one function `name` defines in `code`, which has no comments."""
    bodies = []
    for m in re.finditer(r"(?m)^[A-Za-z_][^\n;{}()=]*?(?<![\w:])" + re.escape(name) + r"\s*\(", code):
        paren = closing(code, m.end() - 1, "()")
        if paren < 0:
            continue
        brace = re.compile(r"\s*(?:const\s*)?\{").match(code, paren + 1)
        if not brace:
            continue  # a declaration
        end = closing(code, brace.end() - 1, "{}")
        if end < 0:
            fail(pin, f"unbalanced body for {name}")
        bodies.append(code[brace.end() : end])
    if len(bodies) != 1:
        fail(pin, f"{name} is defined {len(bodies)} times, expected once")
    return bodies[0]


@functools.lru_cache(maxsize=None)
def calls(code: str, name: str) -> list[list[str]]:
    """The arguments of each call of `name` in `code`, split at the top-level commas."""
    out = []
    for m in re.finditer(r"(?<![\w])" + re.escape(name) + r"\s*\(", code):
        end = closing(code, m.end() - 1, "()")
        args, depth, last = [], 0, m.end()
        for i in range(m.end(), end):
            if code[i] in "([{":
                depth += 1
            elif code[i] in ")]}":
                depth -= 1
            elif code[i] == "," and depth == 0:
                args.append(code[last:i].strip())
                last = i + 1
        args.append(code[last:end].strip())
        out.append(args)
    return out


def check_one_rule(sources: dict[str, str]) -> None:
    for rule in ("zone_q8_0_woq_takes_rows", "zone_mmvq_takes_rows"):
        for name, code in sources.items():
            n = len(calls(code, rule))
            if name == RULES:
                n -= len(re.findall(r"(?m)^(?:inline\s+)?bool\s+" + rule + r"\s*\(", code))
            want = 1 if name == RECORD else 0
            if n != want:
                fail("E", f"{name} calls {rule} {n} times, expected {want}: ask the record ({RECORD}) instead")


def check_readers(main: str) -> None:
    for reader, route in READERS.items():
        body = definition(main, reader, "R")
        asked = calls(body, ACCEPTS)
        if len(asked) != 1 or asked[0][0] != route:
            fail("R", f"{reader} does not ask {ACCEPTS}({route}, ...) exactly once")
        # The record's answer is the reader's answer: only the null guard of its operands may stand before it.
        if not re.search(r"\breturn\s+(?:src0\s*&&\s*src1\s*&&\s*)?" + ACCEPTS + r"\s*\(", body):
            fail("R", f"{reader} does not return {ACCEPTS} as it is: it adds a rule of its own")
        tail = body[body.find(ACCEPTS) + len(ACCEPTS) :]
        rest = tail[closing(tail, tail.find("("), "()") + 1 :]
        if rest.strip() != ";":
            fail("R", f"{reader} does something with the record's answer besides returning it")
    body = definition(main, PROMPT_READER, "R")
    asked = calls(body, ACCEPTS)
    if len(asked) != 1 or asked[0][0] != "route":
        fail("R", f"{PROMPT_READER} does not ask {ACCEPTS}(route, ...) exactly once")
    if not re.search(r"if\s*\(\s*" + ACCEPTS + r"\s*\([^;]*\)\s*\{\s*return\s+true\s*;\s*\}", body) or \
            len(re.findall(r"\breturn\b", body)) != 2 or not re.search(r"return\s+false\s*;\s*$", body):
        fail("R", f"{PROMPT_READER} does not return the record's answer as it is")
    n = len(calls(main, ACCEPTS))
    if n != len(READERS) + 1:
        fail("R", f"{MAIN} asks {ACCEPTS} {n} times, expected {len(READERS) + 1}: a new reader belongs in this gate")


def check_consumers(main: str) -> None:
    for consumer, readers in CONSUMERS.items():
        body = definition(main, consumer, "C")
        for reader in readers:
            if not calls(body, reader):
                fail("C", f"{consumer} does not ask {reader}")
    fused = definition(main, "ggml_sycl_can_fuse_rmsnorm_mulmat", "C")
    woq = calls(fused, "ggml_sycl_q8_0_woq_takes_rows")
    if len(woq) != 1 or len(woq[0]) != 6 or woq[0][5] != "true":
        fail("C", "ggml_sycl_can_fuse_rmsnorm_mulmat does not ask the WoQ rows with even_if_forced = true: under a "
                  "forced kernel the fusion, whose GEMM is not that kernel, would take the product")
    asked = [a for body_args in calls(main, PROMPT_READER) for a in body_args if a in PROMPT_ROUTES]
    for route in PROMPT_ROUTES:
        if route not in asked:
            fail("C", f"no call of {PROMPT_READER} asks {route}")


def check_planner(main: str, planner: str) -> None:
    weight = definition(planner, "unified_cache_dense_planned_weight", "P")
    for claim in ("mmq_dequant_f16_plan_claims", "aos_dequant_f16_plan_claims"):
        if len(calls(weight, claim)) != 1 or len(calls(planner, claim)) != 1:
            fail("P", f"{PLANNER} must call {claim} once, in unified_cache_dense_planned_weight")
    adapt = definition(planner, "unified_cache_adapt_zone_inventory", "P")
    asked = calls(adapt, "ggml_sycl_dense_planned_f16_from_rows")
    if len(asked) != 1:
        fail("P", "unified_cache_adapt_zone_inventory does not ask the record which rows read the f16 slots")
    if not re.fullmatch(r"ggml_sycl_dense_planned_max_rows\s*\(\s*item\.planner_n_ubatch\s*\)", asked[0][1]):
        fail("P", "the record is not asked about rows up to the load's micro-batch")
    reserve = r"desc\.dequant_f16_if_unsupplied_weight_bytes\s*="
    if len(re.findall(reserve, planner)) != 1 or not re.search(
            r"ggml_sycl_dense_planned_f16_from_rows\s*\([^{]*!=\s*0\s*\)\s*\{[^}]*?" + reserve, adapt, re.S):
        fail("P", "the f16 slots of a dense weight are not reserved under the record's answer alone")
    probe = re.search(r"\bstruct\s+ggml_sycl_dense_probe\s*\{", main)
    if not probe:
        fail("P", f"{MAIN} has no ggml_sycl_dense_probe")
    body = main[probe.end() : closing(main, probe.end() - 1, "{}")]
    claim = "mmq_dequant_f16_plan_claims"
    if len(calls(body, claim)) != 1 or len(calls(main, claim)) != 1:
        fail("P", f"{MAIN} must call {claim} once, in ggml_sycl_dense_probe")
    if not re.search(r"info\.planner_n_ubatch\s*=\s*std::max\s*\(\s*\{\s*inventory->n_ubatch\s*,\s*"
                     r"inventory->n_ubatch_context\s*,\s*inventory->n_ubatch_measure\s*\}\s*\)\s*;", main):
        fail("P", "the planner's inventory does not take the load's largest micro-batch")


def check_switch(main: str, planner: str) -> None:
    getter = "unified_cache_dense_routes_off"
    for code, name, field in ((main, "ggml_sycl_dense_facts", "f"),
                              (planner, "unified_cache_dense_planned_weight", "w")):
        body = definition(code, name, "D")
        if not re.search(r"\b" + field + r"\.off\s*=\s*(?:ggml_sycl::)?" + getter + r"\s*\(\s*\)\s*;", body):
            fail("D", f"{name} does not take the switched-off routes from {getter}")


def read_sources() -> dict[str, str]:
    paths = sorted(BACKEND.glob("*.cpp")) + sorted(BACKEND.glob("*.hpp"))
    return {p.name: p.read_text(encoding="utf-8") for p in paths}


def check(raw: dict[str, str]) -> None:
    for name in (MAIN, PLANNER, RECORD, RULES):
        if name not in raw:
            fail("R", f"{name} is missing")
    sources = {name: blank_comments(src) for name, src in raw.items()}
    check_one_rule(sources)
    check_readers(sources[MAIN])
    check_consumers(sources[MAIN])
    check_planner(sources[MAIN], sources[PLANNER])
    check_switch(sources[MAIN], sources[PLANNER])


# --self-test ---------------------------------------------------------------------------------------------------


def self_test(raw: dict[str, str]) -> int:
    def sub(pattern: str, repl: str, after: str = ""):
        """A mutant that rewrites the first match of `pattern` that follows the text `after`."""
        def mutate(src: str) -> str:
            at = 0
            if after:
                m = re.search(after, src)
                if not m:
                    return src
                at = m.end()
            return src[:at] + re.sub(pattern, repl, src[at:], count=1)
        return mutate

    fusion = r"static bool ggml_sycl_can_fuse_rmsnorm_mulmat\("
    mmvq   = r"static bool ggml_sycl_mmvq_takes_rows\("
    mutants = [
        ("E", MAIN, "the fusion applies the MMVQ row rule itself",
         sub(r"ggml_sycl_mmvq_takes_rows\(", "ggml_sycl::zone_mmvq_takes_rows(rows) || ggml_sycl_mmvq_takes_rows(",
             fusion)),
        ("E", PLANNER, "the planner applies the WoQ row rule itself",
         lambda c: c + "\nstatic bool f() { return ggml_sycl::zone_q8_0_woq_takes_rows(facts, serves); }\n"),
        ("R", MAIN, "a reader asks another route",
         sub(r"GGML_SYCL_DENSE_ROUTE_MMVQ_ROWS", "GGML_SYCL_DENSE_ROUTE_WOQ_ROWS", mmvq)),
        ("R", MAIN, "a reader adds a row rule of its own",
         sub(r"return ggml_sycl_dense_route_accepts",
             "return src1->ne[1] < 16 && ggml_sycl_dense_route_accepts", mmvq)),
        ("R", MAIN, "a reader widens the record's answer",
         sub(r"device, override_layout \}\);", "device, override_layout }) || device < 0;", mmvq)),
        ("R", MAIN, "a new site asks the record",
         sub(r"ggml_sycl_mmvq_takes_rows\(", "ggml_sycl_dense_route_accepts(r, f, p) || ggml_sycl_mmvq_takes_rows(",
             fusion)),
        ("C", MAIN, "the fusion no longer asks the WoQ rows as unforced",
         sub(r"device, true\)", "device)", fusion)),
        ("C", MAIN, "the orchestrator stops asking the WoQ rows",
         sub(r"ggml_sycl_q8_0_woq_takes_rows\(", "never_takes(",
             r"MatmulDecision UnifiedMatmulOrchestrator::select\(")),
        ("C", MAIN, "the buffer walk stops asking the int4 claim",
         sub(r"ggml_sycl_q4_int4_claims\(", "never_takes(",
             r"static bool ggml_sycl_mmq_src1_ensure_for_graph\(ggml_backend_sycl_context & ctx, "
             r"const ggml_cgraph \* cgraph\) \{")),
        ("P", PLANNER, "the planner reserves from its own claim",
         sub(r"ggml_sycl_dense_planned_f16_from_rows\(planned,", "planned_claim(planned,",
             r"std::vector<zone_tensor_desc> unified_cache_adapt_zone_inventory\(")),
        ("P", PLANNER, "the planner asks 512 rows whatever the micro-batch",
         sub(r"ggml_sycl_dense_planned_max_rows\(item\.planner_n_ubatch\)", "512")),
        ("P", PLANNER, "a second claim site in the planner",
         lambda c: c + "\nstatic bool f() { return mmq_dequant_f16_plan_claims(t, q, h, e, m, d); }\n"),
        ("P", MAIN, "the inventory drops the measured micro-batch",
         sub(r",\s*inventory->n_ubatch_measure \}", " }")),
        ("D", MAIN, "the dispatch ignores the switch",
         sub(r"f\.off\s*= ggml_sycl::unified_cache_dense_routes_off\(\);", "")),
        ("D", PLANNER, "the planner ignores the switch",
         sub(r"w\.off\s*= unified_cache_dense_routes_off\(\);", "")),
    ]
    failures = []
    caught = 0
    for pin, key, name, mutate in mutants:
        m = dict(raw)
        m[key] = mutate(raw.get(key, ""))
        if m[key] == raw.get(key):
            failures.append(f"mutant '{name}' did not apply")
            print(f"  self-test: mutant '{name}' did not apply")
            continue
        try:
            check(m)
        except ContractError as e:
            if f"[pin {pin}]" in str(e):
                caught += 1
                print(f"  self-test: mutant '{name}' caught: {e}")
                continue
            failures.append(f"mutant '{name}' failed on the wrong pin: {e}")
            print(f"  self-test: mutant '{name}' failed on the wrong pin: {e}")
            continue
        failures.append(f"mutant '{name}' passed")
        print(f"  self-test: mutant '{name}' PASSED (not caught)")
    try:
        check(raw)
        print("  self-test: unmodified tree passes")
    except ContractError as e:
        failures.append(f"unmodified tree fails: {e}")
        print(f"  self-test: unmodified tree FAILS: {e}")
    if failures:
        print(f"SELF-TEST FAIL: {', '.join(failures)}")
        return 1
    print(f"SELF-TEST PASS: {caught} mutants caught, unmodified tree passes")
    return 0


def main(argv: list[str]) -> int:
    raw = read_sources()
    if "--self-test" in argv:
        rc = self_test(raw)
        if rc != 0:
            return rc
    try:
        check(raw)
    except ContractError as e:
        print(e)
        return 1
    print(f"PASS: the dispatcher, the fusion, the buffer walks and the planner ask the dense route record {TAG}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
