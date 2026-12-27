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
     nothing of its own, on the facts of that route, and nothing else in the file asks the record.
  C. (consumers) the dispatcher, the fusion, the buffer walks and the int4 and prompt routes ask those readers and
     use the answer. The RMSNorm fusion asks the WoQ rows as if no kernel were forced, so a forced kernel leaves the
     product unfused.
  P. (planner) the f16 slots of a dense weight are reserved from the record, at the load's largest micro-batch, and
     the claim predicates of the f16 arm have one caller in each of the planner and the backend. The inventory does
     not fill planner_n_ubatch, which plan_moe_mmid_workspaces reads before the context's own micro-batch is known.
  F. (facts) what a route accepts hangs on how the weight and the operands look: these come from the tensors and
     the force switches alone.
  D. (debug switch) the dispatch facts, the int4 route's own enable and the planner take the routes switched off from
     one getter, so a plan does not reserve for a route the dispatch has off, or drop a reservation the dispatch
     still reads.

NOT COVERED.  The f16 slots of a Q8_0 weight are planned by their own rule in unified_cache_adapt_zone_inventory, not
from the record, so P says nothing about them. Op support (supports_op) asks no reader: it answers for the type and the
shape, and every route here declines to a later one, so no route makes an operation unsupported.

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
    "ggml_sycl_mmq_src1_ensure_for_graph":     ("ggml_sycl_mmvq_takes_rows", "ggml_sycl_q4_int4_claims",
                                                "ggml_sycl_dense_f16_arm_serves_pp"),
    "ggml_sycl_mmvq_soa_pre_allocate_buffers": ("ggml_sycl_mmvq_takes_rows", "ggml_sycl_dense_f16_arm_serves_pp"),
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


# The guard the int4 claim puts before its question: a node with no operands to make facts from.
INT4_GUARD = (r"if\s*\(\s*!dst\s*\|\|\s*dst->op\s*!=\s*GGML_OP_MUL_MAT\s*\|\|\s*!ggml_sycl_graph_node_is_computed\(dst\)"
              r"\s*\|\|\s*!dst->src\[0\]\s*\|\|\s*!dst->src\[1\]\s*\)\s*\{\s*return\s+false\s*;\s*\}")
FACTS = "ggml_sycl_dense_facts"


def check_readers(main: str) -> None:
    for reader, route in READERS.items():
        body = definition(main, reader, "R")
        asked = calls(body, ACCEPTS)
        if len(asked) != 1 or asked[0][0] != route:
            fail("R", f"{reader} does not ask {ACCEPTS}({route}, ...) exactly once")
        facts = calls(body, FACTS)
        if len(facts) != 1 or facts[0][0] != route:
            fail("R", f"{reader} does not gather the facts of {route}: the facts of another route stop at its types")
        returns = len(re.findall(r"\breturn\b", body))
        if reader == "ggml_sycl_q4_int4_claims":
            if not re.search(INT4_GUARD, body):
                fail("R", f"{reader} has another guard than the one for a node with no operands")
            returns -= 1
        if returns != 1:
            fail("R", f"{reader} returns at {returns} places besides its guard: it decides something itself")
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
    facts = calls(body, FACTS)
    if len(facts) != 1 or facts[0][0] != "route":
        fail("R", f"{PROMPT_READER} does not gather the facts of the route it asks about")
    if not re.search(r"if\s*\(\s*" + ACCEPTS + r"\s*\([^;]*\)\s*\{\s*return\s+true\s*;\s*\}", body) or \
            len(re.findall(r"\breturn\b", body)) != 2 or not re.search(r"return\s+false\s*;\s*$", body):
        fail("R", f"{PROMPT_READER} does not return the record's answer as it is")
    n = len(calls(main, ACCEPTS))
    if n != len(READERS) + 1:
        fail("R", f"{MAIN} asks {ACCEPTS} {n} times, expected {len(READERS) + 1}: a new reader belongs in this gate")
    n = len(calls(main, FACTS)) - 1  # the definition reads as a call
    if n != len(READERS) + 1:
        fail("R", f"{MAIN} gathers the facts {n} times, expected {len(READERS) + 1}")


def check_consumers(main: str) -> None:
    for consumer, readers in CONSUMERS.items():
        body = definition(main, consumer, "C")
        for reader in readers:
            sites = list(re.finditer(r"(?<![\w])" + re.escape(reader) + r"\s*\(", body))
            if not sites:
                fail("C", f"{consumer} does not ask {reader}")
            for site in sites:
                before = body[: site.start()].rstrip()
                if before.endswith((";", "{", "}", "(void)", "static_cast<void>(")):
                    fail("C", f"{consumer} calls {reader} and drops its answer")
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
    if not re.fullmatch(r"ggml_sycl_dense_planned_max_rows\s*\(\s*item\.dense_route_n_ubatch\s*\)", asked[0][1]):
        fail("P", "the record is not asked about rows up to the load's micro-batch")
    reserve = r"desc\.dequant_f16_if_unsupplied_weight_bytes\s*="
    condition = (r"if\s*\(\s*unified_cache_dense_planned_weight\s*\(\s*item\s*,\s*planned\s*\)\s*&&"
                 r"\s*ggml_sycl_dense_planned_f16_from_rows\s*\(\s*planned\s*,\s*ggml_sycl_dense_planned_max_rows"
                 r"\s*\(\s*item\.dense_route_n_ubatch\s*\)\s*\)\s*!=\s*0\s*\)\s*\{[^}]*?")
    if len(re.findall(reserve, planner)) != 1 or not re.search(condition + reserve, adapt, re.S):
        fail("P", "the f16 slots of a dense weight are not reserved under the record's answer alone")
    probe = re.search(r"\bstruct\s+ggml_sycl_dense_probe\s*\{", main)
    if not probe:
        fail("P", f"{MAIN} has no ggml_sycl_dense_probe")
    body = main[probe.end() : closing(main, probe.end() - 1, "{}")]
    claim = "mmq_dequant_f16_plan_claims"
    if len(calls(body, claim)) != 1 or len(calls(main, claim)) != 1:
        fail("P", f"{MAIN} must call {claim} once, in ggml_sycl_dense_probe")
    if not re.search(r"info\.dense_route_n_ubatch\s*=\s*std::max\s*\(\s*\{\s*inventory->n_ubatch\s*,\s*"
                     r"inventory->n_ubatch_context\s*,\s*inventory->n_ubatch_measure\s*\}\s*\)\s*;", main):
        fail("P", "the planner's inventory does not take the load's largest micro-batch")
    if re.search(r"\bplanner_n_ubatch\s*=(?!=)", definition(main, "ggml_sycl_inventory_planner_detail", "P")):
        fail("P", "the inventory fills planner_n_ubatch, which freezes the MMID workspaces at the load's micro-batch")


# field of the facts -> the one value it is given
FACT_PINS = {
    "resident":       r"!ggml_backend_sycl_buffer_is_lazy\(src0->buffer\)\s*&&\s*"
                      r"!\(extra\s*&&\s*extra->optimized_feature\.is_reordered\(\)\)",
    "one_scale":      r"f\.wtype\s*==\s*GGML_TYPE_Q4_K\s*&&\s*extra\s*&&\s*extra->q4_int4_scan\.uniform\(\)",
    "dense_operands": r"dst\s*&&\s*src1->ne\[0\]\s*==\s*f\.k\s*&&\s*ggml_nrows\(src1\)\s*==\s*f\.rows\s*&&\s*"
                      r"!src1->view_src\s*&&\s*ggml_is_contiguous\(src1\)\s*&&\s*dst->ne\[0\]\s*==\s*f\.n\s*&&\s*"
                      r"ggml_nrows\(dst\)\s*==\s*f\.rows\s*&&\s*!dst->view_src\s*&&\s*ggml_is_contiguous\(dst\)",
    "has_scale":      r"ggml_sycl_mul_mat_has_scale\(dst\)",
    "kernel_forced":  r"kernel_forced",
}


def check_facts(main: str) -> None:
    body = definition(main, FACTS, "F")
    for field, value in FACT_PINS.items():
        writes = re.findall(r"\bf\." + field + r"\s*=(?!=)", body)
        if len(writes) != 1 or not re.search(r"\bf\." + field + r"\s*=\s*" + value + r"\s*;", body):
            fail("F", f"{FACTS} does not take {field} from the tensors and the force switches alone")
    if not re.search(r"static\s+const\s+bool\s+kernel_forced\s*=\s*ggml_sycl_force_kernel_env\(\)\.has_value\(\)\s*\|\|"
                     r"\s*std::getenv\(\"GGML_SYCL_FORCE_MMQ\"\)\s*!=\s*nullptr\s*;", body):
        fail("F", f"{FACTS} does not read both ways of forcing a kernel")


def check_switch(main: str, planner: str) -> None:
    getter = "unified_cache_dense_routes_off"
    for code, name, field in ((main, "ggml_sycl_dense_facts", "f"),
                              (planner, "unified_cache_dense_planned_weight", "w")):
        body = definition(code, name, "D")
        if not re.search(r"\b" + field + r"\.off\s*=\s*(?:ggml_sycl::)?" + getter + r"\s*\(\s*\)\s*;", body):
            fail("D", f"{name} does not take the switched-off routes from {getter}")
    if not re.search(getter + r"\s*\(\s*\)\s*>>\s*GGML_SYCL_DENSE_ROUTE_INT4_ROWS\b",
                     definition(main, "ggml_sycl_q4_int4_enabled", "D")):
        fail("D", f"the int4 route's enable does not ask {getter}: its scan and its report ignore the switch")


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
    check_facts(sources[MAIN])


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
    facts  = r"static ggml_sycl_dense_route_facts ggml_sycl_dense_facts\("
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
         sub(r"ggml_sycl_dense_planned_max_rows\(item\.dense_route_n_ubatch\)", "512")),
        ("P", PLANNER, "a second claim site in the planner",
         lambda c: c + "\nstatic bool f() { return mmq_dequant_f16_plan_claims(t, q, h, e, m, d); }\n"),
        ("P", MAIN, "the inventory drops the measured micro-batch",
         sub(r",\s*inventory->n_ubatch_measure \}", " }")),
        ("P", MAIN, "the inventory fills the MMID planner's micro-batch",
         sub(r"info\.dense_route_n_ubatch =",
             "info.planner_n_ubatch = inventory->n_ubatch;\n        info.dense_route_n_ubatch =")),
        ("P", PLANNER, "the reserve takes one more condition",
         sub(r"if \(unified_cache_dense_planned_weight\(item, planned\) &&",
             "if (item.ne[0] > 4096 && unified_cache_dense_planned_weight(item, planned) &&")),
        ("R", MAIN, "a reader returns early",
         sub(r"return ggml_sycl_dense_route_accepts",
             "if (src1->ne[1] == 7) {\n        return false;\n    }\n    return ggml_sycl_dense_route_accepts", mmvq)),
        ("R", MAIN, "a reader gathers another route's facts",
         sub(r"ggml_sycl_dense_facts\(GGML_SYCL_DENSE_ROUTE_MMVQ_ROWS",
             "ggml_sycl_dense_facts(GGML_SYCL_DENSE_ROUTE_INT4_ROWS", mmvq)),
        ("C", MAIN, "a consumer drops the reader's answer",
         sub(r"if \(ggml_sycl_mmvq_takes_rows\(",
             "(void) ggml_sycl_mmvq_takes_rows(mulmat->src[0]);\n    if (never_takes(", fusion)),
        ("C", MAIN, "the Q8_1 walk takes the oneDNN candidate for the route",
         sub(r"ggml_sycl_dense_f16_arm_serves_pp\(", "never_takes(",
             r"static bool ggml_sycl_mmq_src1_ensure_for_graph\(ggml_backend_sycl_context & ctx, "
             r"const ggml_cgraph \* cgraph\) \{")),
        ("F", MAIN, "every weight has one scale", sub(r"f\.one_scale = [^;]*;", "f.one_scale = true;", facts)),
        ("F", MAIN, "a lazy buffer reads as resident",
         sub(r"!ggml_backend_sycl_buffer_is_lazy\(src0->buffer\) && ", "", facts)),
        ("F", MAIN, "a scaled MUL_MAT reads as unscaled",
         sub(r"f\.has_scale\s*= [^;]*;", "f.has_scale = false;", facts)),
        ("F", MAIN, "GGML_SYCL_FORCE_MMQ no longer counts as forced",
         sub(r' \|\| std::getenv\("GGML_SYCL_FORCE_MMQ"\) != nullptr', "", facts)),
        ("F", MAIN, "a view counts as a dense operand",
         sub(r"!src1->view_src &&\s*ggml_is_contiguous\(src1\)", "ggml_is_contiguous(src1)", facts)),
        ("D", MAIN, "the int4 enable ignores the switch",
         sub(r"!\(ggml_sycl::unified_cache_dense_routes_off\(\) >> GGML_SYCL_DENSE_ROUTE_INT4_ROWS & 1u\) &&", "")),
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
