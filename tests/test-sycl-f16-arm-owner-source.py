#!/usr/bin/env python3
"""The f16 dequant arm reads an SOA plane through the owner the resolver names, and a refusal fails the graph.

With comments blanked, in ggml-sycl.cpp, ggml_sycl_dequant_f16_from_loaded_layout:
  1. The function asks for no owner of its own: it names neither ggml_sycl_acquire_weight_layout nor a data_handle
     slot, and calls ggml_sycl_own_soa_plane(src0, ctx.device, loaded, &plane) once, on the resolver's answer.
  D. The function declares owner exactly once, initialized by that call, and never assigns it again; plane is assigned
     only by its nullptr declaration. With string literals blanked, the token owner occurs only in the declaration and
     in { std::move(owner) } in the retain call, so nothing moves, swaps or empties owner.
  2. A null plane is refused by name, "the SOA plane has no owner the arm can hold", ahead of the converter.
  3. The ready event is chained with ggml_sycl_chain_ready_event_if_needed(*stream, loaded,
     ggml_sycl_chain_same_queue_identity(*stream, &stream_identity), GGML_SYCL_READY_QUERY_SITE_MUL_MAT_WEIGHT) ahead
     of the SOA converter call to_fp16(plane, ...).
  4. After the SOA converter call the function passes std::move(owner) to retain_handles_until_event.
  5. The function body has no .wait(, ->wait( and no wait_and_throw(.
In ggml_sycl_own_soa_plane:
  L. A partial view, then an answer that is not an SOA plane on the device, returns first, with the plane left null.
  R. An answer with a retention of its own (the resolver's fallback to a cache pointer) is held by that retention.
  O. A plane in the tensor's own range is held by make_data_ptr_handle's handle for that pointer.
  W. Any other plane is held by a cache lease, and is read through that lease, not from the resolver's answer, whose
     retention ends at return.
And in ggml_sycl_op_mul_mat_call and ggml_sycl_op_mul_mat:
  6. The helper's body is one try around call() whose first catch is catch (const ggml_sycl_fallback_error &) with a
     body of throw; alone (the form check-sycl-alloc-zone-contract accepts as a guard), followed by a
     catch (const std::exception & e) whose body still reaches ggml_sycl_error( (the abort every other exception took
     through SYCL_CHECK). Both op(ctx, src0, src1, dst, ...) calls in ggml_sycl_op_mul_mat go through
     ggml_sycl_op_mul_mat_call([&] { op(...); }), and neither is wrapped in CHECK_TRY_ERROR, whose catch-all would turn
     the refusal into SYCL_CHECK's abort.

--self-test applies one mutant per claim (more for some) and requires each to fail the claim it targets; a mutant
whose target text is not found fails the self-test.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYCL = ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp"
F16_SIG = "static void ggml_sycl_dequant_f16_from_loaded_layout("
MUL_MAT_SIG = "static bool ggml_sycl_op_mul_mat(ggml_backend_sycl_context & ctx,"
HELPER_SIG = "static void ggml_sycl_op_mul_mat_call(call_t && call)"
OWN_SIG = "static ggml_sycl::mem_handle ggml_sycl_own_soa_plane("
OP_CALL = re.compile(r"\bop\(ctx, src0, src1, dst,")
GUARDED_CALL = re.compile(r"\bggml_sycl_op_mul_mat_call\(\[&\]\s*\{\s*op\(ctx, src0, src1, dst,")
CONVERTER = "to_fp16(plane, dst_f16, ne, stream);"
NO_OWNER = 'refuse("f16 dequant arm: the SOA plane has no owner the arm can hold");'
TAKE = r"ggml_sycl::mem_handle\s+owner\s*=\s*ggml_sycl_own_soa_plane\(src0, ctx\.device, loaded, &plane\);"
# The forms the token owner may appear in, each exactly once (string literals blanked).
OWNER_FORMS = (TAKE, r"retain_handles_until_event\(\s*\{\s*std::move\(owner\)\s*\}")
REFUSE_NULL = re.compile(r"if \(plane == nullptr\) \{\s*" + re.escape(NO_OWNER) + r"\s*\}")
PARTIAL = (r"if \(src0->view_src && ggml_nbytes\(src0\) != ggml_nbytes\(src0->view_src\)\) "
           r"\{\s*return \{\};\s*\}")
NOT_SOA = re.compile(r"\*plane = nullptr;\s*" + PARTIAL + r"\s*if \(!loaded "
                     r"\|\| !loaded\.on_device \|\| loaded\.layout != GGML_LAYOUT_SOA\) "
                     r"\{\s*return \{\};\s*\}")
RETAINED = re.compile(r"if \(loaded\.retention\) \{\s*\*plane = loaded\.ptr;\s*return \*loaded\.retention;\s*\}")
OWN_RANGE = re.compile(r"if \(loaded\.ptr == src0->data\) \{\s*\*plane = loaded\.ptr;\s*"
                       r"return make_data_ptr_handle\(src0, device, loaded\.ptr\);\s*\}")
LEASE = re.compile(r"ggml_sycl::mem_handle lease = ggml_sycl_acquire_weight_layout\(src0, device, GGML_LAYOUT_SOA\);"
                   r"\s*\*plane\s*= lease\.resolve\(device\)\.ptr;\s*return lease;\s*\}")
CHAIN = re.compile(r"ggml_sycl_chain_ready_event_if_needed\(\*stream,\s*loaded,\s*ggml_sycl_chain_same_queue_identity\("
                   r"\*stream,\s*&stream_identity\),\s*GGML_SYCL_READY_QUERY_SITE_MUL_MAT_WEIGHT\);")
HELPER_BODY = re.compile(r"\{\s*try\s*\{\s*call\(\);\s*\}\s*"
                         r"catch \(const ggml_sycl_fallback_error &\) \{(?P<guard>[^{}]*)\}"
                         r"\s*catch \(const std::exception & e\) \{(?P<general>[^{}]*)\}\s*\}")
C1 = "1 the arm takes its owner from ggml_sycl_own_soa_plane alone"
CD = "D owner is declared once, from that call"
CA = "D owner is never assigned again"
CP = "D plane is assigned once, by its declaration"
CU = "D owner occurs only in its two allowed forms, each once"
C2 = "2 a null plane is refused by name ahead of the converter"
C3 = "3 the ready event is chained, same-queue aware, before the converter"
C4_RETAIN = "4 the owner is retained until the converter's read"
C5 = "5 no host wait in the arm"
CL = "L a partial view and a non-SOA or off-device answer return first, plane null"
CR = "R a resolver retention holds its plane"
CO = "O an own-range plane is held by the data pointer's handle"
CW = "W a cache plane is read through the lease that holds it"
C6_GUARD = "6 the helper rethrows a refusal ahead of the general catch"
C6_GENERAL = "6 the helper's general catch still aborts through ggml_sycl_error"
C6_CALLS = "6 both op calls go through the helper"
C6_MACRO = "6 no op call is wrapped in CHECK_TRY_ERROR"


def blank_comments(text):
    text = re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), text)
    return re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)


def block_end(text, open_at):
    """Index one past the brace that closes the block opened at `open_at`, or -1."""
    depth = 0
    for i in range(open_at, len(text)):
        depth += text[i] == "{"
        depth -= text[i] == "}"
        if depth == 0:
            return i + 1
    return -1


def body(text, signature):
    """The brace-balanced body after the first occurrence of `signature`, or '' if absent."""
    start = text.find(signature)
    if start < 0:
        return ""
    open_at = text.find("{", start)
    end = block_end(text, open_at) if open_at >= 0 else -1
    return text[open_at:end] if end >= 0 else ""


def blank_strings(text):
    return re.sub(r'"(?:\\.|[^"\\\n])*"', lambda m: '"' + " " * (len(m.group(0)) - 2) + '"', text)


def owner_only_in_forms(f):
    code = blank_strings(f)
    spans = []
    for form in OWNER_FORMS:
        hits = list(re.finditer(form, code))
        if len(hits) != 1:
            return False
        spans.append(hits[0].span())
    tokens = [m.start() for m in re.finditer(r"\bowner\b", code)]
    return len(tokens) == len(OWNER_FORMS) and all(
        sum(a <= tok < b for a, b in spans) == 1 for tok in tokens)


def claims(sycl):
    f = body(sycl, F16_SIG)
    own = body(sycl, OWN_SIG)
    converter_at = f.find(CONVERTER)
    refusal = REFUSE_NULL.search(f)
    chain = CHAIN.search(f)
    retain = re.search(r"retain_handles_until_event\(\{\s*std::move\(owner\)\s*\}", f)
    helper = HELPER_BODY.fullmatch(body(sycl, HELPER_SIG))
    m = body(sycl, MUL_MAT_SIG)
    order = [NOT_SOA.search(own), RETAINED.search(own), OWN_RANGE.search(own), LEASE.search(own)]
    in_order = all(order) and [x.start() for x in order] == sorted(x.start() for x in order)
    return {
        C1: "ggml_sycl_acquire_weight_layout(" not in f and "data_handle[" not in f and
            f.count("ggml_sycl_own_soa_plane(") == 1,
        CD: len(re.findall(r"\bmem_handle\s+owner\b", f)) == 1 and re.search(TAKE, f) is not None,
        CA: len(re.findall(r"\bowner\s*=(?!=)", f)) == 1,
        CP: len(re.findall(r"\bplane\s*=(?!=)", f)) == 1 and "plane = nullptr;" in " ".join(f.split()),
        CU: owner_only_in_forms(f),
        C2: refusal is not None and refusal.start() < converter_at,
        C3: chain is not None and 0 <= chain.start() < converter_at,
        C4_RETAIN: retain is not None and 0 <= converter_at < retain.start(),
        C5: f != "" and re.search(r"(\.|->)wait\(|wait_and_throw\(", f) is None,
        CL: in_order,
        CR: RETAINED.search(own) is not None,
        CO: OWN_RANGE.search(own) is not None,
        CW: LEASE.search(own) is not None,
        C6_GUARD: helper is not None and re.fullmatch(r"\s*throw;\s*", helper.group("guard")) is not None,
        C6_GENERAL: helper is not None and "ggml_sycl_error(" in helper.group("general"),
        C6_CALLS: len(OP_CALL.findall(m)) == 2 and len(GUARDED_CALL.findall(m)) == 2,
        C6_MACRO: m != "" and re.search(r"CHECK_TRY_ERROR\(\s*op\(", m) is None,
    }


def check(sycl):
    return [name for name, ok in claims(sycl).items() if not ok]


def mutate(text, signature, pattern, repl, nth=0):
    """`text` with the `nth` match of `pattern` inside the body after `signature` replaced by literal `repl`."""
    start = text.find(signature)
    inner = body(text, signature)
    if start < 0 or not inner:
        return text
    matches = list(re.finditer(pattern, inner))
    if len(matches) <= nth:
        return text
    hit = matches[nth]
    at = text.find(inner, start)
    return text[:at] + inner[:hit.start()] + repl + inner[hit.end():] + text[at + len(inner):]


def mutants(sycl):
    """(name, the claim it must fail, mutated text)."""
    arm = lambda pattern, repl, nth=0: mutate(sycl, F16_SIG, pattern, repl, nth)
    helper = lambda pattern, repl: mutate(sycl, HELPER_SIG, pattern, repl)
    mul_mat = lambda pattern, repl, nth=0: mutate(sycl, MUL_MAT_SIG, pattern, repl, nth)
    own = lambda pattern, repl: mutate(sycl, OWN_SIG, pattern, repl)
    lease = "ggml_sycl_acquire_weight_layout(src0, ctx.device, GGML_LAYOUT_SOA)"
    return [
        ("arm takes its own cache lease", C1,
         arm(TAKE, f"ggml_sycl::mem_handle owner = {lease}; plane = owner.resolve(ctx.device).ptr;")),
        ("shadowing owner before the converter", CD,
         arm(re.escape(CONVERTER), "{ ggml_sycl::mem_handle owner; } " + CONVERTER)),
        ("owner emptied after the call", CA, arm(re.escape(CONVERTER), "owner = {}; " + CONVERTER)),
        ("plane reassigned before the converter", CP,
         arm(re.escape(CONVERTER), "plane = (void *) src0_dd_i; " + CONVERTER)),
        ("owner moved into a temporary before the converter", CU,
         arm(re.escape(CONVERTER), "(void) ggml_sycl::mem_handle(std::move(owner)); " + CONVERTER)),
        ("owner swapped with an empty handle", CU,
         arm(re.escape(CONVERTER), "{ ggml_sycl::mem_handle empty; std::swap(owner, empty); } " + CONVERTER)),
        ("null plane accepted", C2, arm(REFUSE_NULL.pattern, "")),
        ("ready event not chained", C3, arm(CHAIN.pattern, "")),
        ("ready event chained without the same-queue identity", C3,
         arm(CHAIN.pattern, "ggml_sycl_chain_ready_event_if_needed(*stream, loaded);")),
        ("owner not retained", C4_RETAIN, arm(r"\{\s*std::move\(owner\)\s*\}", "{}")),
        ("host wait added", C5, arm(re.escape(CONVERTER), CONVERTER + " stream->wait();")),
        ("helper takes a plane for a partial view", CL, own(PARTIAL, "")),
        ("helper accepts an off-device answer", CL, own(r"!loaded\.on_device \|\|\s*", "")),
        ("helper drops the resolver's retention", CR, own(r"return \*loaded\.retention;", "return {};")),
        ("helper leaves an own-range plane unheld", CO,
         own(r"return make_data_ptr_handle\(src0, device, loaded\.ptr\);", "return {};")),
        ("helper reads the resolver's pointer past the lease", CW,
         own(r"lease\.resolve\(device\)\.ptr", "loaded.ptr")),
        ("helper loses its rethrow", C6_GUARD,
         helper(r"catch \(const ggml_sycl_fallback_error &\) \{\s*throw;\s*\}\s*", "")),
        ("helper's rethrow does more than rethrow", C6_GUARD,
         helper(r"catch \(const ggml_sycl_fallback_error &\) \{\s*throw;",
                "catch (const ggml_sycl_fallback_error &) { GGML_LOG_ERROR(\"refused\\n\"); throw;")),
        ("helper's general catch emptied", C6_GENERAL,
         helper(r"catch \(const std::exception & e\) \{[^{}]*\}", "catch (const std::exception & e) { (void) e; }")),
        ("first op call bypasses the helper", C6_CALLS, mul_mat(r"\bggml_sycl_op_mul_mat_call\(\[&\]", "([&]", 0)),
        ("second op call back under CHECK_TRY_ERROR", C6_MACRO,
         mul_mat(OP_CALL.pattern, "SYCL_CHECK(CHECK_TRY_ERROR(op(ctx, src0, src1, dst,", 1)),
    ]


def main():
    sycl = blank_comments(SYCL.read_text())
    failed = check(sycl)
    if failed:
        print("f16 arm owner source contract failed: " + ", ".join(failed), file=sys.stderr)
        return 1
    if "--self-test" in sys.argv:
        for name, target, text in mutants(sycl):
            if text == sycl:
                print(f"f16 arm owner source contract: mutant '{name}' did not apply", file=sys.stderr)
                return 1
            caught = check(text)
            if target not in caught:
                print(f"f16 arm owner source contract: mutant '{name}' was not caught by '{target}' "
                      f"(failed: {caught})", file=sys.stderr)
                return 1
            print(f"f16 arm owner source contract: mutant '{name}' caught by '{target}'")
    print("f16 arm owner source contract: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
