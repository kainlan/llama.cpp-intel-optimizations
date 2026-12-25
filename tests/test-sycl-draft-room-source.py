#!/usr/bin/env python3
"""Source contract: a target model's SYCL plan leaves room for the draft model the process was started with.

Host-only: reads sources, builds nothing, loads no model and touches no device (llama.cpp-wr5u).

What the planner does with an announced draft is checked on values by test-sycl-two-model-placement --arena. This gate
pins the wiring that test cannot see:

  C1  common/ builds the draft's params in one place (common_draft_model), and the MoE cache fit, --fit and the
      announcement all use it; the announcement measures it without a context (common_measure_model_memory), since a
      draft that reads its target cannot have one before the target is loaded;
  C2  the target's load is announced to after the last no-alloc measurement (common_fit_apply) and before the model is
      loaded, by an object of the constructor's scope, so it is taken back on every exit path;
  C3  the announcement is made only for a run with a draft model and a target that can be on SYCL, and not for a
      model-only load; it is taken back in its destructor, also after a throw from the call itself, cannot be copied,
      and a failed measurement warns and loads without it;
  B1  the backend hands the announcement out by proc address; it replaces any earlier one, on SYCL devices only;
  P1  the single-device planner keeps the room once, after the gather-only tables and the routed experts are placed and
      before the dense WOQ copies; the multi-device planner once per device, before anything that reads what is left;
  P2  no planner reads the announcement past the one rule, and the rule moves only get_rows_only entries; the backend
      reads it only to keep the draft's room out of the live KV capacity until the draft is loaded;
  R1  the refit and the ring decision take the plan's kept room out of the capacity they read;
  S1  the preload does not fill the kept room with a dense WOQ copy;
  E1  the example that loads its draft through common_init_from_params gives that load no draft of its own.

`--self-test` also runs each witness mutant below in memory and requires the clause it names to report it.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

COMMON = "common/common.cpp"
BACKEND = "ggml/src/ggml-sycl/ggml-sycl.cpp"
CACHE = "ggml/src/ggml-sycl/unified-cache.cpp"
EXAMPLE = "examples/speculative/speculative.cpp"
FILES = (COMMON, BACKEND, CACHE, EXAMPLE)

SINGLE_PLANNER = "placement_plan compute_placement_plan(const std::vector<placement_tensor_info> & tensor_inventory,"
MULTI_PLANNER = ("placement_plan compute_multi_device_plan(const std::vector<device_budget> & device_budgets, "
                 "const std::vector<placement_tensor_info> & tensor_inventory,")


def strip_comments(src: str) -> str:
    """Blank comments, keeping string literals and the line structure."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c == '"' or (c == "'" and not (i and src[i - 1].isalnum())):
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * src.count("\n", i, j))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def flat(text: str) -> str:
    return " ".join(text.split())


def body_of(text: str, signature: str) -> str:
    """The flattened `{ ... }` body that follows `signature`, or "" if there is none. `signature` is flattened text."""
    whole = flat(text)
    at = whole.find(flat(signature))
    while at >= 0:
        i = at + len(flat(signature))
        depth = flat(signature).count("(") - flat(signature).count(")")
        # the first `{` or `;` outside parentheses decides: a body, or a declaration
        while i < len(whole):
            c = whole[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif depth == 0 and c in "{;":
                break
            i += 1
        if i < len(whole) and whole[i] == "{":
            level = 0
            for j in range(i, len(whole)):
                if whole[j] == "{":
                    level += 1
                elif whole[j] == "}":
                    level -= 1
                    if level == 0:
                        return whole[i:j + 1]
            return ""
        at = whole.find(flat(signature), at + 1)
    return ""


def in_order(body: str, *needles: str) -> bool:
    at = 0
    for needle in needles:
        at = body.find(needle, at)
        if at < 0:
            return False
        at += len(needle)
    return True


def check_c1(tree: dict) -> list:
    problems = []
    common = flat(tree[COMMON])
    if common.count("common_base_params_to_speculative(") != 1:
        problems.append("common.cpp builds the draft params outside common_draft_model, or not at all")
    ctor = body_of(tree[COMMON], "common_draft_model(const common_params & params_tgt, bool spec_mtp)")
    if not ctor:
        problems.append("common_draft_model has no constructor from the target's params")
    elif "cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;" not in ctor or "cparams.n_rs_seq = 0;" not in ctor:
        problems.append("common_draft_model does not set the context type and n_rs_seq of a draft context")
    if "common_draft_model(const common_draft_model &) = delete;" not in common:
        problems.append("common_draft_model can be copied, which would leave mparams pointing into the source")
    for name, signature in (("common_moe_cache_fit", "void common_moe_cache_fit(common_params & params)"),
                            ("common_fit_apply", "void common_fit_apply(common_params & params,"),
                            ("the announcement", "common_draft_announcement::common_draft_announcement(")):
        body = body_of(tree[COMMON], signature)
        if "common_draft_model dft(params, spec_mtp);" not in body:
            problems.append(f"{name} does not build the draft from common_draft_model")
    if "dft.measure(" not in body_of(tree[COMMON], "void common_moe_cache_fit(common_params & params)"):
        problems.append("common_moe_cache_fit measures the draft outside common_draft_model::measure")
    ctor = body_of(tree[COMMON], "common_draft_announcement::common_draft_announcement(")
    if ("common_measure_model_memory(dft.params.model.get_paths(), &dft.mparams, &dft.cparams, devs, log_level);"
            not in ctor):
        problems.append("the announcement does not measure the draft without a context")
    return problems


def check_c2(tree: dict) -> list:
    body = body_of(tree[COMMON], "common_init_result::common_init_result(common_params & params, bool model_only) :")
    body = body or body_of(tree[COMMON], "pimpl(new impl{})")
    if not body:
        return ["common_init_result's constructor was not found"]
    declaration = "const common_draft_announcement draft_announcement(params, mparams, cparams, model_only);"
    if body.count(declaration) != 1 or not in_order(body, "common_fit_apply(params, mparams, cparams);", declaration,
                    "common_model_load(params.model.get_paths(), mparams)", "llama_init_from_model(model, cparams)"):
        return ["the draft is not announced between the last no-alloc measurement and the target's load"]
    # a declaration at the constructor's own level: no brace is open between it and the body's first
    head = body[:body.find(declaration)]
    if head.count("{") - head.count("}") != 1:
        return ["the announcement does not live to the end of the constructor"]
    return []


def check_c3(tree: dict) -> list:
    problems = []
    common = flat(tree[COMMON])
    ctor = body_of(tree[COMMON], "common_draft_announcement::common_draft_announcement(")
    if ("if (model_only || !params.speculative.has_dft() || (mparams.n_gpu_layers == 0 && params.devices.empty())) "
            "{ return; }") not in ctor:
        problems.append("a model-only load, a run without a draft model or a CPU-only target announces one")
    if not in_order(ctor, "try {", "common_measure_model_memory(", "announce = proc;",
                    "proc(devs.data(), bytes.data(), devs.size());", "} catch (const std::exception & e) {",
                    "LOG_WRN("):
        problems.append("a failed measurement does not warn and load without the announcement, or a throw from the "
                        "announcement call leaves it in place")
    dtor = body_of(tree[COMMON], "~common_draft_announcement()")
    if "if (announce != nullptr) { announce(nullptr, nullptr, 0); }" not in dtor:
        problems.append("the announcement is not taken back when its scope ends")
    if "common_draft_announcement(const common_draft_announcement &) = delete;" not in common:
        problems.append("the announcement can be copied, which would take it back early")
    return problems


def check_b1(tree: dict) -> list:
    problems = []
    proc = flat('if (strcmp(name, "ggml_backend_sycl_announce_draft_model") == 0) { '
                'return (void *) ggml_backend_sycl_announce_draft_model; }')
    if proc not in flat(tree[BACKEND]):
        problems.append("the backend does not hand the announcement out by proc address")
    body = body_of(tree[BACKEND], "void ggml_backend_sycl_announce_draft_model(const ggml_backend_dev_t * devs,")
    if not in_order(body, "ggml_sycl::unified_cache_clear_draft_announcement();", "for (size_t i = 0; i < n_devs;",
                    "ggml_backend_dev_backend_reg(devs[i]) == ggml_backend_sycl_reg()",
                    "ggml_sycl::unified_cache_announce_draft_model(ctx->device, bytes[i]);"):
        problems.append("the announcement does not replace the earlier one with the SYCL devices' bytes")
    return problems


def check_p1(tree: dict) -> list:
    problems = []
    single = body_of(tree[CACHE], SINGLE_PLANNER)
    call = "placement_plan_keep_draft_room(plan, device_id, host_budget, remaining);"
    if single.count("placement_plan_keep_draft_room(") != 1 or not in_order(
            single, "for (size_t idx : gather_only_indices)", "planner_recharge_expert_slots(", call,
            "add_dense_woq_alternates(plan, remaining, device_id);"):
        problems.append("the single-device plan does not keep the room between its packing and the WOQ copies")
    multi = body_of(tree[CACHE], MULTI_PLANNER)
    call = ("for (size_t d = 0; d < n_devs; d++) { placement_plan_keep_draft_room(plan, device_budgets[d].device_id, "
            "host_budget, remaining[d], &plan.per_device_vram[d]); }")
    if multi.count("placement_plan_keep_draft_room(") != 1 or not in_order(
            multi, "moe_indices", call, "plan.per_device_non_kv_mmid_vram = plan.per_device_vram;",
            "account_moe_mmid_workspaces(plan, device_budgets)", "placement_plan_size_host_side(",
            "add_dense_woq_alternates(plan, remaining[d], device_budgets[d].device_id);"):
        problems.append("the multi-device plan does not keep the room, per device, before what is left is read")
    return problems


def check_p2(tree: dict) -> list:
    problems = []
    cache = flat(tree[CACHE])
    # the definition, the one rule's read of it
    if cache.count("unified_cache_draft_model_bytes(") != 2:
        problems.append("the announced bytes are read somewhere else than the one rule")
    rule = body_of(tree[CACHE], "static void placement_plan_keep_draft_room(")
    if "if (!seen.get_rows_only || !seen.on_device || seen.target_device != device_id) { continue; }" not in rule:
        problems.append("the rule can move a weight that is not only gathered from")
    if "if (wanted == 0) { return; }" not in rule:
        problems.append("the rule acts on a plan with no draft announced")
    # the backend's one read: while the draft is announced it is not loaded, so the live KV room leaves the kept out
    live = body_of(tree[BACKEND], "static size_t ggml_sycl_kv_capacity_live(")
    if ("if (ggml_sycl::unified_cache_draft_model_bytes(device) != 0) { capacity -= std::min(capacity, "
            "plan.draft_kept_for(device)); }") not in live:
        problems.append("the live KV capacity offers the room kept for a draft that is not loaded yet")
    if flat(tree[BACKEND]).count("unified_cache_draft_model_bytes(") != 1:
        problems.append("the backend reads the announced bytes elsewhere than the live KV capacity")
    return problems


def check_r1(tree: dict) -> list:
    problems = []
    refit = body_of(tree[BACKEND], "ggml_sycl_measure_refit_kv(")
    if ("unified_cache_kv_weight_capacity(device, budget, load_plan.multi_device, nullptr, "
            "load_plan.draft_kept_for(device));") not in refit:
        problems.append("the refit counts the draft's room as KV room")
    ring = body_of(tree[BACKEND], "static size_t ggml_sycl_ring_plan_weight_room(")
    if ("unified_cache_kv_weight_capacity(device, budget, plan.multi_device, nullptr, "
            "plan.draft_kept_for(device));") not in ring:
        problems.append("the ring decision counts the draft's room as weight room")
    capacity = body_of(tree[CACHE], "size_t unified_cache_kv_weight_capacity(int device_id,")
    if "const size_t taken = held + kept_for_draft;" not in capacity or \
            "return capacity > taken ? capacity - taken : 0;" not in capacity:
        problems.append("the capacity does not take the kept room out beside what other models hold")
    return problems


def check_s1(tree: dict) -> list:
    backend = flat(tree[BACKEND])
    guard = re.search(r"const size_t woq_headroom = plan_owner \?(.*?): 512ull \* 1024ull \* 1024ull;", backend)
    if guard is None or "+ plan_owner->draft_kept_for(device)" not in guard.group(1):
        return ["the preload can stage a dense WOQ copy into the room kept for the draft"]
    return []


def check_e1(tree: dict) -> list:
    example = flat(tree[EXAMPLE])
    if not in_order(example, "auto llama_init_tgt = common_init_from_params(params);",
                    "params.model = params.speculative.draft.mparams;", "params.speculative.draft.mparams = {};",
                    "auto llama_init_dft = common_init_from_params(params);"):
        return ["the example's draft load still names a draft model, so it keeps room for itself"]
    return []


CLAUSES = {"C1": check_c1, "C2": check_c2, "C3": check_c3, "B1": check_b1, "P1": check_p1, "P2": check_p2,
           "R1": check_r1, "S1": check_s1, "E1": check_e1}

# (name, clause, file, old, new): `old` must be in the file's text exactly once.
MUTANTS = [
    ("fit-builds-its-own-draft-params", "C1", COMMON,
     "    common_draft_model dft(params, spec_mtp);\n\n    const common_fit_extra_model extra",
     "    common_params params_dft = common_base_params_to_speculative(params);\n\n"
     "    const common_fit_extra_model extra"),
    ("announced-before-the-fit", "C2", COMMON,
     "    common_fit_apply(params, mparams, cparams);\n\n"
     "    // llama.cpp-wr5u: announced after the last no-alloc measurement, and taken back when this scope ends, after "
     "the\n    // target's first context\n"
     "    const common_draft_announcement draft_announcement(params, mparams, cparams, model_only);\n",
     "    const common_draft_announcement draft_announcement(params, mparams, cparams, model_only);\n"
     "    common_fit_apply(params, mparams, cparams);\n"),
    ("announced-in-an-inner-scope", "C2", COMMON,
     "    const common_draft_announcement draft_announcement(params, mparams, cparams, model_only);\n",
     "    { const common_draft_announcement draft_announcement(params, mparams, cparams, model_only); }\n"),
    ("model-only-load-announces", "C3", COMMON,
     "if (model_only || !params.speculative.has_dft() ||", "if (!params.speculative.has_dft() ||"),
    ("cpu-only-target-announces", "C3", COMMON,
     " || (mparams.n_gpu_layers == 0 && params.devices.empty())", ""),
    ("announced-after-the-call", "C3", COMMON,
     "        announce = proc;  // first, so that a throw inside the call still takes the announcement back\n"
     "        proc(devs.data(), bytes.data(), devs.size());\n",
     "        proc(devs.data(), bytes.data(), devs.size());\n        announce = proc;\n"),
    ("measured-with-a-context", "C1", COMMON,
     "common_measure_model_memory(dft.params.model.get_paths(),", "dft.measure_with_context("),
    ("never-taken-back", "C3", COMMON, "        announce(nullptr, nullptr, 0);\n", ""),
    ("measurement-failure-throws", "C3", COMMON,
     "    } catch (const std::exception & e) {\n        LOG_WRN(\"%s: could not measure the draft model",
     "    } catch (const std::bad_alloc & e) {\n        LOG_WRN(\"%s: could not measure the draft model"),
    ("no-proc-address", "B1", BACKEND,
     "return (void *) ggml_backend_sycl_announce_draft_model;", "return nullptr;"),
    ("announcement-accumulates", "B1", BACKEND,
     "    ggml_sycl::unified_cache_clear_draft_announcement();\n    for (size_t i = 0; i < n_devs;",
     "    for (size_t i = 0; i < n_devs;"),
    ("single-plan-keeps-nothing", "P1", CACHE,
     "    placement_plan_keep_draft_room(plan, device_id, host_budget, remaining);\n", ""),
    ("multi-plan-keeps-nothing", "P1", CACHE,
     "        placement_plan_keep_draft_room(plan, device_budgets[d].device_id, host_budget, remaining[d],\n"
     "                                       &plan.per_device_vram[d]);\n", ""),
    ("rule-moves-any-weight", "P2", CACHE,
     "if (!seen.get_rows_only || !seen.on_device", "if (!seen.on_device"),
    ("live-capacity-offers-the-kept-room", "P2", BACKEND,
     "capacity -= std::min(capacity, plan.draft_kept_for(device));", ""),
    ("kept-room-held-after-the-draft-loaded", "P2", BACKEND,
     "if (ggml_sycl::unified_cache_draft_model_bytes(device) != 0) {", "if (plan.draft_kept_for(device) != 0) {"),
    ("refit-ignores-the-kept-room", "R1", BACKEND,
     "nullptr, load_plan.draft_kept_for(device));", "nullptr, 0);"),
    ("ring-ignores-the-kept-room", "R1", BACKEND,
     "plan.multi_device, nullptr,\n                                                       plan.draft_kept_for(device));",
     "plan.multi_device);"),
    ("preload-fills-the-kept-room", "S1", BACKEND, "plan_owner->draft_kept_for(device)", "0"),
    ("example-draft-keeps-its-draft", "E1", EXAMPLE, "    params.speculative.draft.mparams = {};\n", ""),
]


def run(tree: dict) -> list:
    return [f"{name}: {problem}" for name, clause in CLAUSES.items() for problem in clause(tree)]


def self_test(raw: dict) -> list:
    failures = []
    for name, clause, rel, old, new in MUTANTS:
        count = raw[rel].count(old)
        if count != 1:
            failures.append(f"mutant {name}: its text is in {rel} {count} times, not once")
            continue
        mutated = dict(raw)
        mutated[rel] = raw[rel].replace(old, new)
        tree = {k: strip_comments(v) for k, v in mutated.items()}
        if CLAUSES[clause](tree):
            print(f"  mutant {name}: caught by {clause}")
        else:
            failures.append(f"mutant {name}: SURVIVED (clause {clause})")
    return failures


def main(argv: list) -> int:
    raw = {rel: (ROOT / rel).read_text() for rel in FILES}
    failures = run({rel: strip_comments(text) for rel, text in raw.items()})
    if "--self-test" in argv:
        failures += self_test(raw)
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        print(f"test-sycl-draft-room-source: {len(failures)} failure(s)")
        return 1
    print("test-sycl-draft-room-source: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
