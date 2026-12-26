#!/usr/bin/env python3
"""Source contract: a target model's SYCL plan leaves room for the draft model the process was started with.

Host-only: reads sources, builds nothing, loads no model and touches no device (llama.cpp-wr5u).

What the planner does with an announced draft is checked on values by test-sycl-two-model-placement --arena. This gate
pins the wiring that test cannot see:

  C1  common/ builds the draft's params in one place (common_draft_model), and the MoE cache fit, --fit and the
      announcement all use it; the announcement measures it without a context (common_measure_model_memory), since a
      draft that reads its target cannot have one before the target is loaded, and with an F16 KV, which is what the
      planner that places the draft charges;
  C2  the target's load is announced to after the last no-alloc measurement (common_fit_apply) and before the model is
      loaded, by an object of the constructor's scope, so it is taken back on every exit path;
  C3  the announcement is made only for a run with a draft model and a target that can be on SYCL, and not for a
      model-only load; it is taken back in its destructor, also after a throw from the call itself, cannot be copied,
      and a failed measurement warns and loads without it;
  C4  the measure binds a layer kept on the CPU to CPU buffers (no GPU host type among the CPU's), and counts weights
      and context memory each by common_measure_memory_figure(), which test-llama-draft-memory checks on values;
  B1  the backend hands the announcement out by proc address; it replaces any earlier one, on SYCL devices only, and
      adds what the draft's load takes beyond its bytes;
  P1  the single-device planner keeps the room once, after the gather-only tables and the routed experts are placed and
      before the dense WOQ copies; the multi-device planner once per device, before anything that reads what is left;
  P2  no planner reads the announcement past the one rule, and the rule moves only get_rows_only entries; the backend
      reads it only while the draft is not loaded, to leave the room out and to record what KV took of it;
  R1  the ring decision leaves the plan's kept room out of the capacity it reads, the dry run's KV fit does not, and
      records what the KV took;
  K1  the target's KV comes before the draft: the "-c" hints and a publish's KV fits read the live capacity with the
      kept room in it, a probe's fit without it, and a publish records what the KV took before the ring is admitted;
  K2  the draft's room costs no context at the prompt ring either: the admission gets the capacity with nothing kept and
      the kept room beside it, only a publish may use the room, and what a reserved ring took of it is recorded,
      with an arena only;
  L1  a compute buffer that spills into the KV zone takes no draft's room in silence: after its hold-spill check, the
      auto -ub trial loses a rung above the default, and only such a rung, when the backend says the zone no longer
      holds that room;
      The question is wired from its proc lookup to the trial (both builds), and it is asked once more after the
      context's final reserve, to warn only;
  S1  the preload does not fill the kept room with a dense WOQ copy;
  D1  the load stage runs the smaller-attention-scratch step once, after the ring decision and before the plan is taken,
      with the plan it made last, and refuses the load with it; the load's entry ensure asks for no ceiling; the measure
      counts the draft's layers and announces them, and the early pass says nothing of the draft's room (the step
      itself: test-sycl-two-model-placement --zones-cap);
  D2  the environment's cap takes no ceiling; the ceiling moves only where the arena can be rebuilt, a moved cap
      rebuilds, the teardown asserts that nothing holds the arena, and the step puts the published terms back before it
      sizes the zones;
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
FIT = "common/fit.cpp"
CONTEXT = "src/llama-context.cpp"
FILES = (COMMON, BACKEND, CACHE, EXAMPLE, FIT, CONTEXT)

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
                            ("the announcement's measure", "common_draft_measure common_draft_model_measure(")):
        body = body_of(tree[COMMON], signature)
        if "common_draft_model dft(params, spec_mtp);" not in body:
            problems.append(f"{name} does not build the draft from common_draft_model")
    if "dft.measure(" not in body_of(tree[COMMON], "void common_moe_cache_fit(common_params & params)"):
        problems.append("common_moe_cache_fit measures the draft outside common_draft_model::measure")
    measure = body_of(tree[COMMON], "common_draft_measure common_draft_model_measure(")
    if not in_order(measure, "dft.cparams.type_k = GGML_TYPE_F16;", "dft.cparams.type_v = GGML_TYPE_F16;",
                    "common_measure_model_memory(dft.params.model.get_paths(), &dft.mparams, &dft.cparams, draft.devs, "
                    "log_level, &draft.n_layer, &draft.n_weights, &draft.context);"):
        problems.append("the announcement does not measure the draft without a context and with an F16 KV")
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
    if not in_order(ctor, "try {", "common_draft_model_measure(params, mparams, cparams, log_level);",
                    "const ggml_sycl_target_kv_shape target = { cparams.n_seq_max, cparams.kv_unified, "
                    "cparams.swa_full };", "announce = proc;",
                    "proc(draft.devs.data(), draft.bytes.data(), draft.devs.size(), draft.n_layer, draft.n_weights, "
                    "&target);",
                    "} catch (const std::exception & e) {", "LOG_WRN("):
        problems.append("a failed measurement does not warn and load without the announcement, or a throw from the "
                        "announcement call leaves it in place")
    dtor = body_of(tree[COMMON], "~common_draft_announcement()")
    if "if (announce != nullptr) { announce(nullptr, nullptr, 0, 0, 0, nullptr); }" not in dtor:
        problems.append("the announcement is not taken back when its scope ends")
    if "common_draft_announcement(const common_draft_announcement &) = delete;" not in common:
        problems.append("the announcement can be copied, which would take it back early")
    return problems


def check_c4(tree: dict) -> list:
    problems = []
    measure = body_of(tree[FIT], "std::vector<size_t> common_measure_model_memory(")
    if not in_order(measure, "mparams_copy.no_alloc = true;", "mparams_copy.no_host = true;", "llama_model_ptr model("):
        problems.append("a layer kept on the CPU can bind the GPU's host buffer type, and count on the card")
    if not in_order(measure, "common_measure_memory_figure(true, host, dev, devs, cpu_dev);",
                    "common_measure_memory_figure(false, host, dev, devs, cpu_dev);",
                    "bytes[at_weights] += mb.model;", "bytes[at_context] += mb.context;"):
        problems.append("the measure does not count the weights and the context memory each by the figure rule")
    return problems


def check_b1(tree: dict) -> list:
    problems = []
    proc = flat('if (strcmp(name, "ggml_backend_sycl_announce_draft_model") == 0) { '
                'return (void *) ggml_backend_sycl_announce_draft_model; }')
    if proc not in flat(tree[BACKEND]):
        problems.append("the backend does not hand the announcement out by proc address")
    body = body_of(tree[BACKEND], "void ggml_backend_sycl_announce_draft_model(const ggml_backend_dev_t * devs,")
    if not in_order(body, "ggml_sycl::unified_cache_clear_draft_announcement();",
                    "ggml_sycl::unified_cache_announce_target_kv_shape(target->n_seq_max, target->kv_unified, "
                    "target->swa_full);", "for (size_t i = 0; i < n_devs;",
                    "ggml_backend_dev_backend_reg(devs[i]) == ggml_backend_sycl_reg()",
                    "ggml_sycl::unified_cache_announce_draft_model(ctx->device, bytes[i] + rounding);"):
        problems.append("the announcement does not replace the earlier one with the SYCL devices' bytes")
    if ("const size_t rounding = n_kv_layers * ggml_sycl::kv_alloc_slack_per_layer + "
            "n_weights * ggml_sycl::tlsf_allocator::block_grain;") not in body:
        problems.append("the announced bytes leave out the draft's KV slack or its weights' rounding")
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
    # the backend's two reads: while the draft is announced it is not loaded, so the live KV room can leave the kept
    # out, and what KV takes of it is recorded
    kept = body_of(tree[BACKEND], "static size_t ggml_sycl_draft_room_kept(")
    if "return ggml_sycl::unified_cache_draft_model_bytes(device) != 0 ? plan.draft_kept_for(device) : 0;" not in kept:
        problems.append("room stays kept for a draft that is no longer announced")
    live = body_of(tree[BACKEND], "static size_t ggml_sycl_kv_capacity_live(")
    if "if (keep_draft_room) { capacity -= std::min(capacity, ggml_sycl_draft_room_kept(plan, device)); }" not in live:
        problems.append("the live KV capacity offers the room kept for a draft that is not loaded yet")
    take = body_of(tree[BACKEND], "static void ggml_sycl_kv_takes_draft_room(")
    record = body_of(tree[BACKEND], "static void ggml_sycl_draft_room_record(")
    if not in_order(take, "const size_t kept = ggml_sycl_draft_room_kept(plan, device);", "if (kept == 0) { return; }",
                    "ggml_sycl_draft_room_record(",
                    "ggml_sycl::kv_draft_room_left(kept, headroom, ggml_sycl_device_kv_bytes_with_slack(plan, "
                    "device)));") or \
            not in_order(record, "if (left >= kept) { return; }", "plan.draft_kept_bytes[device] = left;"):
        problems.append("what KV takes of the kept room is not recorded on the plan, or is after the draft loaded")
    if flat(tree[BACKEND]).count("unified_cache_draft_model_bytes(") != 1:
        problems.append("the backend reads the announced bytes somewhere else than ggml_sycl_draft_room_kept")
    return problems


def check_r1(tree: dict) -> list:
    problems = []
    refit = body_of(tree[BACKEND], "ggml_sycl_measure_refit_kv(")
    if not in_order(refit, "unified_cache_kv_weight_capacity(device, budget, load_plan.multi_device);",
                    "ggml_sycl::plan_runtime_kv_residency(fit_in);",
                    "ggml_sycl_kv_takes_draft_room(plan, devices[i], headroom[i]);"):
        problems.append("the dry run's KV fit cannot use the draft's room, or does not record what the KV took of it")
    ring = body_of(tree[BACKEND], "static size_t ggml_sycl_ring_plan_weight_room(")
    if ("unified_cache_kv_weight_capacity(device, budget, plan.multi_device, nullptr, "
            "plan.draft_kept_for(device));") not in ring:
        problems.append("the ring decision counts the draft's room as weight room")
    capacity = body_of(tree[CACHE], "size_t unified_cache_kv_weight_capacity(int device_id,")
    if "const size_t taken = held + kept_for_draft;" not in capacity or \
            "return capacity > taken ? capacity - taken : 0;" not in capacity:
        problems.append("the capacity does not take the kept room out beside what other models hold")
    return problems


def check_k1(tree: dict) -> list:
    problems = []
    hint = body_of(tree[BACKEND], "static uint32_t ggml_sycl_largest_fitting_n_ctx_live(")
    if "ggml_sycl_kv_capacity_live(plan, d, admitted, ring_device, false);" not in hint:
        problems.append("the -c hint leaves out room the KV may use")
    txn = body_of(tree[BACKEND], "ggml_sycl_run_runtime_context_transaction(ggml_backend_t backend,")
    if not in_order(txn, "ggml_sycl_kv_capacity_live(next_plan, device, nullptr, ctx->device, probe_mode)",
                    "ggml_sycl_kv_capacity_live(next_plan, in.devices[i], nullptr, ctx->device, false);"):
        problems.append("a publish's KV fit does not read the kept room, or a probe's does")
    if not in_order(txn, "if (!probe_mode) { const std::vector<int> kv_devices",
                    "ggml_sycl_kv_takes_draft_room(next_plan, device, "
                    "ggml_sycl_kv_capacity_live(next_plan, device, admitted_kv, ctx->device, false));",
                    "ggml_sycl_kv_capacity_live(next_plan, ctx->device, admitted_kv, ctx->device, false);"):
        problems.append("a publish does not record what its KV took before the ring is admitted, or the ring's "
                        "capacity has the kept room taken off already")
    # the definition and the five calls above: another caller has to say which side it is on
    if flat(tree[BACKEND]).count("ggml_sycl_kv_capacity_live(") != 6:
        problems.append("the live KV capacity has a caller this gate does not know")
    return problems


def check_k2(tree: dict) -> list:
    problems = []
    txn = body_of(tree[BACKEND], "ggml_sycl_run_runtime_context_transaction(ggml_backend_t backend,")
    if not in_order(txn, "ring_kv_zone.draft_kept_bytes = ggml_sycl_draft_room_kept(next_plan, ctx->device);",
                    "ggml_sycl_replan_pp_moe_onednn_ring(ctx->device, ring_n_ubatch, probe_mode, &ring_kv_zone, "
                    "&ring_draft_left);"):
        problems.append("the ring is not admitted beside the room the plan keeps")
    if not in_order(txn, "&ring_draft_left);", 'return refuse("PP MoE oneDNN scratch ring does not fit");',
                    'ggml_sycl_draft_room_record(next_plan, ctx->device, "the prompt ring", ring_draft_left);'):
        problems.append("what the ring took of the kept room is not recorded on the plan")
    replan = body_of(tree[BACKEND], "static ggml_sycl_ring_replan_result ggml_sycl_replan_pp_moe_onednn_ring(")
    if ("decided = ggml_sycl::pp_moe_onednn_admit_ring_beside_draft(admit_in, kv_zone ? kv_zone->draft_kept_bytes : 0, "
            "!probe_mode);") not in replan:
        problems.append("a publish's ring can be refused for a draft's room, or a probe's can take it")
    if not in_order(replan, "const ggml_sycl::pp_moe_onednn_ring_admission & admission = decided.ring;",
                    "if (arena && !admission.admit) {",
                    "reserve_pp_moe_onednn_scratch(weight_slot_bytes, new_activation_slot_bytes, "
                    "new_output_slot_bytes, ring_depth)) {",
                    "if (arena && draft_left_bytes && kv_zone && "
                    "decided.draft_kept_bytes < kv_zone->draft_kept_bytes) { "
                    "*draft_left_bytes = decided.draft_kept_bytes; }"):
        problems.append("the ring's answer is not the try that decided, or the room it took is not handed back after "
                        "the reserve")
    return problems


def check_l1(tree: dict) -> list:
    problems = []
    trial = body_of(tree[CONTEXT], "auto try_candidate = [&](uint32_t c) -> const char *")
    if not in_order(trial, "!hold_spill_fn(sb.backend, c, &rung_largest_ub)",
                    "if (draft_room_fn && c > fallback_ubatch) { for (auto & sb : sycl_backends) { "
                    "if (!draft_room_fn(sb.backend)) {",
                    "sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN, c);",
                    "cparams.pipeline_parallel = pipeline_parallel_before_reserve;",
                    "sched_matches_last_good = false;", "return \"the draft model's room\";",
                    "sycl_host_hooks.commit_host_holders(sb.backend);"):
        problems.append("a rung above the default -ub can win without the draft model's room, or the default rung is "
                        "asked for it")
    room = body_of(tree[BACKEND], "bool ggml_backend_sycl_planned_draft_room_fits(ggml_backend_t backend)")
    if not in_order(room, "const size_t kept = ggml_sycl_draft_room_kept(*plan, device);",
                    "ggml_sycl::unified_cache_kv_vram_available(device, plan->multi_device);",
                    "ggml_sycl::kv_zone_holds_draft_room(kept, free_bytes)"):
        problems.append("the backend does not weigh the KV zone's free bytes against the room the plan keeps")
    if "return (void *) ggml_backend_sycl_planned_draft_room_fits;" not in flat(tree[BACKEND]):
        problems.append("the trial's question has no proc address")
    # a lost line below switches the check off with everything else green
    proc = body_of(tree[CONTEXT], "llama_context_sycl_draft_room_proc(ggml_backend_dev_t dev)")
    if 'llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_planned_draft_room_fits")' not in proc:
        problems.append("a DL build looks the trial's question up by another name")
    prepare = body_of(tree[CONTEXT], "void llama_context::sycl_auto_ubatch_prepare(ggml_type type_k, ggml_type type_v)")
    for needle, problem in (
            ("auto draft_room_fn = &ggml_backend_sycl_planned_draft_room_fits;", "a direct build"),
            ("auto draft_room_fn = llama_context_sycl_draft_room_proc(first_dev);", "a DL build"),
            ("prep->draft_room_fn = draft_room_fn;", "the prepared trial")):
        if needle not in prepare:
            problems.append(f"{problem} does not carry the draft's room question")
    select = body_of(tree[CONTEXT], "void llama_context::sycl_select_auto_ubatch()")
    if "auto draft_room_fn = prep.draft_room_fn;" not in select:
        problems.append("the trial does not take the draft's room question from what was prepared")
    ctor = flat(tree[CONTEXT])
    if not in_order(ctor, "sched_reserve(); } auto_ubatch_prep.reset();",
                    "llama_context_sycl_note_draft_room(backends, cparams.n_ubatch);"):
        problems.append("nothing says after the final reserve that the draft's room is gone")
    note = body_of(tree[CONTEXT], "static void llama_context_sycl_note_draft_room(")
    if "if (!draft_room_fn(backend.get())) { LLAMA_LOG_WARN(" not in note:
        problems.append("the question after the final reserve is not asked, or its answer is not logged")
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


def check_d1(tree: dict) -> list:
    problems = []
    backend = flat(tree[BACKEND])
    if backend.count("unified_cache_plan_draft_scratch_cap(") != 1 or not in_order(
            backend, "switch (ggml_sycl_stage_drop_displacing_ring(ctx->device, plan_candidate, published_before)) {",
            "case ggml_sycl_stage_ring_drop::DROPPED: candidate_with_room = false; "
            "plan_candidate = plan_single_device(candidate_with_room);",
            "if (!ggml_sycl::unified_cache_plan_draft_scratch_cap( ctx->device, plan_candidate, published_before, "
            "ggml_sycl_load_arena_options(), [&] { return plan_single_device(candidate_with_room); }, &refusal)) {",
            "return false; } have_plan = true;"):
        problems.append("the stage does not run the smaller-scratch step on the plan it takes")
    entry = body_of(tree[BACKEND], "static bool ggml_sycl_ensure_load_arena_zones(int device, "
                    "ggml_sycl::zone_arena_refusal & refusal)")
    if not in_order(entry, "options.graph_direct_cap_ceiling = 0;",
                    "ggml_sycl::unified_cache_ensure_planned_arena_zones(device, &refusal, options)"):
        problems.append("a load can start under the ceiling an earlier draft asked for")
    early = body_of(tree[BACKEND], "static int ggml_sycl_compute_placement_plan_early_impl(")
    if not in_order(early, "const ggml_sycl::draft_room_quiet_scope draft_room_quiet;",
                    "if (!compute_and_store_plan_for_inventory(ctx, vram_budget, budget_pct)) {"):
        problems.append("the early pass says what the draft gets, from a plan the late pass makes again")
    record = body_of(tree[BACKEND], "void ggml_backend_sycl_record_draft_measure(const ggml_sycl_tensor_inventory * "
                     "inventory,")
    needs = body_of(tree[BACKEND], "static void ggml_sycl_announce_draft_zone_needs(int device, "
                    "const ggml_sycl_draft_measure & measure)")
    if (('measure.weight_bytes += t.size; if (t.name.rfind("blk.", 0) == 0) { measure.layer_weight_bytes += t.size; '
         "measure.n_layer = std::max(measure.n_layer, "
         "static_cast<uint32_t>(std::atoi(t.name.c_str() + 4)) + 1);") not in record or
            "unified_cache_announce_draft_layers(measure.weight_bytes, measure.layer_weight_bytes, measure.n_layer);"
            not in needs):
        problems.append("the cap choice and the line on what a draft does not get are not told the draft's layers")
    return problems


def check_d2(tree: dict) -> list:
    problems = []
    cap = body_of(tree[CACHE], "static size_t onednn_graph_scratch_direct_cap_bytes(size_t plan_time_available_bytes, "
                  "size_t ceiling = 0)")
    if not in_order(cap, "if (env_mb >= 0) { return static_cast<size_t>(env_mb) * 1024ull * 1024ull; }",
                    "return ceiling == 0 ? cap : std::min(cap, ceiling);"):
        problems.append("a ceiling can lower the cap the environment names")
    ensure = body_of(tree[CACHE], "bool unified_cache::ensure_planned_arena_zones(zone_arena_refusal * refusal,")
    if not in_order(ensure, "if (!arena_active() || zone_arena_rebuild_allowed(arena_read_holders(used))) { "
                    "graph_cap_ceiling = *options.graph_direct_cap_ceiling;",
                    "if (!surplus_asked && !graph_cap_moves && (zones_sufficient || options.give_back != nullptr)) {"):
        problems.append("the ceiling moves under a live handle, or a moved cap keeps the arena")
    if "GGML_ASSERT(zone_arena_rebuild_allowed(holders)); compute_arena_unbind();" not in ensure:
        problems.append("the teardown does not assert that nothing holds the arena")
    step = body_of(tree[CACHE], "bool unified_cache_plan_draft_scratch_cap(int device_id,")
    if not in_order(step, "published_before.restore(device_id);",
                    "if (!cache->ensure_planned_arena_zones(refusal, options)) {", "plan = replan();"):
        problems.append("the step sizes the zones with a discarded plan's terms, or does not plan again")
    return problems


CLAUSES = {"C1": check_c1, "C2": check_c2, "C3": check_c3, "C4": check_c4, "B1": check_b1, "P1": check_p1, "P2": check_p2,
           "R1": check_r1, "K1": check_k1, "K2": check_k2, "L1": check_l1, "S1": check_s1,
           "E1": check_e1, "D1": check_d1, "D2": check_d2}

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
     "        proc(draft.devs.data(), draft.bytes.data(), draft.devs.size(), draft.n_layer, draft.n_weights, &target);\n",
     "        proc(draft.devs.data(), draft.bytes.data(), draft.devs.size(), draft.n_layer, draft.n_weights, &target);\n"
     "        announce = proc;\n"),
    ("measured-with-a-context", "C1", COMMON,
     "common_measure_model_memory(dft.params.model.get_paths(),", "dft.measure_with_context("),
    ("never-taken-back", "C3", COMMON, "            announce(nullptr, nullptr, 0, 0, 0, nullptr);\n", ""),
    ("told-one-sequence", "C3", COMMON, "{ cparams.n_seq_max, cparams.kv_unified,", "{ 1, cparams.kv_unified,"),
    ("target-shape-dropped", "B1", BACKEND,
     "        ggml_sycl::unified_cache_announce_target_kv_shape(target->n_seq_max, target->kv_unified, "
     "target->swa_full);\n", ""),
    ("measurement-failure-throws", "C3", COMMON,
     "    } catch (const std::exception & e) {\n        LOG_WRN(\"%s: could not measure the draft model",
     "    } catch (const std::bad_alloc & e) {\n        LOG_WRN(\"%s: could not measure the draft model"),
    ("cpu-layer-counted-on-the-card", "C4", FIT, "    mparams_copy.no_host            = true;\n", ""),
    ("weights-counted-by-the-context-rule", "C4", FIT,
     "common_measure_memory_figure(true, host, dev, devs, cpu_dev);",
     "common_measure_memory_figure(false, host, dev, devs, cpu_dev);"),
    ("no-proc-address", "B1", BACKEND,
     "return (void *) ggml_backend_sycl_announce_draft_model;", "return nullptr;"),
    ("announcement-accumulates", "B1", BACKEND,
     "    ggml_sycl::unified_cache_clear_draft_announcement();\n", ""),
    ("announced-with-the-draft-kv-types", "C1", COMMON,
     "    dft.cparams.type_k = GGML_TYPE_F16;\n    dft.cparams.type_v = GGML_TYPE_F16;\n", ""),
    ("announced-without-rounding", "B1", BACKEND, "bytes[i] + rounding);", "bytes[i]);"),
    ("single-plan-keeps-nothing", "P1", CACHE,
     "    placement_plan_keep_draft_room(plan, device_id, host_budget, remaining);\n", ""),
    ("multi-plan-keeps-nothing", "P1", CACHE,
     "        placement_plan_keep_draft_room(plan, device_budgets[d].device_id, host_budget, remaining[d],\n"
     "                                       &plan.per_device_vram[d]);\n", ""),
    ("rule-moves-any-weight", "P2", CACHE,
     "if (!seen.get_rows_only || !seen.on_device", "if (!seen.on_device"),
    ("live-capacity-offers-the-kept-room", "P2", BACKEND,
     "capacity -= std::min(capacity, ggml_sycl_draft_room_kept(plan, device));", ""),
    ("kept-room-held-after-the-draft-loaded", "P2", BACKEND,
     "return ggml_sycl::unified_cache_draft_model_bytes(device) != 0 ? plan.draft_kept_for(device) : 0;",
     "return plan.draft_kept_for(device);"),
    ("take-not-recorded", "P2", BACKEND, "    plan.draft_kept_bytes[device] = left;\n", ""),
    ("dry-run-holds-the-kept-room-back", "R1", BACKEND,
     "ggml_sycl::unified_cache_kv_weight_capacity(device, budget, load_plan.multi_device);",
     "ggml_sycl::unified_cache_kv_weight_capacity(device, budget, load_plan.multi_device, nullptr,\n"
     "                                                        load_plan.draft_kept_for(device));"),
    ("dry-run-records-no-take", "R1", BACKEND,
     "        ggml_sycl_kv_takes_draft_room(plan, devices[i], headroom[i]);\n", ""),
    ("hint-leaves-out-the-kept-room", "K1", BACKEND,
     "ggml_sycl_kv_capacity_live(plan, d, admitted, ring_device, /*keep_draft_room=*/false);",
     "ggml_sycl_kv_capacity_live(plan, d, admitted, ring_device, /*keep_draft_room=*/true);"),
    ("publish-fit-leaves-out-the-kept-room", "K1", BACKEND,
     "/*keep_draft_room=*/probe_mode));", "/*keep_draft_room=*/true));"),
    ("probe-takes-the-draft-room", "K1", BACKEND,
     "/*keep_draft_room=*/probe_mode));", "/*keep_draft_room=*/false));"),
    ("publish-records-no-take", "K1", BACKEND,
     "ggml_sycl_kv_takes_draft_room(next_plan, device,", "ggml_sycl_kv_reads_draft_room(next_plan, device,"),
    ("ring-capacity-already-less-the-room", "K1", BACKEND,
     "ggml_sycl_kv_capacity_live(next_plan, ctx->device, admitted_kv, ctx->device, /*keep_draft_room=*/false);",
     "ggml_sycl_kv_capacity_live(next_plan, ctx->device, admitted_kv, ctx->device, /*keep_draft_room=*/true);"),
    ("ring-told-of-no-kept-room", "K2", BACKEND,
     "    ring_kv_zone.draft_kept_bytes  = ggml_sycl_draft_room_kept(next_plan, ctx->device);\n", ""),
    ("draft-costs-a-context-at-the-ring", "K2", BACKEND,
     "kv_zone->draft_kept_bytes : 0,\n                                                                   !probe_mode);",
     "kv_zone->draft_kept_bytes : 0,\n                                                                   false);"),
    ("probe-takes-the-draft-room-at-the-ring", "K2", BACKEND,
     "kv_zone->draft_kept_bytes : 0,\n                                                                   !probe_mode);",
     "kv_zone->draft_kept_bytes : 0,\n                                                                   true);"),
    ("ring-take-not-handed-back", "K2", BACKEND,
     "            *draft_left_bytes = decided.draft_kept_bytes;\n", ""),
    ("ring-take-not-recorded", "K2", BACKEND,
     '    ggml_sycl_draft_room_record(next_plan, ctx->device, "the prompt ring", ring_draft_left);\n', ""),
    ("ring-takes-room-without-an-arena", "K2", BACKEND,
     "if (arena && draft_left_bytes && kv_zone", "if (draft_left_bytes && kv_zone"),
    ("rung-never-asked-for-the-draft-room", "L1", CONTEXT, "if (!draft_room_fn(sb.backend)) {", "if (false) {"),
    ("default-rung-asked-for-the-draft-room", "L1", CONTEXT,
     "draft_room_fn && c > fallback_ubatch", "draft_room_fn && c >= fallback_ubatch"),
    ("draft-room-question-has-no-proc", "L1", BACKEND,
     "return (void *) ggml_backend_sycl_planned_draft_room_fits;", "return nullptr;"),
    ("draft-room-weighed-as-nothing", "L1", BACKEND,
     "ggml_sycl::kv_zone_holds_draft_room(kept, free_bytes)", "ggml_sycl::kv_zone_holds_draft_room(0, free_bytes)"),
    ("draft-room-proc-under-another-name", "L1", CONTEXT,
     '"ggml_backend_sycl_planned_draft_room_fits"));', '"ggml_backend_sycl_planned_draft_room"));'),
    ("direct-build-has-no-question", "L1", CONTEXT,
     "hold_spill_fits;\n    auto draft_room_fn = &ggml_backend_sycl_planned_draft_room_fits;",
     "hold_spill_fits;\n    auto draft_room_fn = nullptr;"),
    ("dl-build-has-no-question", "L1", CONTEXT,
     "= llama_context_sycl_draft_room_proc(first_dev);", "= nullptr;"),
    ("question-not-prepared", "L1", CONTEXT, "    prep->draft_room_fn        = draft_room_fn;\n", ""),
    ("trial-does-not-take-the-question", "L1", CONTEXT, "= prep.draft_room_fn;", "= nullptr;"),
    ("no-note-after-the-final-reserve", "L1", CONTEXT,
     "            llama_context_sycl_note_draft_room(backends, cparams.n_ubatch);\n", ""),
    ("note-never-asks", "L1", CONTEXT, "if (!draft_room_fn(backend.get())) {", "if (false) {"),
    ("ring-ignores-the-kept-room", "R1", BACKEND,
     "plan.multi_device, nullptr,\n                                                       plan.draft_kept_for(device));",
     "plan.multi_device);"),
    ("preload-fills-the-kept-room", "S1", BACKEND, "plan_owner->draft_kept_for(device)", "0"),
    ("example-draft-keeps-its-draft", "E1", EXAMPLE, "    params.speculative.draft.mparams = {};\n", ""),
    ("stage-takes-no-smaller-scratch", "D1", BACKEND,
     "[&] { return plan_single_device(candidate_with_room); }, &refusal)) {",
     "[&] { return plan_candidate; }, &refusal)) {"),
    ("early-pass-not-quiet", "D1", BACKEND,
     "    const ggml_sycl::draft_room_quiet_scope draft_room_quiet;\n", ""),
    ("load-starts-under-an-old-ceiling", "D1", BACKEND,
     "    options.graph_direct_cap_ceiling             = 0;\n", ""),
    ("draft-layers-not-announced", "D1", BACKEND,
     "    ggml_sycl::unified_cache_announce_draft_layers(measure.weight_bytes, measure.layer_weight_bytes, "
     "measure.n_layer);\n", ""),
    ("ceiling-over-the-environment", "D2", CACHE,
     "        return static_cast<size_t>(env_mb) * 1024ull * 1024ull;\n    }\n    static constexpr size_t kOneGiB",
     "        return std::min(ceiling, static_cast<size_t>(env_mb) * 1024ull * 1024ull);\n    }\n"
     "    static constexpr size_t kOneGiB"),
    ("ceiling-moves-under-a-live-handle", "D2", CACHE,
     "if (!arena_active() || zone_arena_rebuild_allowed(arena_read_holders(used))) {", "if (true) {"),
    ("moved-cap-keeps-the-arena", "D2", CACHE, "!surplus_asked && !graph_cap_moves &&", "!surplus_asked &&"),
    ("teardown-not-asserted", "D2", CACHE, "        GGML_ASSERT(zone_arena_rebuild_allowed(holders));\n", ""),
    ("trial-terms-size-the-zones", "D2", CACHE, "            published_before.restore(device_id);\n", ""),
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
