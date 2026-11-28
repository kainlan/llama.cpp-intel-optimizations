# The MoE pointer-table lease census (docs/backend/sycl-memory-design.md, "Pointer-table lease census"), pinned in
# source. A kernel that reads an expert pointer table reads raw device pointers, so every expert the table names must
# stay leased until that kernel is done. The table's own leases are replaced behind a barrier on the stream the table's
# readers run on, and each reader either retains its own dispatch bundle after its kernel or is a counted row of the
# census. A new reader, or a replacement that can drop leases with no barrier, turns this red.
import re
from pathlib import Path
from sycl_gate import finish, gate, strip_comments

ROOT = Path(__file__).resolve().parents[1]
SYCL = (ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp").read_text(encoding="utf-8")
MMVQ = (ROOT / "ggml/src/ggml-sycl/mmvq.cpp").read_text(encoding="utf-8")


def section(source: str, begin: str, end: str) -> str:
    start = source.index(begin)
    return source[start:source.index(end, start)]


setter = section(SYCL, "static void ggml_sycl_set_moe_ptr_table_leases", "void ggml_sycl_retain_moe_ptr_table_leases_until_event")
with gate("the lease setter takes its stream by reference, so a replaced lease always has a barrier to wait on"):
    assert re.search(r"std::vector<ggml_sycl::mem_handle>\s+leases,\s*sycl::queue\s*&\s*stream\)", setter)
with gate("no branch drops replaced leases when there is no stream"):
    assert "if (stream)" not in setter
with gate("replaced leases are retained behind a barrier on the stream"):
    assert "retain_handles_until_event(std::move(old_leases), stream.ext_oneapi_submit_barrier())" in setter

# The barrier covers a reader only on the barrier's own queue. Both callers hand the setter ctx.stream(), the queue
# every census reader submits its kernel on; the definition and these two calls are the setter's only code sites.
with gate("the setter's two callers hand it ctx.stream()"):
    upload = section(SYCL, "static const void * const * ggml_sycl_upload_moe_transient_ptr_table(",
                     "static std::vector<moe_layer_transient_ptr_table_slot> ggml_sycl_moe_table_slots_from_view(")
    assert re.search(r"sycl::queue\s*&\s*q\s*=\s*\*ctx\.stream\(\);", upload)
    assert "ggml_sycl_set_moe_ptr_table_leases(extra, device, std::move(leases), q);" in upload
    update = section(SYCL, "bool ggml_sycl_update_moe_ptr_table(ggml_backend_sycl_context &", "BLIND_PRELOAD_THRESHOLD")
    assert re.search(r"sycl::queue\s*\*\s*stream\s*=\s*ctx\.stream\(\);", update)
    assert "ggml_sycl_set_moe_ptr_table_leases(extra, device, std::move(table_leases), *stream);" in update
    assert strip_comments(SYCL).count("ggml_sycl_set_moe_ptr_table_leases(") == 3

# Every reader of a published table snapshots the bundle and retains it after its kernel. The pairs below are the
# census (docs/backend/sycl-memory-design.md); a new moe_ptrs_ptr( reader outside them turns this red.
READERS_MMVQ = 2   # ggml_sycl_mul_mat_id_vec_q: the recording arm and the direct arm (R1)
with gate("mmvq readers are the counted ones"):
    assert MMVQ.count("->moe_ptrs_ptr(ctx.device)") == READERS_MMVQ
with gate("mmvq retains the dispatch bundle behind its kernel"):
    tail = section(MMVQ, "std::vector<ggml_sycl::mem_handle> ptr_table_dispatch_bundle =", "struct mmvq_stream_segment")
    assert "ggml_sycl::retain_handles_until_event(std::move(ptr_table_dispatch_bundle)" in tail

# gs: every snapshot of a dispatch bundle is followed, before the next snapshot, by a retain that consumes it. The six
# sites are the definition, one private-test fixture, and the readers R5a, R5b, R2 and R5c.
SNAP = "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle("
SNAP_DEFINITION = "std::vector<ggml_sycl::mem_handle> ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(const"
SNAP_FIXTURE = "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(&extra, 0, true, true)"
snap_sites = [i for i in range(len(SYCL)) if SYCL.startswith(SNAP, i)]
with gate("gs snapshot count is the census count (definition, one fixture, four readers)"):
    assert len(snap_sites) == 6
for n, begin in enumerate(snap_sites):
    if SNAP_DEFINITION in SYCL[begin - 40:begin + 80] or SYCL.startswith(SNAP_FIXTURE, begin):
        continue
    end = snap_sites[n + 1] if n + 1 < len(snap_sites) else len(SYCL)
    window = SYCL[begin:min(begin + 4000, end)]
    with gate("snapshot at gs line %d is retained" % (SYCL.count("\n", 0, begin) + 1)):
        assert "retain_handles_until_event" in window

# R5d: the hybrid arm of ggml_sycl_mul_mat_id reads the extra's table (or the table its own upload just returned) and
# hands it to mmvq_moe_batched_dispatch with no completion event and no dispatch bundle of its own. R2's and R5c's
# retains are in the other arm. So R5d's cover is the table's persistent leases, which a replacement retains behind a
# barrier on ctx.stream() (the setter, above), and mmvq_moe_batched_dispatch submits on ctx.stream(), the barrier's
# own queue. A bundle retain added here makes R5d event-bound: change its census row, then this gate.
R5D_READ = "expert_ptrs_dev    = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(ctx.device));"
with gate("R5d dispatches the table it read with no bundle of its own, on ctx.stream(), behind the setter's barrier"):
    assert SYCL.count(R5D_READ) == 1
    r5d = section(SYCL, R5D_READ, 'pp_fallback_path        = "pp_mmvq_batched";')
    assert "batched_ok = mmvq_moe_batched_dispatch(" in r5d
    assert "nullptr, nullptr, dispatch_deps.empty() ? nullptr : &dispatch_deps);" in r5d
    assert SNAP not in r5d and "retain_handles_until_event" not in r5d
    batched = section(MMVQ, "bool mmvq_moe_batched_dispatch(ggml_backend_sycl_context &", "\n}\n")
    assert re.search(r"const queue_ptr\s+stream\s*=\s*ctx\.stream\(\);", batched)
    assert "retain_handles_until_event" not in batched

# gs census of `moe_ptrs_ptr(` with comments blanked (one raw occurrence is in a comment in the upload and does not
# count). The 11 code sites:
#   2 private-test fixtures (R5f);
#   1 preload probe, no kernel, in the preload's table check (R5e);
#   6 in the table's own producers: the upload's return (P1), moe_fusion_full_local_ptr_table's three, and
#     ggml_sycl_update_moe_ptr_table's two validity checks (P2);
#   2 kernel readers that read the table directly: the XMX MoE path (R3) and the hybrid arm's batched dispatch (R5d).
# The other reader rows (R2, R5a-R5c) reach the table through a snapshot bundle, counted above. A new site turns
# this red: grade it in the census, then change the number.
GS_MOE_PTRS_PTR_SITES = 11
with gate("gs moe_ptrs_ptr( code sites are the census count"):
    assert strip_comments(SYCL).count("moe_ptrs_ptr(") == GS_MOE_PTRS_PTR_SITES

finish("moe ptr-table lease census source contract: PASS", min_checks=13)
