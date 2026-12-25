#!/usr/bin/env python3
"""Offline test of scripts/qwen4-decode-ledger.py. Loads no model and opens no GPU."""

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "qwen4-decode-ledger.py"
spec = importlib.util.spec_from_file_location("qwen4_decode_ledger", SCRIPT)
assert spec is not None and spec.loader is not None
ledger = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ledger
spec.loader.exec_module(ledger)

# A two-layer model: layer 0 is recurrent (GDN) and resident, layer 1 is sparse attention (QSA) and hybrid.
N_LAYERS = 2
STEP_US = 1000.0


def event(step, tensor, name, start_us, end_us, status="ok", queue="compute"):
    base = step * 10_000
    out = {
        "name": name,
        "queue_kind": queue,
        "host_submit_begin_us": base + start_us,
        "host_submit_end_us": base + start_us + 1,
        "device_start_ns": int((base + start_us) * 1000),
        "device_end_ns": int((base + end_us) * 1000),
        "timestamp_status": status,
    }
    if tensor is not None:
        out.update(node_step=step, node_tensor=tensor, node_count=100)
    return out


def step_events(step):
    return [
        event(step, "linear_attn_out-0", "mulmat.mmvq.q8_0_soa", 0, 100),  # heavy
        event(step, "ffn_out-0", "sycl.binbcast.add", 150, 160),  # small, after a 50 us gap
        event(step, "Kcur-1", "sycl.rope", 160, 170),  # small
        event(step, "attn_output-1", "fattn.tile", 200, 300),  # heavy, after a 30 us gap
    ]


def capture(extra=(), drop=None, n_steps=3):
    events = []
    for step in range(10, 10 + n_steps):
        events += step_events(step)
    events += list(extra)
    if drop is not None:
        events = [e for e in events if e.get("node_step") != drop]
    return events


def placement(hybrid_layer=1):
    lines = []
    for layer in range(N_LAYERS):
        for role in ("gate", "up", "down"):
            resident = 0 if layer == hybrid_layer and role == "down" else 1
            lines.append(f"[SYCL-Q4R-PLAN] expert layer={layer} role={role} index=0 resident={resident} target=0")
    return "\n".join(lines) + "\n"


def build(events, steps=3, step_us=STEP_US, log=None):
    elapsed = [500.0 + i * step_us for i in range(steps + 1)]
    return ledger.build_ledger(events, log or placement(), elapsed, n_layers=N_LAYERS)


GDN, QSA, HYBRID = "resident GDN", "resident QSA", "hybrid"


class LedgerTest(unittest.TestCase):
    def test_classes_follow_the_load_log_and_the_tensor_names(self):
        out = build(capture())
        self.assertEqual(out["layer_class"], {0: GDN, 1: HYBRID})
        self.assertEqual(build(capture(), log=placement(hybrid_layer=9))["layer_class"], {0: GDN, 1: QSA})

    def test_busy_gaps_and_launches_per_step(self):
        row = build(capture())["classes"][GDN]
        self.assertEqual((row["busy_us"], row["gap_us"], row["launches"], row["small_us"]), (110.0, 50.0, 2.0, 10.0))
        self.assertEqual(build(capture())["classes"][HYBRID]["gap_us"], 30.0)

    def test_the_recurrence_kernel_is_not_a_small_op(self):
        extra = [event(s, "linear_attn_state-0", "gdn.delta_net", 100, 130) for s in (10, 11, 12)]
        self.assertEqual(build(capture(extra))["classes"][GDN]["small_us"], 10.0)

    def test_a_record_without_a_submit_time_does_not_move_the_step_window(self):
        untimed = [dict(event(s, "ffn_out-0", "sycl.memcpy.graph_safe", 0, 1), host_submit_begin_us=0,
                        host_submit_end_us=0) for s in (10, 11, 12)]
        loose = [event(s, None, "sycl.memcpy.mem_ops", 110, 130) for s in (10, 11, 12)]
        with_untimed, without = (build(capture(e))["classes"] for e in (untimed + loose, loose))
        self.assertEqual(with_untimed["no node context"]["gap_us"], without["no node context"]["gap_us"])

    def test_planted_overlap_is_counted_once(self):
        # Two more copy launches inside layer 0's heavy kernel, one of them also a second class's time.
        extra = [event(s, "ffn_out-0", "sycl.binbcast.mul", 20, 60) for s in (10, 11, 12)]
        extra += [event(s, "Kcur-1", "sycl.memcpy.mem_ops", 90, 110, queue="copy") for s in (10, 11, 12)]
        out = build(capture(extra))
        self.assertEqual(out["classes"][GDN]["busy_us"], 110.0)
        self.assertEqual(out["classes"][GDN]["small_us"], 10.0)  # the planted MUL hides under the matmul
        self.assertEqual(out["busy_us"], 230.0)  # 220 plus the 10 us of the copy that no other launch covers
        self.assertEqual(out["cross_class_overlap_us"], 10.0)

    def test_unknown_time_is_reported_and_never_spread(self):
        base = build(capture())
        extra = []
        for s in (10, 11, 12):
            extra.append(event(s, None, "sycl.memcpy.mem_ops", 110, 130))  # timed, but no node
            extra.append(event(s, "ffn_out-0", "sycl.binbcast.add", 400, 400, status="query_failed"))
            extra.append(event(s, "node_7", "sycl.binbcast.add", 320, 330))  # no layer in the name
        out = build(capture(extra))
        for name in (GDN, HYBRID):
            self.assertEqual(out["classes"][name]["busy_us"], base["classes"][name]["busy_us"])
        self.assertEqual(out["classes"]["no node context"]["busy_us"], 20.0)
        self.assertEqual(out["classes"]["rest"]["busy_us"], 10.0)
        self.assertEqual(out["classes"][GDN]["untimed"], 1.0)
        self.assertEqual(out["unexplained_us"], STEP_US - out["busy_us"])

    def ordered(self, *more):
        """step_events with graph positions: layer 0 at nodes 10 and 20, layer 1 at 30 and 40."""
        out = []
        for s in (10, 11, 12):
            out += [dict(e, node_idx=10 * i) for i, e in enumerate(step_events(s), start=1)]
            out += [dict(event(s, tensor, "sycl.unary", at, at + 5), **({} if idx is None else {"node_idx": idx}))
                    for tensor, idx, at in more]
        return build(out)["classes"]

    def test_a_launch_between_two_of_one_layer_belongs_to_it(self):
        base = build(capture())["classes"]
        got = self.ordered(("node_15", 15, 120), (None, None, 130), ("node_35", 35, 180))
        self.assertEqual(got[GDN]["small_us"], base[GDN]["small_us"] + 10.0)  # one by node order, one by submit order
        self.assertEqual(got[HYBRID]["small_us"], base[HYBRID]["small_us"] + 5.0)
        self.assertEqual((got["rest"]["launches"], got["no node context"]["launches"]), (0.0, 0.0))

    def test_a_launch_between_two_layers_belongs_to_neither(self):
        got = self.ordered(("node_5", 5, 1), ("node_25", 25, 162), (None, None, 163), ("node_99", 99, 400))
        self.assertEqual((got["rest"]["launches"], got["no node context"]["launches"]), (3.0, 1.0))

    def test_interleaved_layers_are_refused(self):
        with self.assertRaisesRegex(ledger.LedgerError, "interleave"):
            self.ordered(("ffn_out-0", 35, 180))

    def test_route_markers_are_not_launches(self):
        extra = [event(s, "ffn_out-0", "mulmat.dispatch.entry", 5, 5, status="host_span_only", queue="host")
                 for s in (10, 11, 12)]
        row = build(capture(extra))["classes"][GDN]
        self.assertEqual((row["launches"], row["untimed"]), (2.0, 0.0))

    def test_a_missing_step_is_refused(self):
        with self.assertRaisesRegex(ledger.LedgerError, "missing step"):
            build(capture(drop=11))
        with self.assertRaisesRegex(ledger.LedgerError, "missing step"):
            build(capture(n_steps=2))

    def test_a_step_without_one_layer_is_refused(self):
        events = [e for e in capture() if not (e["node_step"] == 11 and e["node_tensor"].endswith("-1"))]
        with self.assertRaisesRegex(ledger.LedgerError, "step 11 .*layer"):
            build(events)

    def test_a_capture_without_the_step_counter_is_refused(self):
        events = [dict(e, node_step=-1) for e in capture()]
        with self.assertRaisesRegex(ledger.LedgerError, "GGML_SYCL_TIMELINE"):
            build(events)

    def test_prompt_computes_before_the_decode_steps_are_left_out(self):
        prompt = [dict(e, node_count=90) for e in step_events(9)]
        self.assertEqual(build(capture(prompt))["busy_us"], 220.0)

    def test_a_torn_load_log_is_refused(self):
        log = "\n".join(placement().splitlines()[:-1]) + "\n"
        with self.assertRaisesRegex(ledger.LedgerError, "torn"):
            build(capture(), log=log)

    def test_decision_needs_both_ends_of_the_bracket(self):
        # Resident layers here: 10 us small ops, 50 us of gaps.
        small = [event(s, "ffn_out-0", "sycl.binbcast.add", 400, 500) for s in (10, 11, 12)]
        self.assertEqual(build(capture(small))["decision_2_3"]["verdict"], "GO")  # small ops alone reach 10%
        self.assertEqual(build(capture(), step_us=STEP_US)["decision_2_3"]["verdict"], "NO-GO")
        self.assertEqual(build(capture(), step_us=500.0)["decision_2_3"]["verdict"], "NOT DECIDED")

    def test_the_gap_bound_never_exceeds_the_real_steps_idle_time(self):
        # A replayed step of 225 us leaves 5 us that are not kernels, whatever the unreplayed capture shows.
        self.assertEqual(build(capture(), step_us=225.0)["decision_2_3"]["upper_us"], 15.0)

    def test_attention_share_decides_package_4(self):
        out = ledger.attention_decision(per_layer_us=10.0, qsa_layers=10, step_us=1000.0)
        self.assertEqual(out["verdict"], "BUILD FOR SPEED")
        out = ledger.attention_decision(per_layer_us=4.0, qsa_layers=10, step_us=1000.0)
        self.assertEqual(out["verdict"], "BUILD ONLY AS THE KERNEL 5 AND 10 NEED")

    def test_command_line_prints_the_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "raw.json").write_text(json.dumps({"kernels": [], "raw_events": capture()}))
            (root / "log").write_text(placement())
            (root / "manifest.json").write_text(json.dumps({"elapsed_us": [500, 1500, 2500, 3500]}))
            text = ledger.run([f"--raw={root / 'raw.json'}", f"--log={root / 'log'}",
                               f"--manifest={root / 'manifest.json'}", f"--layers={N_LAYERS}"])
        self.assertIn("| resident GDN |", text)
        self.assertIn("packages 2 and 3: NO-GO", text)


if __name__ == "__main__":
    unittest.main()
