#!/usr/bin/env python3
"""Calculate Muse-Glimmer-1.5-30B hardware references from read-only GGUF metadata.

Example: python3 -B scripts/glimmer-roofline.py /models/Muse-Glimmer-1.5-30B-*.gguf
Type check: MYPYPATH=gguf-py mypy --follow-imports=silent scripts/glimmer-roofline.py

Fixed work: empty prefix, TG128 sequential steps or PP512 in one ubatch with
one output row. Count each non-embedding weight once per pass (including norms),
one embedding row per token, and two ops per linear or causal attention MAC.
Ignore padding, KV/activation traffic, dequantization, softmax, elementwise ops,
launches and transfers. Useful bytes are not physical bus counters. Compare the
whole phase, even with CPU blocks: these are ideal GPU references, not predicted
hybrid ceilings. Never add CPU bandwidth or lower a target for partial residency.

Intel ARK: decimal memory bandwidth, Xe cores, max dynamic clock, dense INT8 TOPS:
https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html
https://www.intel.com/content/www/us/en/products/sku/242615/intel-arc-pro-b50-graphics/specifications.html
FP16 is a derived Xe2 dense XMX max-clock reference, not a published ARK rate:
8 engines/core x 128 MAC/engine/cycle x 2 ops. At twice that op rate, INT8
rounds to the published 367/170 TOPS. The 1:2 ratio agrees with Intel Triton's
Xe2 B580 DPAS reference (116.74 FP16 TFLOPS vs 233 INT8 TOPS, ARK SKU 241598).
See docs/plans/2026-09-01-sycl-utilization-plan.md section 0 and
https://github.com/intel/intel-xpu-backend-for-triton/blob/d59f0850be042cadbd3be05f78db2df9c1ac32d5/benchmarks/gpu_info.json
Neither peak is sustained throughput or a native Q4_K/Q8_0 kernel rate.
"""

import argparse
import importlib.util
import json
import math
import re
import statistics
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gguf-py'))
from gguf import GGML_QUANT_SIZES, GGUFReader
from gguf import GGMLQuantizationType as Quant

# Xe cores and max dynamic MHz. The group screen does not change the target.
XE2 = {'B70': (32, 2800), 'B50': (16, 2600)}
FP16_OPS_PER_CORE_CYCLE = 2048
# GB/s, derived dense FP16 TFLOPS, published dense INT8 TOPS (separate reference).
CARDS: dict[str, tuple[float, float, int | None]] = {
    'B70': (608, math.prod(XE2['B70']) * FP16_OPS_PER_CORE_CYCLE / 1e6, 367),
    'B50': (224, math.prod(XE2['B50']) * FP16_OPS_PER_CORE_CYCLE / 1e6, 170),
}
LAYERS, EMBED, FFN, VOCAB = 52, 6656, 19968, 202048
HEADS, KV_HEADS, DIM = 32, 2, 128
# Device records behind the 80% plan, 2026-12-21.
PROFILE = ROOT / 'docs/plans/2026-12-21-glimmer-b70-profile.txt'
WARM_PROFILE = ROOT / 'docs/plans/2026-12-22-glimmer-b70-warm-profile.txt'


def shapes():
    # src/models/muse-glimmer.cpp, GGML dimension order. Reject other architectures.
    expected = {'token_embd.weight': (EMBED, VOCAB), 'output.weight': (EMBED, VOCAB),
                'output_norm.weight': (EMBED,)}
    q, kv = HEADS * DIM, KV_HEADS * DIM
    block = {
        'attn_q': (EMBED, q), 'attn_k': (EMBED, kv), 'attn_v': (EMBED, kv),
        'attn_gate': (EMBED, q), 'attn_output': (q, EMBED),
        'ffn_up': (EMBED, FFN), 'ffn_gate': (EMBED, FFN), 'ffn_down': (FFN, EMBED),
        'attn_norm': (EMBED,), 'attn_q_norm': (DIM,), 'attn_k_norm': (DIM,),
        'post_attention_norm': (EMBED,), 'ffn_norm': (EMBED,), 'post_ffw_norm': (EMBED,),
    }
    for i in range(LAYERS):
        expected.update({f'blk.{i}.{key}.weight': shape for key, shape in block.items()})
    return expected


def inventory(tensors):
    expected = shapes()
    weight_bytes = row_bytes = linear = gathered = 0
    by_type: dict[str, int] = {}
    for t in tensors:
        shape = expected.pop(t.name, None)
        dims = tuple(map(int, t.shape))
        if not shape or dims[:len(shape)] != shape or any(d != 1 for d in dims[len(shape):]):
            raise ValueError(f'unexpected or duplicate tensor: {t.name} {dims}')
        block, size = GGML_QUANT_SIZES[t.tensor_type]
        if (t.n_elements != math.prod(shape) or shape[0] % block or
                t.n_bytes != math.prod(shape) // block * size):
            raise ValueError(f'invalid element/byte count for {t.name}')
        if t.name == 'token_embd.weight':
            row_bytes = int(t.n_bytes) // VOCAB
            continue
        weight_bytes += int(t.n_bytes)
        key = t.tensor_type.name
        by_type[key] = by_type.get(key, 0) + int(t.n_bytes)
        if len(shape) == 2:
            linear += int(t.n_elements)
            # Final-layer get_rows is AFTER SDPA but BEFORE gate, O, FFN and head.
            if t.name == 'output.weight' or t.name.startswith((
                    f'blk.{LAYERS - 1}.attn_gate.', f'blk.{LAYERS - 1}.attn_output.', f'blk.{LAYERS - 1}.ffn_')):
                gathered += int(t.n_elements)
    if expected:
        raise ValueError(f'missing tensor: {next(iter(expected))}')
    return {'non_embedding_bytes': weight_bytes, 'bytes_by_type': by_type, 'embedding_row_bytes': row_bytes,
            'linear_mac_per_row': linear, 'after_gather_mac_per_row': gathered}


def validate_causal(fields):
    field = fields.get('muse-glimmer.attention.causal')
    if field is not None and field.contents() is not True:
        raise ValueError('expected causal attention')


def read_weights(path):
    try:
        reader = GGUFReader(path, mode='r')  # mmap views only; never access tensor.data
    except IndexError as exc:
        raise ValueError(f'{path}: truncated GGUF metadata') from exc
    validate_causal(reader.fields)
    fields = {'general.architecture': 'muse-glimmer', 'muse-glimmer.block_count': LAYERS,
              'muse-glimmer.attention.head_count': HEADS, 'muse-glimmer.attention.head_count_kv': KV_HEADS,
              'muse-glimmer.attention.key_length': DIM, 'muse-glimmer.attention.value_length': DIM,
              'muse-glimmer.attention.sliding_window': 2048}
    for key, value in fields.items():
        if key not in reader.fields or reader.fields[key].contents() != value:
            raise ValueError(f'{path}: expected {key} = {value}')
    return inventory(reader.tensors)


def phase(weights, tokens):
    if tokens not in (128, 512):
        raise ValueError('expected TG128 or PP512')
    passes = 1 if tokens == 512 else tokens
    useful = weights['non_embedding_bytes'] * passes + tokens * weights['embedding_row_bytes']
    linear = tokens * weights['linear_mac_per_row'] - (tokens - passes) * weights['after_gather_mac_per_row']
    # QK and PV each see n*(n+1)/2 causal pairs: both phases fit inside SWA.
    attention = LAYERS * HEADS * DIM * tokens * (tokens + 1)
    return {'tokens': tokens, 'useful_bytes': useful, 'linear_mac': linear, 'attention_mac': attention,
            'useful_ops': 2 * (linear + attention)}


def roofline(work, gbps, fp16_tflops):
    if not all(math.isfinite(x) and x > 0 for x in (gbps, fp16_tflops)):
        raise ValueError('both hardware peaks must be finite and positive')
    memory = gbps * 1e9 * work['tokens'] / work['useful_bytes']
    compute = fp16_tflops * 1e12 * work['tokens'] / work['useful_ops']
    peak = min(memory, compute)
    target = 0.8 * peak
    if not math.isfinite(memory) or not math.isfinite(compute) or target == 0:
        raise ValueError('hardware peaks outside supported rate range')
    return {'memory_tps': memory, 'fp16_equivalent_tps': compute, 'roof_tps': peak, 'target_80_tps': target}


def prompt_budget(weights, gbps, fp16_tflops):
    """Cost the 512-row products only. The last-row gather excludes the head and five final products.

    The write time is a traffic scenario, not a bound on fused or cache-resident kernels.
    Multiply one_full_ffn_required_tops by the full blocks on an executor to ignore other work.
    For a serial all-GPU schedule, compare gate + up + down time with full_ffn_block_budget_ms.
    This optimistic average reserves only peak FP16 time for all remaining MACs, including
    the last layer's single-row FFN. It is not a target per product or a hybrid estimate.
    """
    work = phase(weights, 512)
    seconds = work['tokens'] / roofline(work, gbps, fp16_tflops)['target_80_tps']
    batched = weights['linear_mac_per_row'] - weights['after_gather_mac_per_row']
    # The FFN denominator has the largest time multiplier in this report.
    if not math.isfinite(seconds * 1e12):
        raise ValueError('hardware peaks outside supported prompt budget range')
    full_blocks = LAYERS - 1
    ffn_ops = 2 * work['tokens'] * 3 * EMBED * FFN
    other_seconds = (work['useful_ops'] - full_blocks * ffn_ops) / (fp16_tflops * 1e12)
    block_seconds = (seconds - other_seconds) / full_blocks
    return {
        'target_ms': seconds * 1e3,
        'full_ffn_blocks': full_blocks,
        'other_fp16_peak_ms': other_seconds * 1e3,
        'full_ffn_block_budget_ms': block_seconds * 1e3,
        'full_ffn_required_tflops': ffn_ops / (block_seconds * 1e12),
        'batched_linear_weights': batched,
        'batched_linear_peak_ms': 2 * work['tokens'] * batched / (fp16_tflops * 1e9),
        'expanded_fp16_bytes': 2 * batched,
        'expanded_write_at_peak_ms': 2 * batched / (gbps * 1e6),
        'one_full_ffn_required_tops': ffn_ops / (seconds * 1e12),
    }


def serial_ffn_screen(block_ms, cores, max_mhz, rows=512, columns=64):
    """Necessary clock for three serial projections, not a hardware-wide bound.

    Each workgroup owns an entire output tile through K. At least one core
    executes ceil(groups / cores) groups per projection, even with perfect
    overlap on that core. Count K256 panels, not group latency or waves.
    """
    if (rows <= 0 or columns <= 0 or 512 % rows or FFN % columns or EMBED % columns
            or FFN % 256 or EMBED % 256):
        raise ValueError('expected whole output tiles and K256 panels')

    up_groups = (512 // rows) * (FFN // columns)
    down_groups = (512 // rows) * (EMBED // columns)
    up_panels, down_panels = EMBED // 256, FFN // 256

    def ceil_per_core(count):
        return (count + cores - 1) // cores

    busy = 2 * ceil_per_core(up_groups) * up_panels + ceil_per_core(down_groups) * down_panels
    # Ignore the SwiGLU dependency for comparison only. Even in a single
    # launch, a core's work is a multiple of the common group quantum.
    total = 2 * up_groups * up_panels + down_groups * down_panels
    quantum = math.gcd(up_panels, down_panels)
    mixed = ceil_per_core(total // quantum) * quantum
    cycles = 2 * rows * columns * 256 / FP16_OPS_PER_CORE_CYCLE
    return {
        'busy_core_panels_per_block': busy,
        'peak_cycles_per_panel': cycles,
        'budget_cycles_per_panel_at_max_clock': max_mhz * 1000 * block_ms / busy,
        'min_mean_clock_mhz': busy * cycles / (1000 * block_ms),
        'mixed_whole_group_panels_lower_bound': mixed,
        'mixed_min_mean_clock_mhz': mixed * cycles / (1000 * block_ms),
        'divisible_panels_per_core': total / cores,
        'divisible_min_mean_clock_mhz': total * cycles / (cores * 1000 * block_ms),
    }


def serial_fused_screen(budget, gbps, cores, max_mhz):
    """Price the 307 full-size products in the Q4 experiment, excluding K/V.

    This is a schedule scenario, not another target. Assume independent serial
    launches and one core per whole 512x64 output group. A group consumes K/256
    panels. Charge every standalone activation pass at peak off-chip bandwidth
    for comparison only: cache hits, reuse and fusion can remove that traffic.
    """
    full = LAYERS - 1
    q = HEADS * DIM
    # (launches, K, N). Only the final Q still precedes the last-row gather.
    products = ((LAYERS + full, EMBED, q), (full, q, EMBED),
                (2 * full, EMBED, FFN), (full, FFN, EMBED))
    panels = sum(count * math.ceil((n // 64) / cores) * (k // 256) for count, k, n in products)
    cycles = 2 * 512 * 64 * 256 / FP16_OPS_PER_CORE_CYCLE
    peak_ms = panels * cycles / (1000 * max_mhz)
    mac = 512 * sum(count * k * n for count, k, n in products)
    # K and V still run over all rows. Reserve their ideal arithmetic time;
    # no charge here for attention itself, single-row products or the head.
    kv_mac = budget['batched_linear_weights'] * 512 - mac
    kv_ms = 2 * kv_mac / (cores * max_mhz * 1000 * FP16_OPS_PER_CORE_CYCLE)
    # Each cast reads F32 and writes F16. SwiGLU reads two F32s and writes one.
    cast_bytes = 6 * 512 * sum(count * k for count, k, _ in products)
    swiglu_elements = full * 512 * FFN
    return {
        'products': sum(count for count, _, _ in products),
        'mac': mac,
        'kv_peak_ms': kv_ms,
        'busy_core_panels': panels,
        'whole_group_peak_ms': peak_ms,
        'remaining_ms': budget['target_ms'] - peak_ms,
        'activation_cast_ms_at_peak': cast_bytes / (gbps * 1e6),
        'swiglu_ms_at_peak': 12 * swiglu_elements / (gbps * 1e6),
        # Subtotal for the gap before down, not additional to the two entries above.
        'swiglu_and_down_cast_bytes': 18 * swiglu_elements,
    }


def b70_activation_reuse(budget, gbps):
    """Section 54 Q4 schedule, not a new ceiling or a measured saving.

    Keep whole 512x64 groups. The 32 K/V groups per matrix divide evenly
    over B70, so their useful DPAS cost is kv_peak_ms. Treat the selected
    passes as serial off-chip traffic at peak. Charge the round trip of
    the K/V leaves, but not the merge arithmetic or final output write.
    Cache hits or overlap can invalidate the traffic assumption.
    """
    full = LAYERS - 1
    # Q/K/V and (before the final gather) gate share attn_norm. Up/gate
    # share ffn_norm. O gets a distinct gated input. Down is covered below.
    separate = 3 * LAYERS + full + 2 * full
    shared = LAYERS + full
    o_elements = full * HEADS * DIM
    separate_bytes = 6 * 512 * (separate * EMBED + o_elements)
    shared_bytes = 6 * 512 * (shared * EMBED + o_elements)
    # Read two F32 inputs, write both the F32 graph output and F16 down input.
    dual_bytes = 14 * 512 * full * FFN
    partial_bytes = 2 * LAYERS * 512 * KV_HEADS * DIM * 8 * 4 * 2
    products = serial_fused_screen(budget, gbps, *XE2['B70'])
    remaining = products['remaining_ms'] - products['kv_peak_ms']
    remaining -= (dual_bytes + partial_bytes) / (gbps * 1e6)
    return {
        'separate_casts': separate + full,
        'shared_casts': shared + full,
        'separate_cast_bytes': separate_bytes,
        'shared_cast_bytes': shared_bytes,
        'dual_swiglu_bytes': dual_bytes,
        'kv_partial_bytes': partial_bytes,
        'duplicate_cast_ms_at_peak': (separate_bytes - shared_bytes) / (gbps * 1e6),
        'separate_remaining_ms': remaining - separate_bytes / (gbps * 1e6),
        'shared_remaining_ms': remaining - shared_bytes / (gbps * 1e6),
    }


def b70_joint_prompt(weights, budget, gbps):
    """Section 57 arithmetic screen, not a new peak or a sustained clock estimate.

    One core owns each group through K. Joint gate/up now has 624 groups
    and rounds to 20 per core, just as two launches of 312 rounded to 10
    apiece. Ideal K/V leaves occupy all 32 cores. Price attention and the
    single-row products as perfectly divisible dense FP16 equivalents.
    """
    cores, mhz = XE2['B70']
    serial = serial_fused_screen(budget, gbps, cores, mhz)
    separate = 2 * math.ceil((FFN // 64) / cores)
    joint = math.ceil((FFN // 32) / cores)
    panels = serial['busy_core_panels'] + (LAYERS - 1) * (joint - separate) * (EMBED // 256)
    panel_cycles = 2 * 512 * 64 * 256 / FP16_OPS_PER_CORE_CYCLE
    batched = panels * panel_cycles / (1000 * mhz) + serial['kv_peak_ms']
    work = phase(weights, 512)
    ideal = work['useful_ops'] / (cores * mhz * 1000 * FP16_OPS_PER_CORE_CYCLE)
    whole = batched + (ideal - budget['batched_linear_peak_ms'])
    target = budget['target_ms']
    # Optional serial off-chip scenario: no standalone SwiGLU or down cast.
    reuse = b70_activation_reuse(budget, gbps)
    passes = (reuse['shared_cast_bytes'] + reuse['kv_partial_bytes']) / (gbps * 1e6)
    return {
        'busy_core_panels': panels,
        'batched_peak_ms': batched,
        'batched_min_mhz': mhz * batched / target,
        'divisible_min_mhz': mhz * ideal / target,
        'whole_min_mhz': mhz * whole / target,
        'whole_issue_fraction_at_max': whole / target,
        'peak_slack_ms': target - whole,
        'streamed_pass_ms': passes,
        'streamed_min_mhz': mhz * whole / (target - passes),
    }


def b70_token_strips():
    """Arithmetic-only schedule screen. Each strip reuses the original row's K cuts.

    Complete Q, gate and causal attention before O. In the pipeline, run O on
    strip zero, gate/up for that strip, then its down alongside the next O,
    and so on. Finish the last down before the next layer. Serial instead
    launches all strips together for each product, without mixing products.
    """
    cores, mhz = XE2['B70']
    groups = EMBED // 64
    # A mixed stage has 104 O and 104 down groups. Some core must take
    # at least four down. That lower bound is attainable: 20 cores take
    # four down each, 12 take two down plus up to nine O (108 slots).
    pair = math.ceil(groups / cores) * (FFN // 256)
    per_strip = 2 * math.ceil((FFN // 64) / cores) * (EMBED // 256)
    edges = math.ceil(groups / cores) * ((HEADS * DIM + FFN) // 256)
    q_gate = (2 * LAYERS - 1) * ((HEADS * DIM // 64) // cores) * (EMBED // 256)
    rows = []
    for strips in (1, 2, 4):
        serial = math.ceil(groups * strips / cores) * ((HEADS * DIM + FFN) // 256)
        serial += 2 * math.ceil((FFN // 64) * strips / cores) * (EMBED // 256)
        pipeline = edges + (strips - 1) * pair + strips * per_strip
        ms = 2 * 512 * 64 * 256 / (FP16_OPS_PER_CORE_CYCLE * mhz * 1000)
        rows.append({
            'strips': strips,
            'serial_ms': (q_gate + (LAYERS - 1) * serial / strips) * ms,
            'pipeline_ms': (q_gate + (LAYERS - 1) * pipeline / strips) * ms,
        })
    return rows


def report(path, cards):
    weights = read_weights(path)
    result = {'file': str(path), 'weights': weights}
    for name, tokens in [('TG128', 128), ('PP512', 512)]:
        work = phase(weights, tokens)
        result[name] = work
        for card, (gbps, fp16, int8) in cards.items():
            rates = roofline(work, gbps, fp16)
            work[card] = {'GB_s': gbps, 'fp16_TFLOPS': fp16, **rates}
            if tokens == 512:
                budget = prompt_budget(weights, gbps, fp16)
                work[card]['prompt_budget'] = budget
                if card in XE2:
                    work[card]['serial_ffn_512x64_k256'] = serial_ffn_screen(
                        budget['full_ffn_block_budget_ms'], *XE2[card])
                    work[card]['serial_fused_512x64_k256'] = serial_fused_screen(budget, gbps, *XE2[card])
                if card == 'B70':
                    work[card]['token_strips_64_k256'] = b70_token_strips()
                    work[card]['q4_activation_reuse_scenario'] = b70_activation_reuse(budget, gbps)
                    work[card]['q4_joint_prompt_scenario'] = b70_joint_prompt(weights, budget, gbps)
            if int8 is not None:
                # Distinct arithmetic comparison only; do not price SDPA as INT8.
                work[card]['int8_TOPS'] = int8
                work[card]['int8_linear_only_tps'] = int8 * 1e12 * tokens / (2 * work['linear_mac'])
    return result


def capture_checks() -> ModuleType:
    path = ROOT / 'tools/sycl-kernel-bench/kernels/glimmer-pp/check-capture.py'
    spec = importlib.util.spec_from_file_location('check_capture', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ffn_trains(profile):
    """Score the 16 synthetic FFN trains: native 312/104 groups against padded 320/128.

    Padded groups finish whole waves but also compute columns nobody reads. Credit
    only native groups at the padded rate, without gaps. That is the best case for
    padding, not a measured time. Up and gate share one figure and one group count.
    """
    pattern = re.compile(r'TRAIN full=([01]) round=([0-3]) monitor=([01]) exact=153 guards PASS span=(\d+) '
                         r'gate=(\d+) down=(\d+) gaps=(\d+) host=(\d+)(?: throttle=(\d+) freq=([\d,]+))?')
    trains: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    flagged = [0, 0]
    mhz: list[list[int]] = [[], []]
    for line in profile.splitlines():
        if not line.startswith('TRAIN '):
            continue
        m = pattern.fullmatch(line)
        if m is None:
            raise ValueError(f'invalid train: {line[:80]}')
        full, order, monitor, span, gate, down, gaps, host = map(int, m.groups()[:8])
        key = full, monitor, order
        if key in trains:
            raise ValueError(f'duplicate train: {line[:80]}')
        if span != gate + down + gaps or span > host or (m[10] is not None) != bool(monitor):
            raise ValueError(f'inconsistent train: {line[:80]}')
        trains[key] = span, gate, down
        flagged[full] += int(m[9] or 0)
        mhz[full] += [int(f) for f in (m[10] or '').split(',') if f]
    if len(trains) != 16:
        raise ValueError(f'expected 16 trains, found {len(trains)}')
    result: dict[str, Any] = {
        'useful_ops': (LAYERS - 1) * 2 * 512 * 3 * EMBED * FFN,
        'padded_pairs_won': sum(trains[1, 0, i][0] < trains[0, 0, i][0] for i in range(4))}
    for full, name, up_groups, down_groups in ((0, 'native', 312, 104), (1, 'padded', 320, 128)):
        quiet, sampled = ([trains[full, monitor, i] for i in range(4)] for monitor in (0, 1))
        result[name] = {
            'median_ms': statistics.median(t[0] for t in quiet) / 1e6,
            'monitored_median_ms': statistics.median(t[0] for t in sampled) / 1e6,
            'native_work_ms': statistics.median(up * 312 / up_groups + down * 104 / down_groups
                                                for _, up, down in quiet) / 1e6,
            'pooled_mhz': statistics.fmean(mhz[full]), 'samples': len(mhz[full]), 'flagged': flagged[full],
        }
    return result


# Whole-prompt screen (5q69). Every number comes from an archived record in docs/plans/.
BUDGET_MS = 173.153
PASS_MS = 173.000
BOUNDARY_MS = 173.154
SCREEN_INPUTS = ROOT / 'docs/plans/2026-12-22-glimmer-b70-screen-inputs.txt'
# J joint gate/up, D down, Q Q and gate, KV K and V, O output projection, FOLD cast folds, GAP time between
# projections, HEAD before the first projection, TAIL after the last one up to the logits, XFER transfers, HOST
# host time outside the device span. A ledger without every group is refused.
GROUPS = ('J', 'D', 'Q', 'KV', 'O', 'FOLD', 'GAP', 'HEAD', 'TAIL', 'XFER', 'HOST')
CLOCKS = ('first', 'settled')
BENCH_ARMS = ('base', 'all', 'tile', 'norm', 'mask')
FFN_ARMS = ('joint', 'hint6', 'ckpt4')
SHAPES = ('q', 'o', 'kv', 'up', 'down')
PROMPT = 512
MARK_US = 3.02  # section 71: median cost of reading the last event on a view-only node


def decide(total_ms, complete):
    """173.000 ms or less in a complete ledger meets the target. Nothing between 173.000 and 173.154 passes."""
    if not math.isfinite(total_ms) or total_ms < 0:
        raise ValueError(f'invalid total: {total_ms}')
    if total_ms >= BOUNDARY_MS:
        return 'NOT MET'  # unknown parts only add time, so a measured total over the budget stands
    if not complete:
        return 'INCOMPLETE'
    return 'MET' if total_ms <= PASS_MS else 'BOUNDARY'


def row(name, group, kind, ms, source, clock='settled', vehicle='model', covers=None, **flags):
    return dict(name=name, group=group, kind=kind, ms=ms, source=source, clock=clock, vehicle=vehicle,
                covers=(name,) if covers is None else tuple(covers), **flags)


def credit(name, ms, target, cause, source, clock='settled', vehicle='model'):
    return dict(name=name, ms=ms, target=target, cause=cause, source=source, clock=clock, vehicle=vehicle)


def ledger(rows, credits, clock):
    """Add up measured rows of one clock. Conditional credits are reported apart and never reach MET."""
    if clock not in CLOCKS:
        raise ValueError(f'unknown clock: {clock}')
    seen: set[str] = set()
    names: set[str] = set()
    for r in rows:
        if r['group'] not in GROUPS or r['kind'] not in ('measured', 'unknown'):
            raise ValueError(f"bad row: {r['name']}")
        if r['name'] in names:
            raise ValueError(f"duplicate row: {r['name']}")
        names.add(r['name'])
        if r['clock'] != clock:
            raise ValueError(f"first and settled mixed: {r['name']} is {r['clock']}, ledger is {clock}")
        if r.get('padded'):
            raise ValueError(f"padded work is not useful work: {r['name']}")
        if re.search(r'(?:§|section\s*)69\b', r['source'], re.I) or r.get('section69'):
            raise ValueError(f"section 69 interval is not a warm part: {r['name']}")
        if r['kind'] == 'measured':
            if not isinstance(r['ms'], float) or not math.isfinite(r['ms']) or r['ms'] < 0:
                raise ValueError(f"measured row needs a finite time: {r['name']}")
        elif r['ms'] is not None:
            raise ValueError(f"unknown row carries no time: {r['name']}")
        if not r['covers'] or seen & set(r['covers']):
            raise ValueError(f"overlapping rows at {sorted(seen & set(r['covers']))}: {r['name']}")
        seen |= set(r['covers'])
    missing = [g for g in GROUPS if not any(r['group'] == g for r in rows)]
    if missing:
        raise ValueError(f"ledger lacks {', '.join(missing)}")
    measured = [r for r in rows if r['kind'] == 'measured']
    total = math.fsum(r['ms'] for r in measured)
    causes: set[str] = set()
    saved = 0.0
    for c in credits:
        if c['clock'] != clock:
            raise ValueError(f"first and settled mixed: credit {c['name']} is {c['clock']}, ledger is {clock}")
        if c['cause'] in causes:
            raise ValueError(f"cause credited twice: {c['cause']}")
        causes.add(c['cause'])
        room = math.fsum(r['ms'] for r in measured if c['target'] in (r['group'], r['name']))
        if not (0 < c['ms'] <= room):
            raise ValueError(f"credit {c['name']} is not a saving inside {c['target']} ({c['ms']:.3f} of {room:.3f} ms)")
        saved += c['ms']
    unknown = [r['name'] for r in rows if r['kind'] == 'unknown']
    vehicles = sorted({r['vehicle'] for r in measured})
    complete = not unknown and vehicles == ['model']
    by_group = {g: math.fsum(r['ms'] for r in measured if r['group'] == g) for g in GROUPS}
    largest = max(measured, key=lambda r: r['ms']) if measured else None
    return dict(clock=clock, measured_ms=total, unknown=unknown, vehicles=vehicles, by_group=by_group,
                status=decide(total, complete), over_budget_ms=total - BUDGET_MS if measured else None,
                conditional_saving_ms=saved, with_conditional_ms=total - saved,
                with_conditional_over_ms=total - saved - BUDGET_MS if measured else None,
                largest=None if largest is None else dict(name=largest['name'], group=largest['group'], ms=largest['ms']))


def screen_inputs(text):
    """Parse the archived inputs. Refuse a missing run, a failed guard or an inexact arm."""
    bench: dict[str, list[list[float]]] = {}
    ffn: dict[str, dict[int, dict[str, int]]] = {}
    shapes: dict[tuple[str, int], dict[int, int]] = {}
    f04t: dict[str, list[float]] = {}
    patterns = {
        'BENCH': re.compile(r'BENCH arm=(\w+) run=(\d) build=(\w+) guard=(\w+) throttle=\d/\d ts=(\[[\d., ]+\]) src=\S+'),
        'FFNTRAIN': re.compile(r'FFNTRAIN round=(\d) arm=(\w+) span_ns=(\d+) joint_ns=(\d+) down_ns=(\d+) gap_ns=(\d+) '
                               r'inner_ns=(\d+) mhz=(\d+) exact=(\d) guard=(\w+) src=\S+'),
        'SHAPETIME': re.compile(r'SHAPETIME shape=(\w+) ahead=(\d) round=(\d) median_ns=(\d+) exact=(\d) guard=(\w+) src=\S+'),
        'F04T': re.compile(r'F04T run=(\w+) build=(\w+) ts=(\[[\d., ]+\]) src=\S+'),
    }
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        tag = line.split(' ', 1)[0]
        m = patterns[tag].fullmatch(line) if tag in patterns else None
        if m is None:
            raise ValueError(f'invalid input line: {line[:80]}')
        if tag == 'BENCH':
            ts = json.loads(m[5])
            if m[1] not in BENCH_ARMS or m[4] != 'VALID' or len(ts) != 5 or min(ts) <= 0:
                raise ValueError(f'invalid bench run: {line[:80]}')
            bench.setdefault(m[1], []).append(ts)
        elif tag == 'FFNTRAIN':
            if m[2] not in FFN_ARMS or m[9] != '1' or m[10] != 'VALID' or int(m[1]) in ffn.get(m[2], {}):
                raise ValueError(f'invalid FFN train: {line[:80]}')
            ffn.setdefault(m[2], {})[int(m[1])] = dict(span=int(m[3]), joint=int(m[4]), down=int(m[5]), gap=int(m[6]),
                                                        inner=int(m[7]), mhz=int(m[8]))
        elif tag == 'SHAPETIME':
            key = m[1], int(m[2])
            if m[1] not in SHAPES or m[5] != '1' or m[6] != 'VALID' or int(m[3]) in shapes.get(key, {}):
                raise ValueError(f'invalid shape time: {line[:80]}')
            shapes.setdefault(key, {})[int(m[3])] = int(m[4])
        else:
            f04t.setdefault(m[2], []).extend(json.loads(m[3]))
    if sorted(bench) != sorted(BENCH_ARMS) or any(len(v) != 2 for v in bench.values()):
        raise ValueError('expected two bench runs of each of five arms')
    if sorted(ffn) != sorted(FFN_ARMS) or any(sorted(v) == [] or sorted(v) != [0, 1, 2, 3] for v in ffn.values()):
        raise ValueError('expected four FFN rounds of each arm')
    if len(shapes) != 20 or any(sorted(v) != [0, 1, 2] for v in shapes.values()):
        raise ValueError('expected three rounds of 5 shapes x 4 feeds')
    if sorted(f04t) != ['8ef15bc0e0', 'd0ffbb64ee'] or any(len(v) != 2 for v in f04t.values()):
        raise ValueError('expected two sigmoid runs on each build')
    return dict(bench=bench, ffn=ffn, shapes=shapes, f04t=f04t)


def prompt_ms(inputs, arm):
    """First repeat on the cool card and repeats 3 to 5 apart. They are never averaged together."""
    ms = [[PROMPT * 1000 / t for t in run] for run in inputs['bench'][arm]]
    return {'first': statistics.fmean(m[0] for m in ms), 'settled': statistics.fmean(x for m in ms for x in m[2:])}


def ffn_replay(inputs):
    """Median over rounds. A hint or checkpoint arm is a candidate only if it beats the joint control."""
    result = {}
    for arm, rounds in inputs['ffn'].items():
        med = {k: statistics.median(r[k] for r in rounds.values()) / 1e6 for k in ('span', 'joint', 'down', 'gap')}
        diffs = [(rounds[i]['span'] - inputs['ffn']['joint'][i]['span']) / 1e6 for i in range(4)]
        result[arm] = dict(med, paired_diff=statistics.median(diffs), slower_rounds=sum(d > 0 for d in diffs),
                           mhz=statistics.fmean(r['mhz'] for r in rounds.values()))
    return result


def shape_screen(inputs):
    """Ratio to the control (no hint) per shape, from the median of three per-round medians."""
    result = {}
    for shape in SHAPES:
        control = inputs['shapes'][shape, 0]
        base = statistics.median(control.values())
        row_ = {}
        for ahead in (2, 4, 6):
            hinted = inputs['shapes'][shape, ahead]
            row_[ahead] = dict(ratio=statistics.median(hinted.values()) / base,
                               faster_rounds=sum(hinted[i] < control[i] for i in range(3)),
                               diff_us=statistics.median(control[i] - hinted[i] for i in range(3)) / 1e3)
        result[shape] = dict(control_us=base / 1e3, ahead=row_)
    return result


def warm_rows(capture, log, source):
    """Rows of one warm model batch, as measured with the event marks in place. They add up to the host wall."""
    row_, = capture.projection_events(log, ('warm2',))
    times, = capture.projection_times(log, ('warm2',))
    events = row_['events']
    end = None
    host = None
    marks = 0
    for line in log.splitlines():
        fields = line.split()
        if fields[:2] == ['PP_MARK', 'warm2']:
            marks += 1
            if fields[2] == 'graph-end':
                end = int(fields[-1])
        elif fields[:2] == ['PP_HOST', 'warm2']:
            host = int(fields[2])
    if end is None or host is None or end < events[-1][2]:
        raise ValueError('warm batch lacks its graph end or host record')
    ms = 1e6
    rows = [
        row('J', 'J', 'measured', times['J'] / ms, source),
        row('D', 'D', 'measured', times['D'] / ms, source),
        row('Q and gate', 'Q', 'measured', times['Q'] / ms, source),
        row('K and V', 'KV', 'measured', times['L'] / ms, source),
        row('O', 'O', 'measured', times['O'] / ms, source),
        row('folds', 'FOLD', 'measured', times['F'] / ms, source),
        row('head', 'HEAD', 'measured', events[0][1] / ms, source),
        row('tail', 'TAIL', 'measured', (end - events[-1][2]) / ms, source),
        row('host', 'HOST', 'measured', (row_['wall'] - end) / ms, source),
        row('transfers', 'XFER', 'unknown', None,
            'not timed apart: token, mask and logits copies sit inside head, tail, gaps and host'),
    ]
    for key in sorted(k for k in times if len(k) == 2):
        rows.append(row(f'gap {key[0]} to {key[1]}', 'GAP', 'measured', times[key] / ms, source))
    return rows, dict(wall=row_['wall'] / ms, host_record=host / ms, marks=marks)


def screen_report():
    inputs = screen_inputs(SCREEN_INPUTS.read_text())
    arms = {a: prompt_ms(inputs, a) for a in BENCH_ARMS}
    replay = ffn_replay(inputs)
    shapes = shape_screen(inputs)
    rows, trace = warm_rows(capture_checks(), WARM_PROFILE.read_text(), 'docs/plans/2026-12-22-glimmer-b70-warm-profile.txt warm2')
    q_launches = 2 * LAYERS - 1  # the last layer has no gate
    credits = [
        credit('event marks', trace['marks'] * MARK_US / 1e3, 'GAP', 'marks',
               'section 71: 3.02 us per mark on view-only nodes, counted marks of warm2'),
        credit('hooks in the model', arms['base']['settled'] - arms['all']['settled'], 'GAP', 'hooks',
               'bench arms base and all, settled, in the model; norm, tiles and mask staging together'),
        credit('Q hint, 6 panels', q_launches * shapes['q']['ahead'][6]['diff_us'] / 1e3, 'Q', 'q hint',
               'time-shapes.log, replay harness, median paired gain per launch times 103 launches', vehicle='replay'),
    ]
    settled = ledger(rows, credits, 'settled')
    first_rows = [dict(r, clock='first') for r in rows]
    # No component profile exists on the cool first repeat: every part is unknown there.
    first_parts = [dict(r, kind='unknown', ms=None, clock='first',
                        source='no component profile of the first repeat') for r in first_rows]
    first = ledger(first_parts, [], 'first')
    projected = settled['with_conditional_ms']
    f04t_ms = {b: statistics.fmean(PROMPT * 1000 / t for t in v) for b, v in inputs['f04t'].items()}
    direct = {c: dict(ms=arms['all'][c], over_ms=arms['all'][c] - BUDGET_MS, status=decide(arms['all'][c], True),
                      base_ms=arms['base'][c]) for c in CLOCKS}
    floor = replay['joint']['span']
    return dict(
        budget_ms=BUDGET_MS, pass_ms=PASS_MS,
        whole_prompt=arms, direct=direct,
        ffn_replay=replay, shapes=shapes,
        trace=dict(trace, rows=rows), credits=credits,
        ledger_settled=settled, ledger_first=first,
        cross_check=dict(direct_all_settled_ms=arms['all']['settled'], projected_ms=projected,
                         unexplained_ms=arms['all']['settled'] - projected),
        ffn_floor=dict(span_ms=floor, over_ms=floor - BUDGET_MS, status=decide(floor, False)),
        sigmoid_first_clock=dict(saving_ms=f04t_ms['d0ffbb64ee'] - f04t_ms['8ef15bc0e0'], builds=f04t_ms),
    )


def synthetic_tensors():
    # Metadata only. Include the singleton dimensions used by Q8_0.
    tensors = []
    for name, shape in shapes().items():
        n = math.prod(shape)
        is_norm = len(shape) == 1
        tensors.append(SimpleNamespace(
            name=name, shape=(*shape, 1, 1), n_elements=n,
            tensor_type=Quant.F32 if is_norm else Quant.Q4_K,
            n_bytes=n * 4 if is_norm else n // 256 * 144))
    return tensors


class SelfTest(unittest.TestCase):
    def setUp(self):
        self.tensors = synthetic_tensors()

    def test_accounting(self):
        weights = inventory(self.tensors)
        tg, pp = (phase(weights, n) for n in (128, 512))
        self.assertEqual(tg['useful_bytes'], 14_916_685_472 * 128)
        self.assertEqual(pp['useful_bytes'], 14_916_681_728 + 512 * 3744)
        self.assertEqual(tg['linear_mac'], 128 * 26_508_558_336)
        self.assertEqual(pp['linear_mac'], 512 * 26_508_558_336 - 511 * 1_798_078_464)
        self.assertEqual(pp['attention_mac'], 52 * 4096 * 512 * 513)
        self.assertEqual(tg['attention_mac'], 52 * 4096 * 128 * 129)
        self.assertAlmostEqual(roofline(tg, 608, 183.5008)['target_80_tps'], 32.60778012)
        self.assertAlmostEqual(roofline(pp, 224, 85.1968)['target_80_tps'], 1372.85451680)

    def test_prompt_budget(self):
        weights = inventory(self.tensors)
        b70 = prompt_budget(weights, 608, 183.5008)
        self.assertEqual(b70['batched_linear_weights'], 24_710_479_872)
        self.assertEqual(b70['expanded_fp16_bytes'], 49_420_959_744)
        self.assertAlmostEqual(b70['batched_linear_peak_ms'], 137.89330285714286)
        self.assertAlmostEqual(b70['target_ms'], 173.153296875)
        self.assertAlmostEqual(b70['expanded_write_at_peak_ms'], 81.28447326315789)
        b50 = prompt_budget(weights, 224, 85.1968)
        self.assertAlmostEqual(b50['target_ms'], 372.9455625)
        self.assertAlmostEqual(38 * b50['one_full_ffn_required_tops'], 41.60133286446597)

    def test_full_ffn_screen(self):
        weights = inventory(self.tensors)
        b70 = prompt_budget(weights, 608, 183.5008)
        self.assertEqual(b70['full_ffn_blocks'], 51)
        self.assertAlmostEqual(b70['other_fp16_peak_ms'], 25.0473460714)
        self.assertAlmostEqual(b70['full_ffn_block_budget_ms'], 2.9040382511)
        self.assertAlmostEqual(b70['full_ffn_required_tflops'], 140.5939912907)
        # At a low bandwidth, use the longer bandwidth-limited phase target.
        slow = prompt_budget(weights, 10, 183.5008)
        self.assertEqual(slow['other_fp16_peak_ms'], b70['other_fp16_peak_ms'])
        self.assertAlmostEqual(51 * slow['full_ffn_block_budget_ms'] + slow['other_fp16_peak_ms'],
                               phase(weights, 512)['useful_bytes'] / (0.8 * 10e6))

    def test_serial_ffn_geometry(self):
        weights = inventory(self.tensors)
        block_ms = prompt_budget(weights, 608, 183.5008)['full_ffn_block_budget_ms']
        screen = serial_ffn_screen(block_ms, 32, 2800)
        # Round each projection separately: 312, 312 and 104 groups.
        self.assertEqual(screen['busy_core_panels_per_block'], 10 * 26 * 2 + 4 * 78)
        self.assertEqual(screen['peak_cycles_per_panel'], 8192)
        self.assertAlmostEqual(screen['budget_cycles_per_panel_at_max_clock'], 9773.20565, places=4)
        self.assertAlmostEqual(screen['min_mean_clock_mhz'], 2346.98837, places=4)
        self.assertEqual(screen, serial_ffn_screen(block_ms, 32, 2800, 128, 256))
        # With eight cores the groups divide evenly; no group-rounding penalty.
        even = serial_ffn_screen(block_ms, 8, 2800)
        self.assertEqual(even['busy_core_panels_per_block'], (312 * 26 * 2 + 104 * 78) // 8)
        self.assertEqual(serial_ffn_screen(block_ms, 16, 2600)['busy_core_panels_per_block'], 1586)
        with self.assertRaises(ValueError):
            serial_ffn_screen(block_ms, 32, 2800, 512, 96)

    def test_relaxed_ffn_geometry(self):
        budget = prompt_budget(inventory(self.tensors), 608, 183.5008)
        block_ms = budget['full_ffn_block_budget_ms']
        screen = serial_ffn_screen(block_ms, 32, 2800)
        # Down costs three up groups. Mixing whole groups still rounds 29.25 to 30.
        self.assertEqual(screen['mixed_whole_group_panels_lower_bound'], 30 * 26)
        self.assertEqual(screen['divisible_panels_per_core'], 29.25 * 26)
        self.assertAlmostEqual(screen['mixed_min_mean_clock_mhz'], 2200.3016, places=4)
        self.assertAlmostEqual(screen['divisible_min_mean_clock_mhz'], 2145.2941, places=4)
        self.assertAlmostEqual(screen['divisible_min_mean_clock_mhz'],
                               budget['full_ffn_required_tflops'] * 1e6 / (32 * FP16_OPS_PER_CORE_CYCLE))
        for cores in (8, 16, 32):
            for rows, columns in ((512, 64), (256, 64), (128, 32)):
                s = serial_ffn_screen(block_ms, cores, 2800, rows, columns)
                self.assertLessEqual(s['divisible_panels_per_core'], s['mixed_whole_group_panels_lower_bound'])
                self.assertLessEqual(s['mixed_whole_group_panels_lower_bound'], s['busy_core_panels_per_block'])
                if cores == 8:
                    self.assertEqual(s['divisible_panels_per_core'], s['busy_core_panels_per_block'])

    def test_serial_fused_prompt(self):
        budget = prompt_budget(inventory(self.tensors), 608, 183.5008)
        s = serial_fused_screen(budget, 608, 32, 2800)
        # 153 FFNs, Q on all layers, gate and O only before the final gather.
        self.assertEqual(s['products'], 307)
        self.assertEqual(s['mac'], budget['batched_linear_weights'] * 512 - 104 * 512 * 6656 * 256)
        self.assertEqual(s['busy_core_panels'], 51 * 832 + 103 * 52 + 51 * 64)
        self.assertAlmostEqual(s['whole_group_peak_ms'], 149.3635657143)
        self.assertAlmostEqual(s['remaining_ms'], budget['target_ms'] - s['whole_group_peak_ms'])
        self.assertEqual(s['swiglu_and_down_cast_bytes'], 18 * 521_404_416)
        self.assertAlmostEqual(s['activation_cast_ms_at_peak'], 13.0951275789)
        self.assertAlmostEqual(s['kv_peak_ms'], 0.9888914286)
        passes = s['activation_cast_ms_at_peak'] + s['swiglu_ms_at_peak']
        self.assertLess(passes, s['remaining_ms'])
        self.assertGreater(passes + s['kv_peak_ms'], s['remaining_ms'])
        # With eight cores no whole group rounding remains; traffic is unchanged.
        even = serial_fused_screen(budget, 608, 8, 2800)
        self.assertAlmostEqual(even['whole_group_peak_ms'], 2 * s['mac'] / (45.8752 * 1e9))
        self.assertEqual(even['swiglu_ms_at_peak'], s['swiglu_ms_at_peak'])

    def test_b70_activation_reuse(self):
        budget = prompt_budget(inventory(self.tensors), 608, 183.5008)
        s = b70_activation_reuse(budget, 608)
        # 51 full layers plus Q/K/V, not a final attention gate or FFN.
        self.assertEqual(s['separate_casts'], 51 * 7 + 3)
        self.assertEqual(s['shared_casts'], 51 * 3 + 1)
        self.assertEqual(s['separate_cast_bytes'], 6_959_923_200)
        self.assertEqual(s['shared_cast_bytes'], 2_747_793_408)
        self.assertEqual(s['dual_swiglu_bytes'], 14 * 521_404_416)
        self.assertEqual(s['kv_partial_bytes'], 104 * 2 * 4_194_304)
        self.assertAlmostEqual(s['duplicate_cast_ms_at_peak'], 6.9278450526)
        self.assertLess(s['separate_remaining_ms'], 0)
        self.assertGreater(s['shared_remaining_ms'], 0)
        self.assertAlmostEqual(s['shared_remaining_ms'] - s['separate_remaining_ms'],
                               s['duplicate_cast_ms_at_peak'])

    def test_joint_prompt_screen(self):
        weights = inventory(self.tensors)
        budget = prompt_budget(weights, 608, 183.5008)
        s = b70_joint_prompt(weights, budget, 608)
        self.assertEqual(s['busy_core_panels'], 51 * (20 * 26 + 4 * 78 + 4 * 16) + 103 * 2 * 26)
        self.assertAlmostEqual(s['batched_peak_ms'], 149.3635657143 + 0.9888914286)
        self.assertAlmostEqual(s['divisible_min_mhz'], 0.8 * 2800)
        self.assertGreater(s['whole_min_mhz'], s['divisible_min_mhz'])
        self.assertGreater(s['whole_min_mhz'], s['batched_min_mhz'])
        self.assertAlmostEqual(s['whole_issue_fraction_at_max'], s['whole_min_mhz'] / 2800)
        self.assertAlmostEqual(s['peak_slack_ms'], budget['target_ms'] * (1 - s['whole_issue_fraction_at_max']))
        self.assertAlmostEqual(s['streamed_pass_ms'], (2_747_793_408 + 104 * 2 * 4_194_304) / 608e6)
        self.assertGreater(s['streamed_min_mhz'], s['whole_min_mhz'])

    def test_b70_token_strips(self):
        # Verify the packing witness before using the mixed-stage floor.
        self.assertEqual(XE2['B70'][0], 20 + 12)
        self.assertEqual(EMBED // 64, 20 * 4 + 12 * 2)
        self.assertGreaterEqual(12 * 9, EMBED // 64)
        self.assertLessEqual(2 * FFN + 9 * HEADS * DIM, 4 * FFN)
        rows = b70_token_strips()
        self.assertEqual([r['strips'] for r in rows], [1, 2, 4])
        self.assertAlmostEqual(rows[0]['serial_ms'], 149.3635657143)
        self.assertAlmostEqual(rows[1]['serial_ms'], 142.3506285714)
        self.assertAlmostEqual(rows[2]['serial_ms'], 136.9044114286)
        self.assertAlmostEqual(rows[1]['pipeline_ms'], 144.5888)
        self.assertAlmostEqual(rows[2]['pipeline_ms'], 142.2014171429)
        for row in rows:
            self.assertLessEqual(row['serial_ms'], row['pipeline_ms'])

    def test_q8(self):
        for t in self.tensors:
            if t.tensor_type == Quant.Q4_K:
                t.tensor_type = Quant.Q8_0
                t.n_bytes = t.n_elements // 32 * 34
        weights = inventory(self.tensors)
        self.assertEqual(weights['embedding_row_bytes'], 7072)
        self.assertEqual(weights['non_embedding_bytes'], 28_170_960_896)
        self.assertEqual(phase(weights, 512)['useful_ops'], 25_419_014_799_360)

    def test_bad_counts(self):
        for bad in (self.tensors[:-1], self.tensors + self.tensors[:1]):
            with self.assertRaises(ValueError):
                inventory(bad)
        tensor = self.tensors[0]
        with self.assertRaises(ValueError):
            inventory([SimpleNamespace(**{**vars(tensor), 'shape': (VOCAB, EMBED)}), *self.tensors[1:]])
        for field in ('n_bytes', 'n_elements'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                inventory([SimpleNamespace(**{**vars(tensor), field: getattr(tensor, field) + 1}), *self.tensors[1:]])

    def test_incompatible_work(self):
        with self.assertRaisesRegex(ValueError, 'causal'):
            validate_causal({'muse-glimmer.attention.causal': SimpleNamespace(contents=lambda: False)})
        validate_causal({})
        validate_causal({'muse-glimmer.attention.causal': SimpleNamespace(contents=lambda: True)})

    def test_truncated_header(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'cut.gguf'
            path.write_bytes(b'GGUF')
            with self.assertRaisesRegex(ValueError, 'truncated'):
                read_weights(path)

    def test_peak_range(self):
        weights = inventory(self.tensors)
        for gbps, fp16 in [(1e308, 1e308), (608, 1e308), (1e308, 85), (5e-324, 85), (608, 1e-300)]:
            with self.subTest(gbps=gbps, fp16=fp16), self.assertRaisesRegex(ValueError, 'range'):
                prompt_budget(weights, gbps, fp16)

    def test_bad_peaks(self):
        self.assertEqual(CARDS['B70'], (608, 183.5008, 367))
        self.assertEqual(CARDS['B50'], (224, 85.1968, 170))
        work = phase(inventory(self.tensors), 128)
        for value in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                roofline(work, value, 85)
            with self.assertRaises(ValueError):
                roofline(work, 224, value)


class LedgerTest(unittest.TestCase):
    """Reproduce the 80% plan's tables from its archived device records."""
    profile: str
    capture: ModuleType

    @classmethod
    def setUpClass(cls):
        cls.profile = PROFILE.read_text()
        cls.capture = capture_checks()

    def swap(self, old, new):
        self.assertEqual(self.profile.count(old), 1, old)
        return self.profile.replace(old, new)

    def test_batches(self):
        rows = self.capture.projection_events(self.profile)
        self.assertEqual([(r['start'], r['wall'], len(r['events'])) for r in rows],
                         [(0, 401_958_373, 464), (528, 306_212_903, 464), (1040, 321_149_302, 464)])
        # Every nanosecond of the host interval is a kernel, a gap or outside the device span.
        for row in self.capture.projection_times(self.profile):
            self.assertEqual(sum(v for k, v in row.items() if k not in ('start', 'wall')), row['wall'])
        first = self.capture.projection_times(self.profile)[0]
        self.assertEqual(first['J'] + first['D'], 180_694_374)

    def test_steady_layers(self):
        first, *later = self.capture.projection_events(self.profile)
        s = self.capture.steady_layers(first)
        self.assertEqual(s['periods'], 50)
        events = first['events']
        self.assertEqual(sum(s['ns'].values()), events[51 * 9][1] - events[9][1])
        # Integers above, scale once here: 51 layers from 50 complete periods.
        for key, ms in (('joint', 113.650), ('down', 66.821), ('q_gate', 23.629), ('kv', 2.863), ('o', 14.619),
                        ('gate_to_o', 26.692), ('o_to_joint', 7.765), ('down_to_q', 7.804), ('other_gaps', 0.286)):
            with self.subTest(key=key):
                self.assertAlmostEqual(s['ns'][key] * 51 / 50 / 1e6, ms, places=3)
        self.assertAlmostEqual(sum(s['ns'].values()) * 51 / 50 / 1e6, 264.131, places=3)
        # The cold first layer would otherwise be booked as attention.
        self.assertGreater(events[6][1] - events[5][2], 95_000_000)
        gaps = [self.capture.steady_layers(r)['median_gate_to_o_ns'] for r in (first, *later)]
        self.assertEqual([round(g / 1e3) for g in gaps], [529, 830, 1035])

    def test_bad_events(self):
        lines = self.profile.splitlines(keepends=True)
        at = [i for i, line in enumerate(lines) if line.startswith('PP_EVENT 0 ')]
        q = at[51 * 9]
        swapped = lines.copy()
        swapped[at[7]], swapped[at[8]] = swapped[at[8]], swapped[at[7]]
        kind, begin = lines[at[8]].split()[2:4]
        overlap = lines[at[7]].rsplit(' ', 1)[0] + f' {int(begin) + 1}\n'
        self.assertEqual(kind, 'D')
        wrong = {
            'overlap': lines[:at[7]] + [overlap] + lines[at[8]:],
            'missing final Q': lines[:q] + lines[q + 1:],
            'renamed final Q': lines[:q] + [lines[q].replace(' Q ', ' O ')] + lines[q + 1:],
            'altered order': swapped,
            'duplicate event': lines[:q] + [lines[q]] + lines[q:],
            'missing batch': [line for line in lines if ' 1040 ' not in line],
        }
        for name, text in wrong.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.capture.projection_events(''.join(text))

    def marked(self):
        """The archived cold batch with made-up marks: norm, Q group, attention, O and FFN per layer."""
        row = self.capture.projection_events(self.profile)[0]
        events = row['events']
        marks = [('base', '-', 0, events[0][1] - 1000)]
        for i in range(52):
            layer = events[9 * i:9 * i + 9]
            marks.append(('RMS_NORM', f'attn_norm-{i}', layer[0][1] - 1, layer[0][1] - 200))
            marks.append(('MUL_MAT', f'Qcur-{i}', layer[0][1], layer[-1 if i == 51 else 5][2]))
            after = marks[-1][3]
            marks.append(('VIEW', f'Qcur-{i}', after + 10, after + 10))
            marks.append(('fa-sdpa', '-', after + 50, after + 50))
            if i < 51:
                marks.append(('MUL_MAT', f'attn_o_proj-{i}', layer[6][1], layer[6][2]))
                marks.append(('MUL_MAT', f'ffn_up-{i}', layer[7][1], layer[8][2]))
        lines = [f'PP_MARK 0 {label} {name} {n} {end - 5} {end - 5} {end}'
                 for n, (label, name, _, end) in enumerate(marks)]
        return row, ['PP_HOST 0 10 90000 1', *lines]

    def test_marks(self):
        row, lines = self.marked()
        t = self.capture.trace_charges('\n'.join(lines), row)
        self.assertEqual(sum(c['projection'] for c in t['charges']), sum(e - b for _, b, e in row['events']))
        self.assertEqual(sum(c['projection'] + c['other'] for c in t['charges']), t['span'])
        self.assertEqual((t['before_nodes'], t['dispatch'], t['after_nodes']), (10, 89_990, row['wall'] - 90_000))
        self.assertEqual(''.join(c['kinds'] for c in t['charges']), self.capture.ORDER)
        # The unnamed attention marks inherit their layer from the projections before them.
        self.assertEqual([c['layer'] for c in t['charges'] if c['label'] == 'fa-sdpa'], list(range(52)))

    def test_bad_marks(self):
        row, lines = self.marked()
        q = next(i for i, line in enumerate(lines) if ' Qcur-7 ' in line)
        base, view, sdpa = 1, q + 1, q + 2
        late = str(row['events'][63][1] + 5)  # inside the first projection of layer 7
        for name, error, bad in (
            ('no host record', 'one host record', lines[1:]),
            ('two graphs', 'host interval', ['PP_HOST 0 10 90000 2', *lines[1:]]),
            ('no base', 'missing base', lines[:base] + lines[base + 1:]),
            ('lost attention', '52 layers', lines[:sdpa] + lines[sdpa + 1:]),
            ('lost view', 'empty nodes', lines[:view] + lines[view + 1:]),
            ('no timestamps', 'ordered', lines[:q] + [' '.join(lines[q].split()[:5] + ['0'] * 3)] + lines[q + 1:]),
            ('swapped marks', 'ordered', lines[:q] + [lines[q + 1], lines[q]] + lines[q + 2:]),
            ('lost tail', 'outside the marks', lines[:-3]),
            ('split projection', 'crosses', lines[:q] + [' '.join(lines[q].split()[:5] + [late] * 3)] + lines[q + 1:]),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, error):
                self.capture.trace_charges('\n'.join(bad), row)

    def test_warm_roles(self):
        log = WARM_PROFILE.read_text()
        row, = self.capture.projection_events(log, ('warm2',))
        trace = self.capture.trace_charges(log, row)
        roles = self.capture.steady_roles(trace)
        self.assertEqual(sum(roles.values()) + trace['marker'] * len(trace['charges'])
                         + sum(c['projection'] for c in trace['charges']), trace['span'])
        self.assertAlmostEqual(sum(roles.values()) / 1e6, 47.031, places=3)
        for key, ms in (('fa-sdpa', 9.705), ('RMS_NORM post, residual', 8.569), ('UNARY attn_gate_sig', 6.893),
                        ('RMS_NORM norm', 6.812), ('CPY Qcur_rope_(view)_(permuted)_(copy)', 2.416),
                        ('FLASH_ATTN_EXT node_', 1.106)):
            with self.subTest(key=key):
                self.assertAlmostEqual(roles[key] / 1e6, ms, places=3)
        # Nodes without work must price out at zero, or the marker estimate is wrong.
        self.assertLess(abs(roles['views']), 100_000)

    def test_trains(self):
        s = ffn_trains(self.profile)
        native, padded = s['native'], s['padded']
        for row, quiet, sampled in ((native, 169.886, 170.052), (padded, 171.505, 171.838)):
            self.assertAlmostEqual(row['median_ms'], quiet, places=3)
            self.assertAlmostEqual(row['monitored_median_ms'], sampled, places=3)
        self.assertEqual((native['flagged'], native['samples']), (3, 285))
        self.assertEqual((padded['flagged'], padded['samples']), (46, 289))
        self.assertAlmostEqual(native['pooled_mhz'], 2290.89, places=2)
        self.assertAlmostEqual(padded['pooled_mhz'], 2291.25, places=2)
        self.assertEqual(s['padded_pairs_won'], 0)

    def test_padding_is_not_useful(self):
        s = ffn_trains(self.profile)
        budget = prompt_budget(inventory(synthetic_tensors()), *CARDS['B70'][:2])
        limit = 51 * budget['full_ffn_block_budget_ms']
        self.assertAlmostEqual(limit, 148.106, places=3)
        # Grant padded kernels full-wave rates, but only on the 312 + 104 native groups.
        self.assertAlmostEqual(s['padded']['native_work_ms'], 156.601, places=3)
        self.assertLess(s['padded']['native_work_ms'], s['padded']['median_ms'])
        self.assertEqual(s['useful_ops'], 51 * 2 * 512 * 3 * EMBED * FFN)
        self.assertAlmostEqual(s['useful_ops'] / s['padded']['native_work_ms'] / 1e9, 132.97, places=2)
        self.assertGreater(s['padded']['native_work_ms'], limit)
        # A padded train posing as native work must not earn native credit.
        with self.assertRaisesRegex(ValueError, 'train'):
            ffn_trains(self.swap('TRAIN full=1 round=3 monitor=0', 'TRAIN full=0 round=3 monitor=0'))

    def test_bad_trains(self):
        lines = self.profile.splitlines(keepends=True)
        at = next(i for i, line in enumerate(lines) if line.startswith('TRAIN '))
        old = 'exact=153 guards PASS span=171652188'
        for name, text in {
            'duplicate': ''.join(lines[:at] + [lines[at]] + lines[at:]),
            'missing': ''.join(lines[:at] + lines[at + 1:]),
            'inexact': self.swap(old, old.replace('153', '152')),
            'guard': self.swap(old, old.replace('PASS', 'FAIL')),
            'span': self.swap(old, old.replace('188', '189')),
        }.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'train'):
                ffn_trains(text)


class ScreenTest(unittest.TestCase):
    """Whole-prompt screen: refusals on synthetic ledgers, then the archived records."""
    inputs: dict[str, Any]
    text: str

    @classmethod
    def setUpClass(cls):
        cls.text = SCREEN_INPUTS.read_text()
        cls.inputs = screen_inputs(cls.text)

    @staticmethod
    def rows(total=172.0, **kw):
        # One measured row per group except transfers, which a synthetic ledger measures too.
        parts = {g: total / len(GROUPS) for g in GROUPS}
        return [row(g, g, 'measured', parts[g], 'synthetic', **kw) for g in GROUPS]

    def test_synthetic_pass(self):
        r = ledger(self.rows(172.0), [], 'settled')
        self.assertEqual((r['status'], r['unknown']), ('MET', []))
        self.assertAlmostEqual(r['measured_ms'], 172.0)
        self.assertEqual(ledger(self.rows(173.000), [], 'settled')['status'], 'MET')

    def test_boundary_is_not_a_pass(self):
        for total in (173.0001, 173.1, 173.153, 173.1539):
            with self.subTest(total=total):
                self.assertEqual(ledger(self.rows(total), [], 'settled')['status'], 'BOUNDARY')
        self.assertEqual(ledger(self.rows(173.154), [], 'settled')['status'], 'NOT MET')
        self.assertEqual(decide(173.153, True), 'BOUNDARY')
        with self.assertRaises(ValueError):
            decide(math.nan, True)

    def test_refusals(self):
        good = self.rows(100.0)
        cases = {
            'section 69': ('section 69', [dict(r, source='section 69 gate-to-O') if r['group'] == 'O' else r for r in good]),
            'padded': ('padded', [dict(r, padded=True) if r['group'] == 'J' else r for r in good]),
            'mixed': ('first and settled', [dict(r, clock='first') if r['group'] == 'D' else r for r in good]),
            'overlap': ('overlapping', [dict(r, covers=('J',)) if r['group'] == 'D' else r for r in good]),
            'duplicate': ('duplicate', good + [dict(good[0])]),
            'nan': ('finite', [dict(r, ms=math.nan) if r['group'] == 'Q' else r for r in good]),
            'bad group': ('bad row', [dict(r, group='X') if r['group'] == 'Q' else r for r in good]),
            'unknown with time': ('unknown row', [dict(r, kind='unknown') if r['group'] == 'XFER' else r for r in good]),
        }
        for group in GROUPS:  # head, tail, transfers and host are required, like every projection
            cases[f'no {group}'] = (f'lacks {group}', [r for r in good if r['group'] != group])
        for name, (error, rows) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, error):
                ledger(rows, [], 'settled')
        with self.assertRaisesRegex(ValueError, 'first and settled'):
            ledger(good, [], 'first')
        with self.assertRaisesRegex(ValueError, 'clock'):
            ledger(good, [], 'warm')

    def test_unknown_and_vehicle_never_pass(self):
        rows = [dict(r, kind='unknown', ms=None) if r['group'] == 'XFER' else r for r in self.rows(100.0)]
        r = ledger(rows, [], 'settled')
        self.assertEqual((r['status'], r['unknown']), ('INCOMPLETE', ['XFER']))
        # Unknown parts only add time: a measured total over the budget is a verdict anyway.
        big = [dict(r, ms=30.0) if r['kind'] == 'measured' else r for r in rows]
        self.assertEqual(ledger(big, [], 'settled')['status'], 'NOT MET')
        replay = [dict(r, vehicle='replay') if r['group'] == 'J' else r for r in self.rows(100.0)]
        self.assertEqual(ledger(replay, [], 'settled')['status'], 'INCOMPLETE')

    def test_credits(self):
        rows = self.rows(190.0)
        r = ledger(rows, [credit('a', 5.0, 'GAP', 'a', 'x'), credit('b', 4.0, 'Q', 'b', 'x')], 'settled')
        self.assertAlmostEqual(r['with_conditional_ms'], 181.0)
        # A conditional saving never turns a miss into a pass.
        r = ledger(self.rows(175.0), [credit('a', 5.0, 'GAP', 'a', 'x')], 'settled')
        self.assertEqual(r['status'], 'NOT MET')
        self.assertLess(r['with_conditional_ms'], 173.0)
        for name, error, credits in (
            ('same cause twice', 'twice', [credit('a', 1.0, 'GAP', 'k', 'x'), credit('b', 1.0, 'Q', 'k', 'x')]),
            ('bigger than its target', 'not a saving', [credit('a', 99.0, 'GAP', 'k', 'x')]),
            ('negative', 'not a saving', [credit('a', -1.0, 'GAP', 'k', 'x')]),
            ('wrong target', 'not a saving', [credit('a', 1.0, 'NOWHERE', 'k', 'x')]),
            ('other clock', 'first and settled', [credit('a', 1.0, 'GAP', 'k', 'x', clock='first')]),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, error):
                ledger(rows, credits, 'settled')

    def test_whole_prompt(self):
        base, full = prompt_ms(self.inputs, 'base'), prompt_ms(self.inputs, 'all')
        self.assertAlmostEqual(base['first'], 267.70, places=2)
        self.assertAlmostEqual(base['settled'], 285.13, places=2)
        self.assertAlmostEqual(full['first'], 258.63, places=2)
        self.assertAlmostEqual(full['settled'], 274.98, places=2)
        self.assertEqual(decide(full['first'], True), 'NOT MET')
        self.assertAlmostEqual(full['settled'] - BUDGET_MS, 101.829, places=3)
        # The hooks are not additive: tiles + norm + mask staging alone would claim more than all three did.
        parts = sum(prompt_ms(self.inputs, a)['settled'] for a in ('tile', 'norm', 'mask'))
        self.assertGreater(base['settled'] * 3 - parts, base['settled'] - full['settled'])

    def test_ffn_replay(self):
        r = ffn_replay(self.inputs)
        self.assertAlmostEqual(r['joint']['span'], 179.019, places=3)
        self.assertAlmostEqual(r['joint']['joint'], 109.231, places=3)
        self.assertAlmostEqual(r['joint']['down'], 69.624, places=3)
        for arm in ('hint6', 'ckpt4'):  # no candidate beats the control
            self.assertEqual(r[arm]['slower_rounds'], 4)
            self.assertGreater(r[arm]['paired_diff'], 0)
        self.assertGreater(r['joint']['span'], BUDGET_MS)
        # Refuse an arm that is not exact, or a round that repeats.
        lines = self.text.splitlines()
        at = next(i for i, line in enumerate(lines) if line.startswith('FFNTRAIN'))
        for name, text in (('inexact', lines[at].replace('exact=1', 'exact=0')), ('repeat', lines[at])):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'FFN'):
                screen_inputs('\n'.join(lines[:at] + [text] + lines[at:]) if name == 'repeat'
                              else '\n'.join(lines[:at] + [text] + lines[at + 1:]))

    def test_shapes(self):
        s = shape_screen(self.inputs)
        self.assertAlmostEqual(s['q']['ahead'][6]['ratio'], 0.9277, places=4)
        self.assertEqual(s['q']['ahead'][6]['faster_rounds'], 3)
        self.assertAlmostEqual(s['q']['ahead'][6]['diff_us'], 13.125, places=3)
        self.assertGreater(s['o']['ahead'][6]['ratio'], 1)
        self.assertAlmostEqual(s['kv']['control_us'], 27.917, places=3)

    def test_bad_inputs(self):
        lines = self.text.splitlines()
        at = next(i for i, line in enumerate(lines) if line.startswith('BENCH'))
        cases = {
            'failed guard': lines[:at] + [lines[at].replace('guard=VALID', 'guard=SUSPECT')] + lines[at + 1:],
            'lost run': lines[:at] + lines[at + 1:],
            'short run': lines[:at] + [re.sub(r', [\d.]+\] src', '] src', lines[at])] + lines[at + 1:],
            'garbage': lines + ['TRAIN nothing'],
        }
        for name, bad in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                screen_inputs('\n'.join(bad))

    def test_screen_report(self):
        r = screen_report()
        self.assertEqual((r['direct']['first']['status'], r['direct']['settled']['status']), ('NOT MET', 'NOT MET'))
        self.assertAlmostEqual(r['direct']['first']['over_ms'], 85.480, places=3)
        led = r['ledger_settled']
        # The measured parts add up to the host wall of the warm batch, and nothing is counted twice.
        self.assertAlmostEqual(led['measured_ms'], r['trace']['wall'], places=9)
        self.assertEqual((led['status'], led['unknown'], led['largest']['name']), ('NOT MET', ['transfers'], 'J'))
        self.assertAlmostEqual(led['largest']['ms'], 116.459, places=3)
        self.assertAlmostEqual(led['by_group']['GAP'], 48.865, places=3)
        self.assertAlmostEqual(led['by_group']['HOST'], r['trace']['host_record'], delta=0.05)
        self.assertGreater(led['with_conditional_ms'], BOUNDARY_MS)
        self.assertAlmostEqual(r['ffn_floor']['over_ms'], 5.866, places=3)
        self.assertEqual(r['ffn_floor']['status'], 'NOT MET')
        # The cool first repeat has no component profile: that ledger cannot decide anything.
        self.assertEqual(r['ledger_first']['status'], 'INCOMPLETE')
        self.assertIsNone(r['ledger_first']['largest'])
        # The sigmoid A/B is one first-clock repeat: a settled ledger refuses it.
        sigmoid = credit('sigmoid', r['sigmoid_first_clock']['saving_ms'], 'GAP', 'sigmoid', 'x', clock='first')
        with self.assertRaisesRegex(ValueError, 'first and settled'):
            ledger(self.rows(190.0), [sigmoid], 'settled')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gguf', nargs='*', type=Path)
    parser.add_argument('--self-test', action='store_true', help='run synthetic checks without model files')
    parser.add_argument('--screen', action='store_true', help='print the whole-prompt ledger from the archived records')
    parser.add_argument('--gbps', type=float, help='custom peak GB/s (supply both peaks to replace B70/B50)')
    parser.add_argument('--fp16-tflops', type=float, help='custom dense FP16 peak TFLOPS')
    args = parser.parse_args()
    if args.self_test:
        if args.gguf or args.gbps is not None or args.fp16_tflops is not None:
            parser.error('use --self-test alone')
        unittest.main(argv=[sys.argv[0]])
    if args.screen:
        if args.gguf or args.gbps is not None or args.fp16_tflops is not None:
            parser.error('use --screen alone')
        try:
            print(json.dumps(screen_report(), indent=2, allow_nan=False))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    if not args.gguf:
        parser.error('specify at least one GGUF, --screen or --self-test')
    cards = CARDS
    if args.gbps is not None or args.fp16_tflops is not None:
        if args.gbps is None or args.fp16_tflops is None:
            parser.error('supply both --gbps and --fp16-tflops')
        cards = {'custom': (args.gbps, args.fp16_tflops, None)}
    try:
        reports = [report(path, cards) for path in args.gguf]
        print(json.dumps({
            'reference': 'Ideal GPU, empty prefix, one PP ubatch, last-row logits. No CPU placement discount.',
            'target': '80% of min(useful weight bandwidth, dense FP16-equivalent MAC rate); not native quant rate.',
            'models': reports,
        }, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
