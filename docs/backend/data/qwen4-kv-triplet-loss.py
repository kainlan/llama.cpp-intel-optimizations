#!/usr/bin/env python3
"""Qwen4 B70: whole Q8_0 triplets a device KV region would displace, and the break-even CPU and copy rates (llama.cpp-llci).

Offline arithmetic only: no model, no device. It mirrors kv_room_device_layer_bytes, kv_room_triplets_lost and
kv_room_break_even_gbps in ggml/src/ggml-sycl/kv-room-cost.hpp, which test-kv-room-cost pins. It publishes NO rate:
llama.cpp-073y owns the Q8_0 CPU expert rate. Every output is a break-even to compare with a measurement, and charges displacement only:
the GPU's own attention time is not in it, so "no triplet lost" is not a win.

Limit of the 85.9 MiB slack (llama.cpp-67su): it is the shared zone's live free figure, of which 72.25 MiB is the
prompt window ring's room. "No triplet lost" holds only when the KV itself takes the slack at run time, and then the
ring reserve pays, which is not charged here. A room the planner takes before placing experts gets none of it: run
with --slack-mib 0 for that case (see qwen4-b70-roofline.md).

    python3 -B docs/backend/data/qwen4-kv-triplet-loss.py [--slack-mib 85.9] [--scratch-mib 0]
"""
import argparse
import math

TRIPLET = 3_342_336            # one routed gate/up/down triplet (qwen4-b70-roofline.md, Bytes)
CAPACITY = 1_048_576           # cells, the default context
ROW = {"k": 1024, "v": 1024, "idx": 512}   # B per cell: 2 heads x 256 x f16 for K and V; indexer row of 512 B
ALIGN = 256                    # TLSF grain: every tensor extent rounds up to it
PAD_CELLS = 256                # llama pads the cells a flash-attention read covers to 256
DEVICE_LAYERS = 10             # attention layers with KV
P_DECODE = 8 / 256             # experts used per token over experts per layer (uniform average)
P_PROMPT = sum([6723, 6955, 7342, 5784]) / 4 / 10240   # per micro-batch distinct (layer, expert) share, fayu census
PROMPT_BATCHES = 4
DECODE_TOKENS = 127            # decode graphs of the A2 trace
CEIL_PROMPT_MS = 641.0         # A2 K1/K2 ceiling, all ten layers
CEIL_DECODE_MS = 2119.3
DEVICE_TRIPLETS = 6604         # resident routed triplets of the accepted placement; a loss above it cannot be paid
DDR_GBPS = 89.6                # two DDR5-5600 channels: no CPU expert rate can exceed it
FILLS = [512, 1024, 1536, 1792, CAPACITY]


def up(x, m):
    return -(-x // m) * m


def layer_bytes(fill, write):
    """One layer's device KV extent: the cells a padded read and the next write cover, each tensor on its own pitch."""
    cells = min(CAPACITY, up(fill + write, PAD_CELLS))
    return sum(up(cells * r, ALIGN) for r in ROW.values())


def triplets_lost(need, slack):
    return 0 if need <= slack else -(-(need - slack) // TRIPLET)


def break_even(t, p, events, ceil_ms, layers):
    """(gain ceiling ms, rate in GB/s at which the displaced triplets' reads eat the whole ceiling)."""
    gain = ceil_ms * layers / DEVICE_LAYERS
    if t == 0:
        return gain, 0.0
    return gain, t * TRIPLET * p * events / (gain * 1e6)   # bytes / (R GB/s) is ns


def copy_break_even(t, fill, layers, p, events, ceil_ms, rate, legs):
    """Copy rate (GB/s) at which the one-time copies eat what is left of the ceiling at CPU rate `rate`.
    Copies: the layers' filled KV out once, and `legs` passes of every displaced triplet (1 = restore, 2 = out and back)."""
    gain = ceil_ms * layers / DEVICE_LAYERS
    left = gain - t * TRIPLET * p * events / (rate * 1e6)
    if left <= 0:
        return None
    nbytes = layers * fill * sum(ROW.values()) + legs * t * TRIPLET
    return nbytes / (left * 1e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slack-mib", type=float, nargs="+", default=[85.9, 1.2, 0.0])
    ap.add_argument("--scratch-mib", type=float, default=0.0, help="graph reserve and scratch per layer")
    ap.add_argument("--rates", type=float, nargs="+", default=[5.6, 10.0, 22.0, 40.0])
    a = ap.parse_args()
    scratch = up(int(a.scratch_mib * 1048576), ALIGN)
    for slack_mib in a.slack_mib:
        slack = int(slack_mib * 1048576)
        print(f"\n== slack {slack_mib} MiB ({slack} B), scratch {a.scratch_mib} MiB per layer, triplet {TRIPLET} B ==")
        print("phase  fill     layers need_MiB lost  gain_ms  breakeven_GBps  verdict; copy-rate break-even GB/s at CPU rate "
              + "/".join(f"{r:g}" for r in a.rates) + " (legs=2)")
        for phase, write, p, ev, ceil in (("prompt", 512, P_PROMPT, PROMPT_BATCHES, CEIL_PROMPT_MS),
                                           ("decode", 1, P_DECODE, DECODE_TOKENS, CEIL_DECODE_MS)):
            for fill in FILLS:
                for n in (1, 2, 5, 10):
                    need = n * (layer_bytes(fill, write) + scratch)
                    t = triplets_lost(need, slack)
                    gain, r = break_even(t, p, ev, ceil, n)
                    verdict = ("no triplet lost" if t == 0 else "no fit: loses more triplets than the device holds"
                               if t > DEVICE_TRIPLETS else "no gain below DDR peak" if r > DDR_GBPS else "open")
                    cps = "/".join("-" if (c := copy_break_even(t, min(fill, CAPACITY), n, p, ev, ceil, rr, 2)) is None
                                   else f"{c:.2f}" for rr in a.rates) if t else "n/a"
                    print(f"{phase:6} {fill:8} {n:2} {need / 1048576:10.2f} {t:5} {gain:8.1f} {r:9.3f}  {verdict}; {cps}")

    print("\n== lost-triplet budget: the most triplets all ten layers' ceiling pays for at a CPU/stage rate ==")
    for phase, p, ev, ceil in (("prompt", P_PROMPT, PROMPT_BATCHES, CEIL_PROMPT_MS),
                               ("decode", P_DECODE, DECODE_TOKENS, CEIL_DECODE_MS)):
        print(phase, "  ".join(f"{r:g} GB/s: {ceil * r * 1e6 / (TRIPLET * p * ev):.0f}" for r in (1, 5.6, 10, 22, 40, DDR_GBPS)))


if __name__ == "__main__":
    main()
