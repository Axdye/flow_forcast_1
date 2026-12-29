"""Alternating repeated latency measurements with raw paired observations."""

import statistics
import time

import torch


def summarize(values):
    values = sorted(values)

    def percentile(p):
        pos = (len(values) - 1) * p
        low = int(pos)
        high = min(low + 1, len(values) - 1)
        return (
            values[low] * (high - pos) + values[high] * (pos - low) if high != low else values[low]
        )

    return {
        "count": len(values),
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "mean_ms": statistics.fmean(values),
        "std_ms": statistics.pstdev(values),
    }


def interleave(functions, *, device="cpu", rounds=5, iterations=100, warmup=20):
    if rounds < 1 or iterations < 1 or warmup < 0:
        raise ValueError("invalid timing counts")
    device = torch.device(device)
    for function in functions.values():
        for _ in range(warmup):
            function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    records = []
    names = list(functions)
    for round_id in range(rounds):
        for iteration in range(iterations):
            ordered = names if (iteration + round_id) % 2 == 0 else names[::-1]
            for position, name in enumerate(ordered):
                if device.type == "cuda":
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record()
                    functions[name]()
                    end.record()
                    end.synchronize()
                    elapsed = float(start.elapsed_time(end))
                else:
                    start = time.perf_counter_ns()
                    functions[name]()
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                records.append(
                    dict(
                        round=round_id, iteration=iteration, order=position, method=name, ms=elapsed
                    )
                )
    summaries = {
        name: summarize([r["ms"] for r in records if r["method"] == name]) for name in names
    }
    per_round = [
        {
            "round": i,
            "method": name,
            **summarize([r["ms"] for r in records if r["method"] == name and r["round"] == i]),
        }
        for i in range(rounds)
        for name in names
    ]
    return {
        "device": str(device),
        "rounds": rounds,
        "iterations_per_round": iterations,
        "warmup": warmup,
        "methods": summaries,
        "per_round": per_round,
    }, records
