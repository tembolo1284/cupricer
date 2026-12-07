#!/usr/bin/env python3
"""Integrate the shared host timer into the existing Phase 6 source tree.

Run from any directory. All expected edits are checked before files are written.
The --check option reports pending edits without changing files.
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = '#include "qmc/detail/host_clock.hpp"\n'
CLOCK = "qmc::detail::HostClock"


def replace_once(text, old, new, name):
    if new in text and old not in text:
        return text
    if text.count(old) != 1:
        raise RuntimeError(
            f"{name}: expected one occurrence of {old!r}"
        )
    return text.replace(old, new, 1)


def append_section(text, heading, section):
    if heading in text:
        if section.strip() not in text:
            raise RuntimeError(
                f"Existing section differs: {heading}"
            )
        return text
    return text.rstrip() + "\n\n" + section.strip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    changes = {}

    def save(name, text):
        path = ROOT / name
        if path.read_text() != text:
            changes[path] = text

    timed = {
        "src/pricer.cu": 2,
        "src/path_pricer.cu": 2,
        "src/risk.cu": 2,
        "src/cpu_pricer.cpp": 2,
        "src/risk.cpp": 2,
        "src/bermudan.cpp": 1,
        "src/bermudan.cu": 1,
        "benchmarks/benchmark.cu": 1,
        "benchmarks/path_benchmark.cpp": 2,
        "benchmarks/risk_benchmark.cpp": 2,
    }

    for name, count in timed.items():
        text = (ROOT / name).read_text()

        if "std::chrono::steady_clock" in text:
            if text.count("std::chrono::steady_clock") != count:
                raise RuntimeError(
                    f"{name}: unexpected timer layout"
                )
            text = text.replace(
                "std::chrono::steady_clock",
                CLOCK,
            )
        elif CLOCK not in text:
            raise RuntimeError(
                f"{name}: expected existing or migrated timer"
            )

        if INCLUDE not in text:
            text = INCLUDE + text

        if name.startswith("benchmarks/"):
            marker = (
                '        std::cerr << "host_clock=" << '
                "qmc::detail::HostClock::source() << '\\n';\n"
            )
            if marker not in text:
                text = replace_once(
                    text,
                    "    try {",
                    "    try {\n" + marker,
                    name,
                )

        save(name, text)

    for name in (
        "benchmarks/exercise_study.cpp",
        "benchmarks/timing_probe.cpp",
    ):
        text = (ROOT / name).read_text()

        if INCLUDE not in text:
            text = INCLUDE + text

        marker = (
            '        meta<<"host_clock="<<'
            "qmc::detail::HostClock::source()<<'\\n';\n"
        )

        if marker not in text:
            text = replace_once(
                text,
                "#ifdef __VERSION__",
                marker + "#ifdef __VERSION__",
                name,
            )

        if name.endswith("timing_probe.cpp"):
            text = replace_once(
                text,
                "probe_version=1",
                "probe_version=2",
                name,
            )

            text = text.replace(
                "material_reported_total_gt_wrapper",
                "material_reported_total_gt_selected_wrapper",
            )

            new = """total_gt+=qmc::detail::HostClock::uses_raw()
                    ? (s.host.raw_ms && detail::materially_larger(s.result.total_ms,*s.host.raw_ms))
                    : detail::materially_larger(s.result.total_ms,s.host.steady_ms);"""

            if new not in text:
                pattern = (
                    r"total_gt\s*\+=\s*detail::materially_larger"
                    r"\(\s*s\.result\.total_ms\s*,"
                    r"\s*s\.host\.steady_ms\s*\);"
                )
                text, count = re.subn(
                    pattern,
                    lambda _: new,
                    text,
                )
                if count != 1:
                    raise RuntimeError(
                        f"{name}: expected one total/wrapper check"
                    )

        save(name, text)

    sections = {
        "README.md": """## Host elapsed-time clock

Host timings now use Linux `CLOCK_MONOTONIC_RAW` when available, otherwise
`std::chrono::steady_clock`. CUDA kernel timings still use CUDA events.
Benchmark programs print `host_clock=...` on stderr; study and timing-probe runs
store it in run.txt. See [Timing diagnostics](docs/timing.md) for the observed
clock discrepancy and the follow-up commands. Target validation of this timer
change is pending; earlier validation results refer to the preceding revision.
""",
        "docs/quick_start.md": """## Host clock metadata

The shared host timer selects Linux `CLOCK_MONOTONIC_RAW` when available and
otherwise uses `std::chrono::steady_clock`. The selection remains fixed within
the process. CUDA events continue to measure GPU kernel intervals.

Keep benchmark clock metadata alongside the CSV:

```bash
./build.sh risk 1000000 8 5 304 > risk.csv 2> risk-metadata.txt
./build.sh benchmark 1000000 64 8 5 > paths.csv 2> paths-metadata.txt
./build.sh run reductions 1000000 5 > reductions.csv 2> reductions-metadata.txt
```

Study and timing-probe directories record `host_clock` in run.txt.
See [Timing diagnostics](timing.md) before comparing old and new host timings.
""",
        "docs/validation.md": """## Shared host-clock follow-up

The preceding probe revision passed the target test suite and repeated every
fixed-policy price and SE exactly. Both grids showed raw host intervals about
1.0909 times the steady-clock intervals. CUDA event intervals fit inside the
raw host wrapper within the probe's diagnostic allowance, including all measured
64-interval calls. This is evidence of clock disagreement, not proof of its cause.

The new shared timer is used by CPU/GPU pricing, risk, Bermudan training and
valuation, and benchmark wrapper totals. Tests cover duration conversion, the
portable fallback conversion and monotonic reads. The diagnostic probe retains
its original steady, wall and raw readings. Its total-versus-wrapper check now
uses the selected production clock, and run.txt identifies that clock.

Run the target checks after rebuilding:

```bash
./build.sh build -DBUILD_TESTING=ON &&
./build.sh test &&
./build.sh timing 262144 20 3 128 &&
./build.sh timing 262144 20 3 0
```

The timer migration's GPU execution remains pending. Do not reinterpret an older
validation result as acceptance of this revision. No speed threshold or clock
rescaling is introduced. See [Timing diagnostics](timing.md) for interpretation.
""",
        "docs/architecture.md": """## Shared host elapsed-time source

`detail/host_clock.hpp` owns the process-wide elapsed-time clock selection.
On Linux it probes `CLOCK_MONOTONIC_RAW` once, falling back to
`std::chrono::steady_clock` when unavailable. Later raw-clock failures raise
`std::system_error`; the timer never mixes clock domains within an interval.
The clock has no device-side role and does not replace CUDA event timing.

All production host timing sites and benchmark wrapper totals use this clock.
The timing probe deliberately retains separate diagnostic clock snapshots.
Benchmark stderr and study/probe run.txt identify the selected host source.
See [Timing diagnostics](timing.md) for the motivation and acceptance checks.
""",
        "docs/compute_model.md": """## Host clock selection update

Host elapsed times now use the shared timer in `detail/host_clock.hpp`, selecting
Linux `CLOCK_MONOTONIC_RAW` when available with a steady-clock fallback.
CUDA kernel intervals remain event-based. The timing probe still reads all its
diagnostic clocks separately; it does not conceal the observed discrepancy.
The earlier generic description of host timing should be read with this clock
selection in mind. See [Timing diagnostics](timing.md) for the measurements.
""",
    }

    for name, section in sections.items():
        text = (ROOT / name).read_text()
        text = append_section(
            text,
            section.splitlines()[0],
            section,
        )
        save(name, text)

    if not changes:
        print("Shared host-clock integration is already applied.")
        return

    for path in changes:
        print(
            ("Would update " if args.check else "Updating ")
            + str(path.relative_to(ROOT))
        )

    if not args.check:
        for path, text in changes.items():
            path.write_text(text)
        print("Done. Rebuild before running tests or benchmarks.")


if __name__ == "__main__":
    main()
