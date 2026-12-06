"""Verify diagnostic output without assuming the GPU and host clocks agree."""

import csv
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    executable = sys.argv[1]

    with tempfile.TemporaryDirectory(prefix="timing-probe-test-") as temporary:
        directory = Path(temporary) / "run"

        subprocess.run(
            [executable, "1024", "2", "1", "128", str(directory)],
            check=True,
        )

        calls = read(directory / "calls.csv")
        summaries = read(directory / "summary.csv")
        checks = read(directory / "checks.csv")
        calibration = read(directory / "calibration.csv")

        require(
            len(calls) == 12 and len(checks) == 6,
            "Unexpected trial count",
        )
        require(len(calibration) == 6, "Missing clock calibrations")
        require(
            "status=complete" in (directory / "run.txt").read_text(),
            "Incomplete run",
        )

        mapping = {
            "reported_kernel": "reported_kernel_ms",
            "reported_total": "reported_total_ms",
            "wrapper_steady": "wrapper_steady_ms",
            "wrapper_wall": "wrapper_wall_ms",
            "wrapper_raw": "wrapper_raw_ms",
            "outer_event": "outer_event_ms",
        }

        for row in calls:
            require(
                row["repeat_matches"] == "1",
                "Fixed-seed valuation changed",
            )
            require(
                int(row["n_observations"]) == 512,
                "Incorrect observation count",
            )
            require(
                (row["outer_event_ms"] == "") == (row["mode"] == "plain"),
                "Wrong event availability",
            )

            for key, value in row.items():
                if key != "mode" and value != "":
                    require(
                        math.isfinite(float(value)),
                        f"Non-finite field: {key}",
                    )

        expected_keys = {
            (x["mode"], x["exercise_intervals"], metric)
            for x in calls
            for metric, field in mapping.items()
            if x[field] != ""
        }
        actual_keys = {
            (x["mode"], x["exercise_intervals"], x["metric"])
            for x in summaries
        }

        require(
            actual_keys == expected_keys
            and len(summaries) == len(actual_keys),
            "Missing or duplicated timing summaries",
        )

        for row in summaries:
            values = [
                float(x[mapping[row["metric"]]])
                for x in calls
                if x["mode"] == row["mode"]
                and x["exercise_intervals"] == row["exercise_intervals"]
                and x[mapping[row["metric"]]] != ""
            ]

            expected = [
                min(values),
                statistics.median(values),
                sorted(values)[math.ceil(.95 * len(values)) - 1],
                max(values),
            ]

            require(
                int(row["count"]) == len(values),
                "Wrong summary count",
            )

            for key, value in zip(
                ("min_ms", "median_ms", "p95_ms", "max_ms"),
                expected,
            ):
                require(
                    math.isclose(
                        float(row[key]),
                        value,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ),
                    f"Wrong timing summary: {key}",
                )

        for row in checks:
            values = [
                x for x in calls
                if x["mode"] == row["mode"]
                and x["exercise_intervals"] == row["exercise_intervals"]
            ]

            require(
                int(row["count"]) == 2,
                "Missing mode/schedule trial",
            )
            require(
                int(row["repeat_mismatches"]) == 0,
                "Price repeat check failed",
            )

            expected = sum(
                float(x["reported_kernel_ms"])
                > float(x["reported_total_ms"])
                for x in values
            )
            require(
                int(row["kernel_gt_reported_total"]) == expected,
                "Timing counter lost observations",
            )

        # Clock discrepancies remain observations, not test failures.
        print("Timing-probe files, fixed-seed prices and summaries passed")


if __name__ == "__main__":
    main()
