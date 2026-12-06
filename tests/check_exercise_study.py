"""Integration checks for the study's files and repeated-policy statistics."""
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


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    executable, backend = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="exercise-study-test-") as temporary:
        directory = Path(temporary) / "run"
        command = [executable, "quick", backend, "atm-put", "2", "100000", str(directory)]
        subprocess.run(command, check=True)
        policies = read_csv(directory / "policies.csv")
        summaries = read_csv(directory / "summary.csv")
        trees = read_csv(directory / "trees.csv")
        multiplier = 2 if backend == "both" else 1
        require(len(policies) == 27 * multiplier, "Unexpected policy row count")
        require(len(summaries) == 9 * multiplier, "Unexpected summary row count")
        require(len(trees) == 12, "Unexpected tree row count")
        require("status=complete" in (directory / "run.txt").read_text(), "Incomplete run")
        keys = ("case", "study", "backend", "training_paths", "valuation_paths", "degree", "exercise_intervals")
        groups = {}
        paired = {}
        for row in policies:
            for key, value in row.items():
                if key not in ("case", "study", "backend"):
                    require(math.isfinite(float(value)), f"Non-finite policy field: {key}")
            require(int(row["n_observations"]) == int(row["valuation_paths"]) // 2, "Wrong pair count")
            require(int(row["valuation_seed"]) == int(row["training_seed"]) + 1, "Wrong seed allocation")
            groups.setdefault(tuple(row[k] for k in keys), []).append(row)
            pair_key = tuple(row[k] for k in keys if k != "backend") + (row["replicate"],)
            paired.setdefault(pair_key, []).append(row)
        for row in summaries:
            items = groups[tuple(row[k] for k in keys)]
            require(len(items) == 3, "Missing replicas")
            require({r["replicate"] for r in items} == {"0", "1", "2"}, "Repeated replica index")
            prices = [float(r["price"]) for r in items]
            variances = [float(r["conditional_se"]) ** 2 for r in items]
            sd = statistics.stdev(prices)
            noise = statistics.mean(variances)
            expected = {
                "mean_price": statistics.mean(prices),
                "between_run_sd": sd,
                "mean_price_se": sd / math.sqrt(3),
                "rms_conditional_se": math.sqrt(noise),
                "noise_adjusted_policy_sd": math.sqrt(max(0, sd * sd - noise)),
            }
            for key, value in expected.items():
                require(math.isclose(float(row[key]), value, rel_tol=1e-10, abs_tol=1e-12),
                        f"Incorrect summary: {key}")
        if backend == "both":
            for rows in paired.values():
                require(len(rows) == 2, "Missing backend comparison")
                for key in ("training_seed", "valuation_seed", "training_value", "training_ms",
                            "disabled_rules", "degree_reductions"):
                    require(rows[0][key] == rows[1][key], f"Policy metadata differs: {key}")
        for row in trees:
            european, bermudan, american = (float(row[k]) for k in ("european", "bermudan", "american"))
            require(european <= bermudan + 1e-10 <= american + 2e-10, "Tree exercise ordering failed")
            require(row["bermudan_refinement_delta"] == "" or
                    math.isfinite(float(row["bermudan_refinement_delta"])), "Invalid tree delta")
        for args, message in [
            (["bad"], "profile"),
            (["quick", "bad"], "backend"),
            (["quick", "cpu", "bad"], "case"),
            (["quick", "cpu", "atm-put", "1025"], "workers"),
            (["quick", "cpu", "atm-put", "2", "18446744073709551615"], "overflow"),
            (command[1:], "already exists"),
        ]:
            result = subprocess.run([executable, *args], capture_output=True, text=True)
            require(result.returncode != 0 and message in result.stderr, f"Invalid CLI accepted: {args}")
        print("Study file, summary, stream-allocation and CLI checks passed")


if __name__ == "__main__":
    main()
