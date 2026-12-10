import os
import sys


def main(path):
    times = []
    with open(path) as source:
        for line in source:
            if not line.startswith("mode=mpi_cuda "):
                continue
            row = dict(field.split("=", 1) for field in line.split())
            if (row["M"], row["N"], row["gpus"]) != ("1200", "1800", "1"):
                continue
            if (row["procs"], row["converged"], row["iterations"]) != ("1", "1", "2257"):
                raise ValueError("Expected one rank and convergence in 2257 iterations")
            if float(row["restart_s"]) != 0:
                raise ValueError("A restart occurred; this operation count assumes none")
            elapsed = float(row["time_s"])
            if not 0 < elapsed < float("inf"):
                raise ValueError("Invalid time_s")
            times.append(elapsed)
    if len(times) != 3:
        raise ValueError("Expected exactly three matching runs, found %d" % len(times))

    nodes = (1200 - 1) * (1800 - 1)
    iterations = 2257
    work = nodes * iterations * (11 + 11 + 7)
    mean_time = sum(times) / len(times)
    print("FP64 operations per interior node per iteration: product=11 trial=11 advance=7")
    print("Counting +, -, *, / as one operation each; FMA counts as two.")
    print("Pointwise work only; warp reductions, initialization and final residual excluded.")
    print("interior_nodes=%d iterations=%d pointwise_flop=%d" % (nodes, iterations, work))
    for run, elapsed in enumerate(times, 1):
        print("run=%d time_s=%.6f effective_GFLOP_s=%.3f" % (run, elapsed, work / 1e9 / elapsed))
    print("mean_time_s=%.6f work_over_mean_time_GFLOP_s=%.3f" % (mean_time, work / 1e9 / mean_time))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("Usage: python work_rate.py [results_file]")
    default = os.path.join(os.path.dirname(__file__), "c2_gpu1.txt")
    try:
        main(sys.argv[1] if len(sys.argv) == 2 else default)
    except (IOError, KeyError, ValueError) as error:
        sys.exit(str(error))
