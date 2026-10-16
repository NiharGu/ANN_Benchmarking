"""Only search calls and Python loop overhead are inside the timed interval."""
from time import perf_counter
import numpy as np


def measure_search(index, queries, repeats=5, batch=False, clock=perf_counter):
    if len(queries) == 0 or repeats < 1:
        raise ValueError("Need queries and positive repetitions")
    index.search(queries[:min(8, len(queries))], 10)
    rows = []
    ids = None
    for repetition in range(repeats):
        ids = None if batch else np.empty((len(queries), 10), dtype="int64")
        start = clock()
        if batch:
            _, ids = index.search(queries, 10)
        else:
            # Output assignment and Python loop overhead are included consistently.
            for i in range(len(queries)):
                _, found = index.search(queries[i:i + 1], 10)
                ids[i] = found[0]
        elapsed = clock() - start
        if elapsed <= 0:
            raise ValueError("Timer returned nonpositive duration")
        rows.append({"repetition": repetition, "elapsed_s": elapsed,
                     "query_count": len(queries), "qps": len(queries) / elapsed})
    return rows, ids
