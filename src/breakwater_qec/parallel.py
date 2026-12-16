"""Worker pools that do not oversubscribe the machine.

numpy, scipy and the BLAS libraries they use start one thread per core in every process. With a pool of n
workers that is n x cores threads, which can drive the load average far above the core count and slow
everything down. `pool(n)` gives a ProcessPoolExecutor whose workers each use one math-library thread: the
limits are set in the environment the workers start with and again when each worker starts.
"""

from __future__ import annotations

import contextlib
import os
from concurrent.futures import ProcessPoolExecutor

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def pin_threads(n: int = 1) -> None:
    """Limit math-library threads in this process.

    Sets the usual thread-count environment variables and, if threadpoolctl is installed, also limits
    libraries already loaded. Used as the worker initializer of `pool`.

    Parameters
    ----------
    n : int, optional
        Threads per math library (default 1).
    """
    for v in THREAD_VARS:
        os.environ[v] = str(n)
    try:  # optional: also limits libraries already loaded
        from threadpoolctl import threadpool_limits

        threadpool_limits(n)
    except ImportError:
        pass


@contextlib.contextmanager
def _env(n: int):
    old = {v: os.environ.get(v) for v in THREAD_VARS}
    for v in THREAD_VARS:
        os.environ[v] = str(n)
    try:
        yield
    finally:
        for v, x in old.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x


def pool(max_workers: int, mp_context=None, threads_per_worker: int = 1) -> ProcessPoolExecutor:
    """A process pool whose workers each use a fixed number of math-library threads.

    Parameters
    ----------
    max_workers : int
        Number of worker processes; all are started before this returns.
    mp_context : multiprocessing context, optional
        Passed to `concurrent.futures.ProcessPoolExecutor` (for example ``multiprocessing.get_context("spawn")``).
    threads_per_worker : int, optional
        Math-library threads per worker (default 1).

    Returns
    -------
    concurrent.futures.ProcessPoolExecutor
        Use it as a context manager so the workers are shut down.
    """
    with _env(threads_per_worker):
        ex = ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp_context,
            initializer=pin_threads,
            initargs=(threads_per_worker,),
        )
        # workers are started lazily; start them now so they inherit the limited environment
        for _ in range(max_workers):
            ex.submit(int, 0)
    return ex
