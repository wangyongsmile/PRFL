"""Public synthetic fixed-point workloads used by all three efficiency benchmarks."""

P = 2**127 - 1
SCALE = 2**24
SEED = 20261015
CONFIGS = ((1000, 10), (3000, 10), (5000, 10), (21840, 10), (1000, 30), (1000, 50))


def public_vectors(d, n):
    import numpy as np

    def vector(participant):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, participant])))
        values = np.clip(rng.normal(0.0, 0.3, d), -1, 1)
        return np.rint(values * SCALE).astype(np.int64).tolist()

    return [vector(i) for i in range(1, n + 1)], vector(0)
