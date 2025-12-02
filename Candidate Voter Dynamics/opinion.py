import numpy as np

class OpinionModel:
    def __init__(self, nu=0.01, gamma=0.1, alpha=0.5, steps=1000,n_candidates=5):
        if alpha is None:
            alpha = [1.0] + [0.2] * (n_candidates - 1)
        self.alpha = np.array(alpha)
        self.gamma = gamma
        self.nu = nu
        self.steps = steps
        self.n_candidates = n_candidates

    def three_candidate_run(self, size=1000):
        opinions = np.random.choice([0, 1, 2], size=size)
        history = []

        for _ in range(self.steps):
            for i in range(size):
                peer = np.random.randint(size)
                if np.random.rand() < self.gamma:
                    opinions[i] = opinions[peer]
                elif np.random.rand() < self.nu:
                    opinions[i] = np.random.choice([0, 1, 2])
            history.append(opinions.copy())

        return np.array(history)

    def n_candidate_run(self, size=1000, n_candidates=5):
        opinions = np.random.choice(range(n_candidates), size=size)
        history = []

        for _ in range(self.steps):
            for i in range(size):
                peer = np.random.randint(size)
                if np.random.rand() < self.gamma:
                    opinions[i] = opinions[peer]
                elif np.random.rand() < self.nu:
                    opinions[i] = np.random.choice(range(n_candidates))
            history.append(opinions.copy())

        return np.array(history)