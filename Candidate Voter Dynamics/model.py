import numpy as np



class SimulationResult:
    def __init__(self, history):
        self._history = history

    def n_candidate_run(self, size=1000, n_candidates=5, T=None):
        history_array = np.array(self._history[:T])  # Trim if T is set
        support = []

        for step_opinions in history_array:
            counts = np.bincount(step_opinions, minlength=n_candidates)
            proportions = counts / size
            support.append(proportions)

        support = np.array(support).T  # shape: (n_candidates, T)
        time = np.arange(support.shape[1])
        return support, time
    
def opinion(nu, gamma, alpha, steps):
    size = 1000           # number of individuals
    n_candidates = 5      # number of choices
    opinions = np.random.randint(n_candidates, size=size)  # initial opinions
    history = []

    if alpha is None:
        alpha = 0.5

    for _ in range(steps):
        new_opinions = opinions.copy()
        for i in range(size):
            # Random influence
            if np.random.rand() < nu:
                new_opinions[i] = np.random.randint(n_candidates)
                continue

            # Influence by interaction
            j = np.random.randint(size)
            if opinions[i] != opinions[j]:
                switch_prob = gamma * (1 - alpha)
                if np.random.rand() < switch_prob:
                    new_opinions[i] = opinions[j]

        opinions = new_opinions
        history.append(opinions.copy())

    return SimulationResult(history)