import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import quad
from sklearn.mixture import GaussianMixture

# --- Utility Functions ---

def get_gaussian_mixture_model(means, variances, weights, max_candidates=5):
    means = np.array(means[:max_candidates])
    variances = np.array(variances[:max_candidates])
    weights = np.array(weights[:max_candidates])
    weights /= weights.sum()

    n_components = len(means)
    gmm = GaussianMixture(n_components=n_components, random_state=0)
    gmm.means_ = means.reshape(-1, 1)
    gmm.covariances_ = variances.reshape(-1, 1, 1)
    gmm.weights_ = weights

    gmm.precision_ = np.zeros_like(gmm.covariances_)
    gmm.precisions_cholesky_ = np.zeros_like(gmm.covariances_)

    for i in range(n_components):
        cov = gmm.covariances_[i]
        precision = np.linalg.inv(cov)
        gmm.precision_[i] = precision
        gmm.precisions_cholesky_[i] = np.linalg.cholesky(precision)
    return gmm

def pdf(x, model):
    x = np.array(x).reshape(-1, 1)
    return np.exp(model.score_samples(x))

def loyalty(z, gamma):
    return np.exp(-z / gamma)

def candidate_derivative(pos, gamma, model, lower, upper, h=1e-4):
    def integrand(x, p):
        return pdf([x], model)[0] * loyalty(abs(p - x), gamma)
    fwd = quad(lambda x: integrand(x, pos + h), lower, upper)[0]
    bwd = quad(lambda x: integrand(x, pos - h), lower, upper)[0]
    return (fwd - bwd) / (2 * h)

def simulate_dynamics(c_positions, eagerness, gamma, steps, model):
    traj = {i: [pos] for i, pos in enumerate(c_positions)}
    positions = c_positions.copy()

    for _ in range(steps):
        new_positions = []
        for i, pos in enumerate(positions):
            lower = (positions[i - 1] + pos) / 2 if i > 0 else -np.inf
            upper = (pos + positions[i + 1]) / 2 if i < len(positions) - 1 else np.inf
            grad = candidate_derivative(pos, gamma, model, lower, upper)
            new_positions.append(pos + eagerness[i] * grad)
        positions = new_positions
        for i, pos in enumerate(positions):
            traj[i].append(pos)
    return traj, positions

def compute_vote_shares(positions, gamma, model):
    shares = []
    n = len(positions)
    for i in range(n):
        lower = (positions[i - 1] + positions[i]) / 2 if i > 0 else -np.inf
        upper = (positions[i] + positions[i + 1]) / 2 if i < n - 1 else np.inf
        share = quad(lambda x: pdf([x], model)[0] * loyalty(abs(positions[i] - x), gamma), lower, upper)[0]
        shares.append(share)
    return shares

# --- Streamlit App ---

st.title("Candidate Voter Dynamics")

st.write("This app is used for studying the trends of voters when it comes to voting during elections of various candidates using mathemmatical models. We project how the change in voter's opinion affect how a candidate performs in the election.\n This app is meant for educational purposes mostly for professor - student in a classroom. These simulations use differential equations as a mathematical foundation for the model. This app is accompagnied by a paper which also helps guide the user through the app.")

st.header("Evolution of Voter Beliefs")
st.write("We assume each person’s opinions can be represented by a single real number x. In politics, this can be seen as the ”left-right axis,” where values of x on the left represent ”left” views, and those on the right represent ”right” views.Although this is a simplification, it captures some truth, since political opinions on various issues tend to be correlated: knowing your opinions on immigration and organized prayer in schools allows us to make an educated guess about your stance on a single-payer healthcare system, even if we can’t determine it exactly.")
st.image("two bumps.png", width = 300)
st.image("formula.png", width = 300)

st.write("Use the control panel on the left to pick how many candidates you want, the eagerness , gamma(voter loyalty), how many simulation steps, etc.. We suggest you start with 2 candidates first and smaller simulation steps because the app is slow.")
# -- Sidebar Controls --
st.sidebar.header("Configuration")

num_candidates = st.sidebar.slider("Number of Candidates", 2, 5, 3)
steps = st.sidebar.slider("Simulation Steps", 10, 200, 50, step=10)
gamma = st.sidebar.slider("Voter Loyalty (Gamma)", 0.1, 5.0, 1.0, 0.1)

st.sidebar.subheader("Candidate Eagerness")
eagerness = [st.sidebar.slider(f"Eagerness {i+1}", 0.0, 2.0, 1.0, 0.1) for i in range(num_candidates)]

st.sidebar.subheader("Voter Distribution")
components = num_candidates
means = [st.sidebar.slider(f"Mean {i+1}", -5.0, 5.0, float(i * 2 - 2), 0.1) for i in range(components)]
variances = [st.sidebar.slider(f"Variance {i+1}", 0.1, 3.0, 0.5, 0.1) for i in range(components)]
weights = [st.sidebar.slider(f"Weight {i+1}", 0.0, 1.0, 1.0 / components, 0.05) for i in range(components)]

weights = np.array(weights) / sum(weights)
model = get_gaussian_mixture_model(means, variances, weights)

st.sidebar.subheader("Initial Candidate Positions")
initial_positions = sorted([st.sidebar.slider(f"Position {i+1}", -5.0, 5.0, float(i)) for i in range(num_candidates)])

# -- Run Simulation --
trajectories, final_positions = simulate_dynamics(initial_positions, eagerness, gamma, steps, model)
vote_shares = compute_vote_shares(final_positions, gamma, model)
total_votes = sum(vote_shares)
percent_shares = [round(v / total_votes * 100, 2) if total_votes > 0 else 0 for v in vote_shares]
winner = np.argmax(percent_shares)

# -- Output: Trajectory Plot --
fig1, ax1 = plt.subplots()
colors = plt.cm.viridis(np.linspace(0, 1, num_candidates))
for i in range(num_candidates):
    ax1.plot(trajectories[i], label=f"Candidate {i+1}", color=colors[i])
ax1.set_title("Trajectory of Candidate Positions")
ax1.set_xlabel("Time Step")
ax1.set_ylabel("Position")
ax1.legend()
st.pyplot(fig1)

st.markdown(f"###  Winner: Candidate {winner + 1} ({percent_shares[winner]}% of vote)")

# -- Gamma Sensitivity Plot --
gamma_range = np.linspace(0.1, gamma, 50)
test_positions = np.linspace(-1, 1, num_candidates)
curves = {i: [] for i in range(num_candidates)}

for g_val in gamma_range:
    try:
        _, final_pos = simulate_dynamics(test_positions.tolist(), eagerness, g_val, steps, model)
        for i in range(num_candidates):
            curves[i].append(final_pos[i])
    except Exception:
        for i in range(num_candidates):
            curves[i].append(np.nan)

fig2, ax2 = plt.subplots()
for i in range(num_candidates):
    ax2.plot(gamma_range, curves[i], label=f"Candidate {i+1}", color=colors[i])
ax2.set_title("Candidate Final Positions vs. Gamma")
ax2.set_xlabel("Gamma (Loyalty)")
ax2.set_ylabel("Final Position")
ax2.legend()
st.pyplot(fig2)

st.markdown(f"###  Winner: Candidate {winner + 1} ({percent_shares[winner]}% of vote)")

# -- Vote Share Bar Chart --
df = pd.DataFrame({
    "Candidate": [f"Candidate {i+1}" for i in range(num_candidates)],
    "Vote Share (%)": percent_shares
})
fig3, ax3 = plt.subplots()
ax3.bar(df["Candidate"], df["Vote Share (%)"], color=colors)
ax3.set_ylabel("Vote %")
ax3.set_title("Final Vote Share Distribution")
st.pyplot(fig3)

st.markdown(f"###  Winner: Candidate {winner + 1} ({percent_shares[winner]}% of vote)")

vary_index = st.sidebar.slider("Candidate to Vary", 1, num_candidates, 1) - 1
position_range = np.linspace(-4.0, 4.0, 100)

# Set fixed initial positions (you can customize this more)
fixed_positions = np.linspace(-3.0, 3.0, num_candidates)
support_curves = [[] for _ in range(num_candidates)]

for pos in position_range:
    current_positions = fixed_positions.copy()
    current_positions[vary_index] = pos  # vary this candidate's position

    shares = compute_vote_shares(current_positions.tolist(), gamma, model)
    total = sum(shares)
    for i in range(num_candidates):
        support = shares[i] / total if total > 0 else 0
        support_curves[i].append(support)

# Plotting
fig_support, ax_support = plt.subplots()
colors = plt.cm.viridis(np.linspace(0, 1, num_candidates))
for i in range(num_candidates):
    ax_support.plot(position_range, support_curves[i],
                    label=f"Candidate {i+1}",
                    color=colors[i],
                    linestyle="-" if i == vary_index else "--")

ax_support.set_title("Support vs. Position of Candidates")
ax_support.set_xlabel("Position of Candidates ")
ax_support.set_ylabel("Support (%)")
ax_support.legend()
st.pyplot(fig_support)

st.markdown(f"###  Winner: Candidate {winner + 1} ({percent_shares[winner]}% of vote)")


# -- Refined Gamma Sensitivity Plot --
gamma_range = np.linspace(0.1, 5.0, 100)
test_positions = np.linspace(-1, 1, num_candidates)
curves = {i: [] for i in range(num_candidates)}

for g_val in gamma_range:
    try:
        _, final_pos = simulate_dynamics(test_positions.tolist(), eagerness, g_val, steps, model)
        for i in range(num_candidates):
            curves[i].append(final_pos[i])
    except Exception:
        for i in range(num_candidates):
            curves[i].append(np.nan)

fig_gamma, ax_gamma = plt.subplots()
colors = plt.cm.viridis(np.linspace(0, 1, num_candidates))
for i in range(num_candidates):
    linestyle = "-" if i == 0 else "--"
    ax_gamma.plot(gamma_range, curves[i],
                  label=f"Candidate {i+1}",
                  color=colors[i],
                  linestyle=linestyle)

ax_gamma.set_title("Final Candidate Positions vs. Gamma")
ax_gamma.set_xlabel("Gamma (Voter Loyalty)")
ax_gamma.set_ylabel("Final Position")
ax_gamma.legend()
st.pyplot(fig_gamma)

st.success("Simulation complete. Candidate dynamics successfully visualized!")