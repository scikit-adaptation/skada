"""
Moment Matching with Multiple Source Domains
===========================================

This example compares source-only learning with baseline M3SDA on a synthetic
two-source, one-target dataset. Both models use identical architectures and
training budgets. Only M3SDA uses the moment alignment loss.

The toy data illustrate the method. they do not reproduce the DomainNet
experiments or the M3SDA-beta optimization procedure from [1]_.

.. [1] Peng et al. Moment Matching for Multi-Source Domain Adaptation.
       ICCV, 2019. https://openaccess.thecvf.com/content_ICCV_2019/html/
       Peng_Moment_Matching_for_Multi-Source_Domain_Adaptation_ICCV_2019_paper.html
"""
# Author: Christopher Engoang
#
# License: BSD 3-Clause
# sphinx_gallery_thumbnail_number = 1
# %% Imports

import matplotlib.pyplot as plt
import numpy as np
import torch

from skada.datasets import make_multi_source_gaussian
from skada.deep import M3SDA, M3SDALoss
from skada.deep._multi_source import _M3SDAModule


def plot_domains(X, y, sample_domain):
    """Show each domain with the same class colors and axis limits."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for ax, domain, name in zip(axes, (1, 2, -1), ("Source 1", "Source 2", "Target")):
        mask = sample_domain == domain
        ax.scatter(X[~mask, 0], X[~mask, 1], color="gray", alpha=0.08)
        for class_index, color in enumerate(("#2563eb", "#dc2626")):
            class_mask = mask & (y == class_index)
            ax.scatter(
                X[class_mask, 0],
                X[class_mask, 1],
                color=color,
                alpha=0.7,
                s=18,
                label=f"Class {class_index}",
            )
        ax.set(title=name, xlabel="Feature 1", xlim=(-4, 5), ylim=(-4, 5))
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].set_ylabel("Feature 2")
    fig.tight_layout()
    return fig


# %% Generate the domains
# The plotting layout follows the shifted-dataset example: common axes,
# consistent class colors, and a faint overlay of the other domains.
# True target labels are displayed only for interpretation and evaluation.

X, y_true, sample_domain = make_multi_source_gaussian(random_state=42)
X_test, y_test, test_domain = make_multi_source_gaussian(
    n_samples=1000, random_state=10000
)
y_train = y_true.copy()
y_train[sample_domain < 0] = -1
fig_domains = plot_domains(X, y_true, sample_domain)
plt.show()

# %% Compare source-only learning and baseline M3SDA
# Equation 2 sums source classification losses and adds reg * MD^2. A zero
# alignment weight leaves source classification only. The target
# features have no influence on this baseline's loss. Both models average the
# probabilities of their two source heads. Target labels are never fitted.

model_names = ["Source-only (no alignment)", "Baseline M3SDA"]
scores = np.zeros((2, 3))
models = []
torch.manual_seed(0)
initial_module = _M3SDAModule(input_dim=2, hidden_dim=32, n_classes=2, n_sources=2)
with torch.no_grad():
    initial_features = initial_module.extract_features(torch.from_numpy(X)).numpy()
previous_threads = torch.get_num_threads()
torch.set_num_threads(1)
try:
    for row_index, regularization in enumerate((0.0, 0.1)):
        model = M3SDA(
            input_dim=2,
            hidden_dim=32,
            reg=regularization,
            moment_order=2,
            max_epochs=50,
            batch_size=64,
            random_state=0,
            device="cpu",
        )
        model.fit(X, y_train, sample_domain=sample_domain)
        models.append(model)
        for column_index, domain in enumerate((1, 2, -1)):
            mask = test_domain == domain
            scores[row_index, column_index] = model.score(
                X_test[mask],
                y_test[mask],
                sample_domain=test_domain[mask],
                allow_source=True,
            )
finally:
    torch.set_num_threads(previous_threads)

# %% Evaluate independent samples from every domain
# All columns contain 2,000 test samples. Hyperparameters are fixed in advance;
# they are not selected to force improved target accuracy. Failure to transfer
# is a valid experimental outcome and must remain visible.

for name, row in zip(model_names, scores):
    print(f"{name}: " + " | ".join(f"{score:.1%}" for score in row))
fig_performance, ax = plt.subplots(figsize=(9, 3))
image = ax.imshow(scores * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(3), ["Source 1", "Source 2", "Target"])
ax.set_yticks(range(2), model_names)
for row_index, row in enumerate(scores):
    for column_index, accuracy in enumerate(row):
        ax.text(
            column_index,
            row_index,
            f"{accuracy:.1%}",
            ha="center",
            va="center",
            color="white" if accuracy > 0.7 else "black",
        )
ax.set_title("Independent test accuracy — unmodified input features")
fig_performance.colorbar(image, ax=ax, label="Accuracy (%)")
fig_performance.tight_layout()
plt.show()

# %% Inspect the common feature space and moment alignment
# All domains pass through the same extractor G. Compare its initialization,
# source-only training, and M3SDA training. Plot output coordinates 1 and 2
# directly; moment distances still use all 32 learned feature coordinates.
# No PCA or other projection is applied. Target labels only color the points.

feature_sets = [initial_features] + [
    model.transform(X, sample_domain=sample_domain, allow_source=True)
    for model in models
]
stage_names = ["Before training", "Source-only", "M3SDA"]
fig_features, feature_axes = plt.subplots(
    1, 3, figsize=(14, 4), sharex=True, sharey=True
)
moment_distances = np.zeros((3, 2))
for stage_index, (features, ax, name) in enumerate(
    zip(feature_sets, feature_axes, stage_names)
):
    tensors = torch.from_numpy(features)
    source_features = [tensors[sample_domain == domain] for domain in (1, 2)]
    target_features = tensors[sample_domain < 0]
    first_order = M3SDALoss(moment_order=1)(source_features, target_features).item()
    both_orders = M3SDALoss(moment_order=2)(source_features, target_features).item()
    moment_distances[stage_index] = [first_order, both_orders - first_order]
    print(
        f"{name}: first-order distance={first_order:.4f}, "
        f"second-order distance={both_orders - first_order:.4f}"
    )
    for domain, marker, domain_name in zip(
        (1, 2, -1), ("o", "^", "s"), ("Source 1", "Source 2", "Target")
    ):
        for label, color in enumerate(("#2563eb", "#dc2626")):
            mask = (sample_domain == domain) & (y_true == label)
            ax.scatter(
                features[mask, 0],
                features[mask, 1],
                color=color,
                marker=marker,
                alpha=0.5,
                s=15,
                label=f"{domain_name}, class {label}",
            )
    ax.set(title=name, xlabel="G(x), coordinate 1")
    ax.grid(alpha=0.2)
feature_axes[0].set_ylabel("G(x), coordinate 2")
feature_axes[-1].legend(fontsize=7)
fig_features.suptitle("Shared extractor G: output coordinates 1 and 2 (no PCA)")
fig_features.tight_layout()
plt.show()

# %% Measure both moment orders in the learned feature space
# Each bar includes source-target and source-source terms from Equation 1.
# Matching moments does not guarantee matching class-conditional distributions.

fig_moments, moment_ax = plt.subplots(figsize=(8, 4))
positions = np.arange(len(stage_names))
moment_ax.bar(positions - 0.18, moment_distances[:, 0], width=0.36, label="Order 1")
moment_ax.bar(positions + 0.18, moment_distances[:, 1], width=0.36, label="Order 2")
moment_ax.set_xticks(positions, stage_names)
moment_ax.set_ylabel("Full feature-space moment distance")
moment_ax.set_title("Contributions to MD² — no input centering")
moment_ax.legend()
fig_moments.tight_layout()
plt.show()
