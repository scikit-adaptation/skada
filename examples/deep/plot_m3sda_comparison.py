"""
Comparing Three M3SDA Methods
============================

Compare M3SDA, M3SDA-beta and a semi-supervised M3SDA extension on controlled
Gaussian domain translations. Small and larger shifts preserve class separation
and covariance. Tests are independent, and five paired seeds show variability.
"""
# Author: Christopher Engoang
#
# License: BSD 3-Clause
# sphinx_gallery_thumbnail_number = 2
# %% Imports

import matplotlib.pyplot as plt
import numpy as np
import torch

from skada.datasets import make_multi_source_gaussian
from skada.deep import M3SDA, M3SDABeta, M3SDASemiSupervised

# %% Define the protocol before evaluating test data
# Beta follows the three optimization phases in Equations 2--4 of Peng et al.
# (2019), https://arxiv.org/abs/1812.01754. It has two heads per source and
# three updates per batch. M3SDA with 150 epochs provides an additional budget
# reference, not an exact match in compute or model capacity.
#
# The semi-supervised extension uses 10% of target training labels (40/400).
# A class-balanced random subset simulates representative annotation in this
# synthetic experiment. Its selection uses training truth, never test labels.
# Unsupervised methods receive none of these labels. This information advantage
# is explicit: the comparison is not an equal-annotation-budget benchmark.

shifts = (0.5, 1.0)
shift_names = ("Smaller shift", "Larger shift")
seeds = range(5)
domain_ids = (1, 2, -1)
domain_names = ("Source 1", "Source 2", "Target")
configurations = [
    ("Source-only", M3SDA, 50, 0.0),
    ("M3SDA", M3SDA, 50, 0.1),
    ("M3SDA-beta", M3SDABeta, 50, 0.1),
    ("M3SDA semi-supervised (10%)", M3SDASemiSupervised, 50, 0.1),
    ("M3SDA (150 epochs)", M3SDA, 150, 0.1),
]


def reveal_representative_target_labels(y_true, domains, seed):
    """Reveal 20 randomly selected training observations from each target class."""
    labels = y_true.copy()
    labels[domains < 0] = -1
    generator = np.random.default_rng(20000 + seed)
    for class_label in (0, 1):
        candidates = np.flatnonzero((domains < 0) & (y_true == class_label))
        selected = generator.choice(candidates, size=20, replace=False)
        labels[selected] = y_true[selected]
    return labels


# %% Inspect the input distributions
# Within each domain, both classes receive the same translation. No input
# centering, rotations or class-dependent deformations are introduced.

fig_domains, domain_axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
for row, (shift, shift_name) in enumerate(zip(shifts, shift_names)):
    X, truth, domains = make_multi_source_gaussian(200, 42, shift=shift)
    for ax, domain, name in zip(domain_axes[row], domain_ids, domain_names):
        for class_label, color in enumerate(("#2563eb", "#e67e22")):
            mask = (domains == domain) & (truth == class_label)
            ax.scatter(
                *X[mask].T, color=color, s=12, alpha=0.4, label=f"C{class_label}"
            )
        ax.set(title=f"{shift_name}: {name}", xlabel="Feature 1")
        ax.grid(alpha=0.2)
    domain_axes[row, 0].set_ylabel("Feature 2")
domain_axes[0, -1].legend()
fig_domains.tight_layout()
plt.show()

# %% Fit the three methods and the two reference configurations
# All extractors start identically for each seed. Explicit loader generators
# pair the minibatch order across methods, including beta. Method settings are
# fixed before scoring; we report every seed, with no checkpoint selection.

accuracies = np.empty((len(shifts), len(seeds), len(configurations), 3))
previous_threads = torch.get_num_threads()
torch.set_num_threads(1)
try:
    for shift_index, shift in enumerate(shifts):
        for seed in seeds:
            X, truth, domains = make_multi_source_gaussian(200, 42 + seed, shift=shift)
            X_test, y_test, test_domains = make_multi_source_gaussian(
                1000, 10000 + seed, shift=shift
            )
            masked_labels = truth.copy()
            masked_labels[domains < 0] = -1
            partial_labels = reveal_representative_target_labels(truth, domains, seed)
            for method_index, (name, method, epochs, reg) in enumerate(configurations):
                torch.manual_seed(seed)
                extractor = torch.nn.Sequential(
                    torch.nn.Linear(2, 32),
                    torch.nn.ReLU(),
                    torch.nn.Linear(32, 32),
                    torch.nn.ReLU(),
                )
                model = method(
                    extractor,
                    torch.nn.Linear(32, 2),
                    reg=reg,
                    moment_order=2,
                    optimizer=torch.optim.Adam,
                    lr=1e-3,
                    batch_size=64,
                    max_epochs=epochs,
                    device="cpu",
                    verbose=0,
                    iterator_train__generator=torch.Generator().manual_seed(
                        5000 + seed
                    ),
                )
                labels = (
                    partial_labels if method is M3SDASemiSupervised else masked_labels
                )
                model.fit(X, labels, sample_domain=domains)
                for domain_index, domain in enumerate(domain_ids):
                    mask = test_domains == domain
                    accuracies[shift_index, seed, method_index, domain_index] = (
                        model.score(
                            X_test[mask],
                            y_test[mask],
                            sample_domain=test_domains[mask],
                            allow_source=True,
                        )
                    )
            print(f"Completed shift={shift:g}, seed={seed}", flush=True)
finally:
    torch.set_num_threads(previous_threads)

# %% Compare independent accuracy in every domain
# Error bars show population standard deviations across five seeds, not
# confidence intervals. Larger shifts do not guarantee a beta advantage.
# The label-free methods can also suffer negative transfer.

mean_accuracy = accuracies.mean(axis=1)
std_accuracy = accuracies.std(axis=1)
fig_accuracy, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
positions = np.arange(len(shifts))
width = 0.15
for domain_index, (ax, name) in enumerate(zip(axes, domain_names)):
    for method_index, (method_name, _, _, _) in enumerate(configurations):
        ax.bar(
            positions + (method_index - 2) * width,
            mean_accuracy[:, method_index, domain_index] * 100,
            width,
            yerr=std_accuracy[:, method_index, domain_index] * 100,
            capsize=2,
            label=method_name,
        )
    ax.set(title=name, xticks=positions, xticklabels=shift_names, ylim=(0, 105))
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Independent test accuracy (%)")
fig_accuracy.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
fig_accuracy.suptitle(
    "Five paired seeds; semi-supervised M3SDA receives 40 target labels"
)
fig_accuracy.tight_layout(rect=(0, 0.13, 1, 0.94))
plt.show()

for shift_index, shift in enumerate(shifts):
    for method_index, (name, _, _, _) in enumerate(configurations):
        values = mean_accuracy[shift_index, method_index]
        deviations = std_accuracy[shift_index, method_index]
        print(
            f"shift={shift:g}, {name}: "
            + " | ".join(
                f"{domain}: {value:.1%} +/- {deviation:.1%}"
                for domain, value, deviation in zip(domain_names, values, deviations)
            )
        )
