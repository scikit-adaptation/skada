"""Synthetic multi-source datasets."""
# Author: Christopher Engoang
#
# License: BSD 3-Clause

from numbers import Real

import numpy as np
from sklearn.utils import check_random_state


def make_multi_source_gaussian(
    n_samples=100, random_state=None, *, class_means=None, shift=None
):
    """Generate two labeled Gaussian sources and one target domain.

    Parameters
    ----------
    n_samples : int, default=100
        Number of samples per class in each domain.
    random_state : int, RandomState or None, default=None
        Random state controlling independent Gaussian draws.
    class_means : array-like of shape (3, 2, 2), default=None
        Two class means per domain, ordered as Source 1, Source 2, Target.
        Each mean has two coordinates. None uses the means listed below.
    shift : float or None, default=None
        Controlled translation amplitude. When provided, both classes start
        at (-1, 0) and (1, 0), and receive domain translations (0, 0),
        (0.7, 0.95), (-0.75, -0.65) multiplied by shift. Class separation and
        covariance remain fixed. Cannot be combined with class_means.

    Returns
    -------
    X : ndarray of shape (6 * n_samples, 2)
        Features, ordered by domain and then by class.
    y : ndarray of shape (6 * n_samples,)
        True class labels, 0 and 1. Mask target labels before adaptation.
    sample_domain : ndarray of shape (6 * n_samples,)
        Source domain identifiers 1 and 2 and target identifier -1.

    Notes
    -----
    Default class means are (-2, 0), (-2, 2) in Source 1; (0, -2), (2, -2)
    in Source 2; and (1, 1), (3, 3) in the target. All classes have covariance
    0.25 times the identity. This is a toy illustration, not the DomainNet
    benchmark used in the M3SDA paper.
    """
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    generator = check_random_state(random_state)
    if shift is not None:
        if class_means is not None:
            raise ValueError("Specify either shift or class_means, not both")
        if not isinstance(shift, Real) or not np.isfinite(shift) or shift < 0:
            raise ValueError("shift must be a finite non-negative scalar")
        reference_means = np.array([[-1.0, 0.0], [1.0, 0.0]])
        translations = np.array([[0.0, 0.0], [0.7, 0.95], [-0.75, -0.65]])
        class_means = reference_means[None, :, :] + shift * translations[:, None, :]
    elif class_means is None:
        class_means = [([-2, 0], [-2, 2]), ([0, -2], [2, -2]), ([1, 1], [3, 3])]
    domain_means = np.asarray(class_means, dtype=float)
    if domain_means.shape != (3, 2, 2) or not np.isfinite(domain_means).all():
        raise ValueError("class_means must contain finite values with shape (3, 2, 2)")
    features = []
    labels = []
    domains = []
    for domain, means in zip((1, 2, -1), domain_means):
        for class_index, mean in enumerate(means):
            features.append(generator.normal(mean, 0.5, (n_samples, 2)))
            labels.append(np.full(n_samples, class_index))
            domains.append(np.full(n_samples, domain))
    return (
        np.vstack(features).astype(np.float32),
        np.concatenate(labels),
        np.concatenate(domains),
    )
