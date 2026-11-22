"""Tests for the configurable multi-source Gaussian generator."""

import numpy as np
import pytest

from skada.datasets import make_multi_source_gaussian


def test_multi_source_gaussian_class_shifts():
    default_means = np.array(
        [
            [[-2, 0], [-2, 2]],
            [[0, -2], [2, -2]],
            [[1, 1], [3, 3]],
        ]
    )
    offsets = np.arange(12).reshape(3, 2, 2) * 0.1
    X, labels, domains = make_multi_source_gaussian(n_samples=8, random_state=0)
    shifted_X, shifted_labels, shifted_domains = make_multi_source_gaussian(
        n_samples=8, random_state=0, class_means=default_means + offsets
    )
    expected_offsets = np.repeat(offsets.reshape(6, 2), 8, axis=0)
    np.testing.assert_allclose(shifted_X - X, expected_offsets, atol=1e-6)
    np.testing.assert_array_equal(shifted_labels, labels)
    np.testing.assert_array_equal(shifted_domains, domains)


@pytest.mark.parametrize("means", [np.zeros((2, 2)), np.full((3, 2, 2), np.nan)])
def test_multi_source_gaussian_rejects_invalid_means(means):
    with pytest.raises(ValueError, match="class_means"):
        make_multi_source_gaussian(class_means=means)


@pytest.mark.parametrize("shift", [0.0, 0.5, 1.0, 2.0])
def test_controlled_shift_keeps_class_geometry_and_paired_noise(shift):
    X_zero, labels, domains = make_multi_source_gaussian(12, random_state=4, shift=0)
    X_shifted, shifted_labels, shifted_domains = make_multi_source_gaussian(
        12, random_state=4, shift=shift
    )
    translations = {1: [0.0, 0.0], 2: [0.7, 0.95], -1: [-0.75, -0.65]}
    for domain, translation in translations.items():
        mask = domains == domain
        np.testing.assert_allclose(
            X_shifted[mask], X_zero[mask] + shift * np.array(translation), atol=2e-7
        )
    np.testing.assert_array_equal(labels, shifted_labels)
    np.testing.assert_array_equal(domains, shifted_domains)
