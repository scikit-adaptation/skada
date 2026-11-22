# Author: Christopher Engoang <christopherengoangperrat@gmail.com>
#
# License: BSD 3-Clause
import pytest

torch = pytest.importorskip("torch")

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from skada import make_da_pipeline
from skada.deep import M3SDA, M3SDALoss
from skada.deep._multi_source import _M3SDAModule


def _make_gaussian_domains(n_samples=16, random_state=42):
    generator = np.random.default_rng(random_state)

    def make_domain(class_zero_mean, class_one_mean):
        class_zero = generator.normal(class_zero_mean, 0.25, (n_samples, 2))
        class_one = generator.normal(class_one_mean, 0.25, (n_samples, 2))
        return (
            np.vstack([class_zero, class_one]).astype(np.float32),
            np.array([2] * n_samples + [4] * n_samples),
        )

    X_source_1, y_source_1 = make_domain([-2, 0], [-2, 2])
    X_source_2, y_source_2 = make_domain([0, -2], [2, -2])
    X_target, _ = make_domain([1, 1], [3, 3])

    X = np.vstack([X_source_1, X_source_2, X_target])
    y = np.concatenate(
        [
            y_source_1,
            y_source_2,
            np.full(X_target.shape[0], -1),
        ]
    )
    sample_domain = np.concatenate(
        [
            np.full(X_source_1.shape[0], 2),
            np.full(X_source_2.shape[0], 7),
            np.full(X_target.shape[0], -3),
        ]
    )
    return X, y, sample_domain, X_target


def _make_rotated_gaussian_domains(n_samples=200, random_state=0):
    """Draw two overlapping Gaussian classes in two sources and one target.

    Both classes undergo the same rotation and translation in each domain.
    Draw samples independently across domains; retain target labels only for
    evaluation, and mask them before fitting M3SDA.
    """
    generator = np.random.default_rng(random_state)
    means = np.array([[-2.0, 0.0], [2.0, 0.3]])
    covariances = np.array([[[1.0, 0.45], [0.45, 0.8]], [[0.9, -0.35], [-0.35, 0.7]]])
    domain_specs = [
        (1, 0.0, (0.0, 0.0)),
        (2, 35.0, (1.5, 0.8)),
        (-3, -25.0, (0.8, -1.0)),
    ]
    domain_features = []
    domain_labels = []
    domain_ids = []
    for domain, angle, translation in domain_specs:
        angle = np.deg2rad(angle)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        X = np.vstack(
            [
                generator.multivariate_normal(mean, covariance, n_samples)
                for mean, covariance in zip(means, covariances)
            ]
        )
        domain_features.append((X @ rotation.T + translation).astype(np.float32))
        domain_labels.append(np.repeat([0, 1], n_samples))
        domain_ids.append(np.full(2 * n_samples, domain))
    return (
        np.vstack(domain_features),
        np.concatenate(domain_labels),
        np.concatenate(domain_ids),
    )


def _fit_single_source_classifier(X, y):
    """Train the independent baseline with the same architecture as M3SDA."""
    torch.manual_seed(0)
    module = _M3SDAModule(input_dim=2, hidden_dim=32, n_classes=2, n_sources=1)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
    for _ in range(60):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            features = module.extract_features(batch_X)
            logits = module.source_logits(features, 0)
            loss = torch.nn.functional.cross_entropy(logits, batch_y)
            loss.backward()
            optimizer.step()
    module.eval()
    return module


@pytest.fixture(scope="module")
def rotated_gaussian_models():
    """Train independent source classifiers and M3SDA on the same draws."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            X, y, sample_domain = _make_rotated_gaussian_domains()
            X_test, y_test, domain_test = _make_rotated_gaussian_domains(
                n_samples=1000, random_state=10000
            )
            source_classifiers = []
            for domain in (1, 2):
                mask = sample_domain == domain
                classifier = _fit_single_source_classifier(X[mask], y[mask])
                source_classifiers.append(classifier)

            y_train = y.copy()
            y_train[sample_domain < 0] = -1
            estimator = M3SDA(
                input_dim=2,
                hidden_dim=32,
                max_epochs=60,
                batch_size=64,
                reg=0.1,
                random_state=0,
                device="cpu",
            ).fit(X, y_train, sample_domain=sample_domain)
            estimator.module_.eval()
            yield source_classifiers, estimator, X_test, y_test, domain_test
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("domain", [1, 2, -3], ids=["source_1", "source_2", "target"])
def test_m3sda_own_and_cross_domain_performance(
    rotated_gaussian_models, domain, record_property
):
    source_classifiers, estimator, X_test, y_test, domain_test = rotated_gaussian_models
    mask = domain_test == domain
    X, y = X_test[mask], y_test[mask]
    domain_labels = domain_test[mask]

    # Independent baselines see only their own source during training.
    with torch.no_grad():
        inputs = torch.from_numpy(X)
        for source_domain, module in zip((1, 2), source_classifiers):
            features = module.extract_features(inputs)
            predictions = module.source_logits(features, 0).argmax(1).numpy()
            accuracy = accuracy_score(y, predictions)
            record_property(f"independent_source_{source_domain}_accuracy", accuracy)
            assert predictions.shape == y.shape
            assert accuracy > 0.5
            if domain == source_domain:
                assert accuracy > 0.9

        features = estimator.module_.extract_features(inputs)
        head_probabilities = []
        for head_index, source_domain in enumerate(estimator.source_domains_):
            logits = estimator.module_.source_logits(features, head_index)
            probabilities = torch.softmax(logits, dim=1).numpy()
            head_probabilities.append(probabilities)
            predictions = estimator.classes_[probabilities.argmax(axis=1)]
            accuracy = accuracy_score(y, predictions)
            record_property(f"m3sda_head_source_{source_domain}_accuracy", accuracy)
            assert accuracy > 0.85

    # M3SDA averages probabilities, rather than selecting a head by domain.
    probabilities = estimator.predict_proba(
        X, sample_domain=domain_labels, allow_source=True
    )
    np.testing.assert_allclose(
        probabilities, np.mean(head_probabilities, axis=0), rtol=1e-6, atol=1e-7
    )
    predictions = estimator.predict(X, sample_domain=domain_labels, allow_source=True)
    accuracy = accuracy_score(y, predictions)
    record_property("m3sda_ensemble_accuracy", accuracy)
    assert accuracy > 0.85
    assert estimator.score(
        X, y, sample_domain=domain_labels, allow_source=True
    ) == pytest.approx(accuracy)


def test_m3sda_score_on_all_domains(rotated_gaussian_models, record_property):
    _, estimator, X_test, y_test, domain_test = rotated_gaussian_models
    domain_scores = [
        estimator.score(
            X_test[domain_test == domain],
            y_test[domain_test == domain],
            sample_domain=domain_test[domain_test == domain],
            allow_source=True,
        )
        for domain in (1, 2, -3)
    ]
    score = estimator.score(
        X_test, y_test, sample_domain=domain_test, allow_source=True
    )
    record_property("m3sda_all_domains_accuracy", score)
    assert score == pytest.approx(np.mean(domain_scores))
    assert np.isfinite(estimator.loss_history_).all()
    assert estimator.loss_history_[0] > estimator.loss_history_[-1]


def test_m3sda_objective_sums_source_classification_losses():
    X, y, sample_domain, _ = _make_gaussian_domains(n_samples=4)
    # One full batch per domain and lr=0 make the recorded objective directly
    # comparable with the loss computed from the initialized shared extractor.
    estimator = M3SDA(
        hidden_dim=8,
        max_epochs=1,
        batch_size=128,
        lr=0,
        reg=0.3,
        random_state=0,
        device="cpu",
    )
    estimator.fit(X, y, sample_domain=sample_domain)
    with torch.no_grad():
        features = estimator.module_.extract_features(torch.from_numpy(X))
        source_features = []
        expected_classification = torch.zeros(())
        for index, domain in enumerate(estimator.source_domains_):
            mask = sample_domain == domain
            domain_features = features[mask]
            logits = estimator.module_.source_logits(domain_features, index)
            encoded_labels = np.searchsorted(estimator.classes_, y[mask])
            expected_classification += torch.nn.functional.cross_entropy(
                logits, torch.from_numpy(encoded_labels).long()
            )
            source_features.append(domain_features)
        expected_moments = M3SDALoss(moment_order=2)(
            source_features, features[sample_domain < 0]
        )
    expected_loss = expected_classification + estimator.reg * expected_moments
    assert estimator.loss_history_[0] == pytest.approx(expected_loss.item(), rel=1e-6)


def test_m3sda_loss_is_zero_for_identical_domains():
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    loss = M3SDALoss(moment_order=2)([features, features], features)
    assert torch.isclose(loss, torch.tensor(0.0))


def test_m3sda_loss_contains_source_source_term():
    source_1 = torch.zeros((2, 1))
    source_2 = torch.ones((2, 1))
    target = torch.zeros((2, 1))

    loss = M3SDALoss(moment_order=1)([source_1, source_2], target)

    # source-target: (0 + 1) / 2; source-source: 1 * abs(0 - 1)
    assert torch.isclose(loss, torch.tensor(1.5))


def test_m3sda_loss_aligns_second_moment():
    source_1 = torch.tensor([[-1.0], [1.0]])
    source_2 = torch.tensor([[-2.0], [2.0]])
    target = torch.tensor([[-1.0], [1.0]])

    first_order = M3SDALoss(moment_order=1)([source_1, source_2], target)
    second_order = M3SDALoss(moment_order=2)([source_1, source_2], target)

    assert torch.isclose(first_order, torch.tensor(0.0))
    assert second_order > first_order


def test_m3sda_fit_predict_and_clone():
    X, y, sample_domain, X_target = _make_gaussian_domains()
    estimator = M3SDA(
        hidden_dim=8,
        max_epochs=2,
        batch_size=8,
        random_state=0,
        device="cpu",
    )

    clone(estimator)
    estimator.fit(X, y, sample_domain=sample_domain)
    probabilities = estimator.predict_proba(
        X_target, sample_domain=np.full(X_target.shape[0], -3)
    )
    predictions = estimator.predict(X_target)
    features = estimator.transform(X_target)

    assert estimator.classes_.tolist() == [2, 4]
    assert estimator.source_domains_.tolist() == [2, 7]
    assert len(estimator.module_.classifiers) == 2
    assert probabilities.shape == (X_target.shape[0], 2)
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert predictions.shape == (X_target.shape[0],)
    assert features.shape == (X_target.shape[0], 8)
    assert np.isfinite(estimator.loss_history_).all()


def test_m3sda_ignores_target_labels():
    X, y, sample_domain, X_target = _make_gaussian_domains()
    exposed_target_y = y.copy()
    exposed_target_y[sample_domain < 0] = 99
    parameters = dict(
        hidden_dim=8,
        max_epochs=1,
        batch_size=8,
        random_state=0,
        device="cpu",
    )

    masked_model = M3SDA(**parameters).fit(X, y, sample_domain=sample_domain)
    exposed_model = M3SDA(**parameters).fit(
        X, exposed_target_y, sample_domain=sample_domain
    )

    assert np.allclose(
        masked_model.predict_proba(X_target),
        exposed_model.predict_proba(X_target),
    )


def test_m3sda_in_da_pipeline():
    X, y, sample_domain, X_target = _make_gaussian_domains()
    model = M3SDA(
        hidden_dim=8,
        max_epochs=1,
        batch_size=8,
        random_state=0,
        device="cpu",
    )
    pipeline = make_da_pipeline(StandardScaler(), model)

    pipeline.fit(X, y, sample_domain=sample_domain)
    predictions = pipeline.predict(
        X_target, sample_domain=np.full(X_target.shape[0], -3)
    )

    assert predictions.shape == (X_target.shape[0],)


@pytest.mark.parametrize(
    "sample_domain, message",
    [
        (np.array([1, 1, -1, -1]), "at least two source domains"),
        (np.array([1, 2, 3, 4]), "exactly one target domain"),
    ],
)
def test_m3sda_rejects_invalid_domain_layout(sample_domain, message):
    X = np.arange(8, dtype=np.float32).reshape(4, 2)
    y = np.array([0, 1, -1, -1])
    estimator = M3SDA(max_epochs=1)

    with pytest.raises(ValueError, match=message):
        estimator.fit(X, y, sample_domain=sample_domain)
