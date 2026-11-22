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
from skada.deep import (
    M3SDA,
    M3SDABeta,
    M3SDALoss,
    M3SDASemiSupervised,
    MultiDomainBatchSampler,
    MultiDomainDataLoader,
    MultiSourceCriterion,
    MultiSourceModule,
    MultiSourceNet,
)
from skada.deep.base import DeepDADataset, DomainAwareCriterion, DomainAwareNet


def _make_m3sda(input_dim=2, hidden_dim=8, random_state=0, method=M3SDA, **kwargs):
    torch.manual_seed(random_state)
    feature_extractor = torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_dim, hidden_dim),
        torch.nn.ReLU(),
    )
    return method(
        feature_extractor,
        torch.nn.Linear(hidden_dim, 2),
        optimizer=torch.optim.Adam,
        verbose=0,
        **kwargs,
    )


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
    module = torch.nn.Sequential(
        torch.nn.Sequential(
            torch.nn.Linear(2, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 32),
            torch.nn.ReLU(),
        ),
        torch.nn.Linear(32, 2),
    )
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
            logits = module(batch_X)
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
            estimator = _make_m3sda(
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
            predictions = module(inputs).argmax(1).numpy()
            accuracy = accuracy_score(y, predictions)
            record_property(f"independent_source_{source_domain}_accuracy", accuracy)
            assert predictions.shape == y.shape
            assert accuracy > 0.5
            if domain == source_domain:
                assert accuracy > 0.9

        features = estimator.module_.feature_extractor(inputs)
        head_probabilities = []
        for head_index, source_domain in enumerate(estimator.source_domains_):
            logits = estimator.module_.classifiers[head_index](features)
            probabilities = torch.softmax(logits, dim=1).numpy()
            head_probabilities.append(probabilities)
            predictions = estimator.classes_[probabilities.argmax(axis=1)]
            accuracy = accuracy_score(y, predictions)
            record_property(f"m3sda_head_source_{source_domain}_accuracy", accuracy)
            assert accuracy > 0.5
            if domain == source_domain:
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
    assert np.isfinite(estimator.history[:, "train_loss"]).all()
    assert (
        estimator.history[:, "train_loss"][0] > estimator.history[:, "train_loss"][-1]
    )


def test_m3sda_objective_sums_source_classification_losses():
    X, y, sample_domain, _ = _make_gaussian_domains(n_samples=4)
    # One full batch per domain and lr=0 make the recorded objective directly
    # comparable with the loss computed from the initialized shared extractor.
    estimator = _make_m3sda(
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
        features = estimator.module_.feature_extractor(torch.from_numpy(X))
        source_features = []
        expected_classification = torch.zeros(())
        for index, domain in enumerate(estimator.source_domains_):
            mask = sample_domain == domain
            domain_features = features[mask]
            logits = estimator.module_.classifiers[index](domain_features)
            encoded_labels = np.searchsorted(estimator.classes_, y[mask])
            expected_classification += torch.nn.functional.cross_entropy(
                logits, torch.from_numpy(encoded_labels).long()
            )
            source_features.append(domain_features)
        expected_moments = M3SDALoss(moment_order=2)(
            source_features, features[sample_domain < 0]
        )
    expected_loss = (
        expected_classification + estimator.criterion__reg * expected_moments
    )
    assert estimator.history[:, "train_loss"][0] == pytest.approx(
        expected_loss.item(), rel=1e-6
    )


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
    estimator = _make_m3sda(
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
    features = estimator.predict_features(X_target)

    assert estimator.classes_.tolist() == [2, 4]
    assert estimator.source_domains_.tolist() == [2, 7]
    assert len(estimator.module_.classifiers) == 2
    assert probabilities.shape == (X_target.shape[0], 2)
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert predictions.shape == (X_target.shape[0],)
    assert features.shape == (X_target.shape[0], 8)
    assert np.isfinite(estimator.history[:, "train_loss"]).all()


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

    masked_model = _make_m3sda(**parameters).fit(X, y, sample_domain=sample_domain)
    exposed_model = _make_m3sda(**parameters).fit(
        X, exposed_target_y, sample_domain=sample_domain
    )

    assert np.allclose(
        masked_model.predict_proba(X_target),
        exposed_model.predict_proba(X_target),
    )


def test_m3sda_in_da_pipeline():
    X, y, sample_domain, X_target = _make_gaussian_domains()
    model = _make_m3sda(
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
    estimator = _make_m3sda(max_epochs=1)

    with pytest.raises(ValueError, match=message):
        estimator.fit(X, y, sample_domain=sample_domain)


@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_multi_domain_batches_cover_unequal_domains(batch_size):
    domains = np.repeat([0, 7, -3], [3, 11, 5])
    dataset = DeepDADataset(
        np.arange(len(domains), dtype=np.float32)[:, None],
        np.zeros(len(domains), dtype=np.int64),
        sample_domain=domains,
    )
    sampler = MultiDomainBatchSampler(dataset, batch_size, shuffle=False)
    batches = list(sampler)
    assert len(batches) == int(np.ceil(11 / batch_size))
    for batch in batches:
        assert len(batch) == 3 * batch_size
        np.testing.assert_array_equal(
            np.unique(domains[batch], return_counts=True)[1], [batch_size] * 3
        )
    assert set(np.concatenate(batches)) == set(range(len(dataset)))


def test_multi_domain_sampler_seed_and_subset():
    from torch.utils.data import Subset

    X, y, domains, _ = _make_gaussian_domains()
    dataset = DeepDADataset(X, y, sample_domain=domains)
    subset = Subset(dataset, list(range(0, len(dataset), 2)))

    def draw(seed):
        sampler = MultiDomainBatchSampler(
            subset, 5, generator=torch.Generator().manual_seed(seed)
        )
        return list(sampler)

    assert draw(4) == draw(4)
    assert draw(4) != draw(5)
    loader = MultiDomainDataLoader(subset, batch_size=5, shuffle=False)
    data, _ = next(iter(loader))
    assert data["X"].shape == (15, 2)


class _DomainRecordingLoss(torch.nn.Module):
    def forward(
        self, features_s, features_t, sample_domain_s, sample_domain_t, **kwargs
    ):
        self.source_domains = sample_domain_s.clone()
        self.target_domains = sample_domain_t.clone()
        return features_s.sum() * 0 + features_t.sum() * 0


class _LegacyAdaptationLoss(torch.nn.Module):
    # Deliberately omit **kwargs to verify the old criterion call stays valid.
    def forward(
        self,
        y_s,
        y_pred_s,
        y_pred_t,
        domain_pred_s,
        domain_pred_t,
        features_s,
        features_t,
        sample_idx_s,
        sample_idx_t,
    ):
        return features_s.sum() * 0


@pytest.mark.parametrize("pass_domains", [False, True])
def test_domain_aware_criterion_optional_domain_metadata(pass_domains):
    adaptation = _DomainRecordingLoss() if pass_domains else _LegacyAdaptationLoss()
    criterion = DomainAwareCriterion(
        torch.nn.CrossEntropyLoss(), adaptation, pass_sample_domain=pass_domains
    )
    domains = torch.tensor([0, 7, -3])
    logits = torch.randn(3, 2, requires_grad=True)
    features = torch.randn(3, 4, requires_grad=True)
    packet = logits, None, features, domains, None
    loss = criterion(packet, torch.tensor([0, 1, -1]))
    loss.backward()
    if pass_domains:
        torch.testing.assert_close(adaptation.source_domains, domains[:2])
        torch.testing.assert_close(adaptation.target_domains, domains[2:])
    assert features.grad is not None


def test_multi_source_criterion_routes_heads_and_weights():
    # Sources have different sizes; zero-weight samples must contribute no CE.
    domains = torch.tensor([7, 0, -3, 7, 0, 7])
    labels = torch.tensor([1, 0, 99, 0, 1, 1])
    logits = torch.randn(6, 2, 2, requires_grad=True)
    features = torch.randn(6, 3, requires_grad=True)
    weights = torch.tensor([1.0, 0.0, 100.0, 2.0, 1.0, 0.0])
    adaptation = _DomainRecordingLoss()
    criterion = MultiSourceCriterion(
        torch.nn.CrossEntropyLoss(reduction="none"), adaptation
    )
    criterion.source_domains = (0, 7)
    loss = criterion((logits, None, features, domains, None), labels, weights)
    expected = torch.nn.functional.cross_entropy(logits[4, 0][None], labels[4:5])
    expected += (
        torch.nn.functional.cross_entropy(logits[0, 1][None], labels[0:1])
        + 2 * torch.nn.functional.cross_entropy(logits[3, 1][None], labels[3:4])
    ) / 3
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.count_nonzero(logits.grad[domains < 0]) == 0
    assert torch.count_nonzero(logits.grad[[1, 5]]) == 0
    assert torch.count_nonzero(logits.grad[domains == 7, 0]) == 0
    assert torch.count_nonzero(logits.grad[domains == 0, 1]) == 0
    torch.testing.assert_close(adaptation.source_domains, domains[domains >= 0])


def test_multi_source_module_shared_features_and_independent_heads():
    module = MultiSourceModule(
        torch.nn.Linear(2, 5), torch.nn.Linear(5, 3), source_domains=(0, 7, 12)
    )
    X = torch.randn(8, 2)
    module.train()
    logits, _, features, _, _ = module(X, sample_domain=torch.zeros(8))
    assert logits.shape == (8, 3, 3)
    assert features.shape == (8, 5)
    assert len({head.weight.data_ptr() for head in module.classifiers}) == 3
    with torch.no_grad():
        module.classifiers[1].bias.add_(2 * torch.arange(3))
    module.eval()
    expected = torch.stack(
        [head(module.feature_extractor(X)).softmax(-1) for head in module.classifiers]
    ).mean(0)
    torch.testing.assert_close(module(X).softmax(-1), expected)


@pytest.mark.parametrize("input_format", ["array", "tensor", "dict", "dataset"])
def test_multi_source_api_input_formats_and_dataset_immutability(input_format):
    X, y, domains, X_target = _make_gaussian_domains(n_samples=4)
    original_y = y.copy()
    estimator = _make_m3sda(max_epochs=1, batch_size=3)
    if input_format == "array":
        estimator.fit(X, y, sample_domain=domains)
    elif input_format == "tensor":
        estimator.fit(
            torch.from_numpy(X),
            torch.from_numpy(y),
            sample_domain=torch.from_numpy(domains),
        )
    elif input_format == "dict":
        estimator.fit({"X": X, "sample_domain": domains}, y)
    else:
        dataset = DeepDADataset(X, y, sample_domain=domains)
        estimator.fit(dataset, None)
        np.testing.assert_array_equal(dataset.y.numpy(), original_y)
    assert isinstance(estimator, DomainAwareNet)
    assert isinstance(estimator, MultiSourceNet)
    assert isinstance(estimator.criterion_, MultiSourceCriterion)
    assert estimator.module_.source_domains == (2, 7)
    assert estimator.classes_.tolist() == [2, 4]
    assert set(estimator.predict(X_target)).issubset({2, 4})
    assert estimator.predict_features(X_target).shape == (len(X_target), 8)
    np.testing.assert_array_equal(y, original_y)


@pytest.mark.parametrize("method", [M3SDA, M3SDABeta, M3SDASemiSupervised])
def test_m3sda_configurable_convolution_optimizer_callbacks_and_clone(method):
    from skorch.callbacks import Callback

    class BatchCounter(Callback):
        def initialize(self):
            self.batches = 0
            return self

        def on_batch_end(self, net, batch, training, **kwargs):
            if training:
                self.batches += 1

    torch.manual_seed(1)
    X = torch.randn(36, 1, 6).numpy()
    domains = np.repeat([0, 7, 12, -3], 9)
    y = np.tile([2, 4, 8], 12)
    y[domains < 0] = -1
    extractor = torch.nn.Sequential(
        torch.nn.Conv1d(1, 4, kernel_size=3), torch.nn.ReLU(), torch.nn.Flatten()
    )
    estimator = method(
        extractor,
        torch.nn.Linear(16, 3),
        max_epochs=2,
        batch_size=4,
        optimizer=torch.optim.SGD,
        optimizer__momentum=0.8,
        callbacks=[("counter", BatchCounter())],
        verbose=0,
    )
    estimator = clone(estimator)
    estimator.set_params(lr=0.002, module__classifier=torch.nn.Linear(16, 3))
    estimator.fit(X, y, sample_domain=domains)
    assert isinstance(estimator.optimizer_, torch.optim.SGD)
    assert (
        len(estimator.module_.classifiers) == 3 * estimator.module_.n_heads_per_source
    )
    assert estimator.classes_.tolist() == [2, 4, 8]
    assert dict(estimator.callbacks_)["counter"].batches == 6
    assert estimator.predict_proba(X[domains < 0]).shape == (9, 3)
    assert estimator.predict_features(X[domains < 0]).shape == (9, 16)
    # Training must not mutate the user-provided feature extractor.
    for supplied, fitted in zip(
        extractor.parameters(), estimator.module_.feature_extractor.parameters()
    ):
        assert supplied.data_ptr() != fitted.data_ptr()


def test_m3sda_warm_start_and_partial_fit():
    X, y, domains, _ = _make_gaussian_domains(n_samples=4)
    estimator = _make_m3sda(max_epochs=1, batch_size=4, warm_start=True)
    estimator.fit(X, y, sample_domain=domains)
    module = estimator.module_
    estimator.fit(X, y, sample_domain=domains)
    estimator.partial_fit(X, y, sample_domain=domains, classes=[2, 4])
    assert estimator.module_ is module
    assert len(estimator.history) == 3
    changed_domains = domains.copy()
    changed_domains[changed_domains == 7] = 8
    with pytest.raises(ValueError, match="unchanged domains"):
        estimator.partial_fit(X, y, sample_domain=changed_domains)


def test_m3sda_regroups_moments_by_source_identity():
    features = torch.tensor([[0.0], [2.0], [0.0], [2.0]], requires_grad=True)
    target = torch.ones(3, 1, requires_grad=True)
    separated = torch.tensor([0, 7, 0, 7])
    mixed = torch.tensor([0, 0, 7, 7])
    criterion = M3SDALoss(moment_order=2)
    separated_loss = criterion(features, target, sample_domain_s=separated)
    mixed_loss = criterion(features, target, sample_domain_s=mixed)
    assert separated_loss > mixed_loss
    separated_loss.backward()
    assert features.grad is not None
    assert target.grad is not None


def test_m3sda_weighted_training_and_target_only_scoring():
    X, y, domains, _ = _make_gaussian_domains(n_samples=4)
    weights = np.linspace(0, 2, len(X)).astype(np.float32)
    estimator = _make_m3sda(max_epochs=1, batch_size=3)
    estimator.fit(X, y, sample_domain=domains, sample_weight=weights)
    assert np.isfinite(estimator.history[-1, "train_loss"])
    # Filtering mixed input must also filter the labels and weights.
    truth = y.copy()
    truth[domains < 0] = [2, 4] * 4
    mask = domains < 0
    predictions = estimator.predict(X, sample_domain=domains)
    expected = accuracy_score(truth[mask], predictions, sample_weight=weights[mask])
    assert (
        estimator.score(X, truth, sample_domain=domains, sample_weight=weights)
        == expected
    )
    assert estimator.score(X[mask], truth[mask]) == accuracy_score(
        truth[mask], predictions
    )


@pytest.mark.parametrize(
    "parameter, value, message",
    [
        ("sample_domain", np.array([0, 2, -1, -2]), "exactly one target"),
        ("sample_domain", np.array([0.0, 2.5, -1.0, -1.0]), "integer identifiers"),
        ("y", np.array([-1, 4, -1, -1]), "Every source observation"),
        ("sample_weight", np.array([1.0, -1.0, 1.0, 1.0]), "non-negative"),
    ],
)
def test_multi_source_api_rejects_invalid_metadata(parameter, value, message):
    arguments = dict(
        X=np.ones((4, 2), dtype=np.float32),
        y=np.array([2, 4, -1, -1]),
        sample_domain=np.array([0, 7, -1, -1]),
    )
    arguments[parameter] = value
    with pytest.raises(ValueError, match=message):
        _make_m3sda(max_epochs=1).fit(**arguments)


def test_semi_supervised_m3sda_matches_baseline_without_target_labels():
    X, y, domains, target = _make_gaussian_domains(n_samples=6)
    baseline = _make_m3sda(max_epochs=2, batch_size=5).fit(X, y, sample_domain=domains)
    semi = _make_m3sda(method=M3SDASemiSupervised, max_epochs=2, batch_size=5)
    semi.fit(X, y, sample_domain=domains)
    np.testing.assert_allclose(
        baseline.predict_proba(target), semi.predict_proba(target)
    )
    np.testing.assert_allclose(
        baseline.history[:, "train_loss"], semi.history[:, "train_loss"]
    )


def test_semi_supervised_target_term_uses_only_known_labels_and_all_heads():
    criterion = MultiSourceCriterion(
        torch.nn.CrossEntropyLoss(reduction="none"), M3SDALoss(), target_weight=0.7
    )
    criterion.source_domains = (0, 7)
    logits = torch.randn(6, 2, 2, requires_grad=True)
    domains = torch.tensor([0, 0, 7, -3, -3, -3])
    labels = torch.tensor([0, 1, 1, -1, 1, 0])
    weights = torch.tensor([1.0, 1.0, 1.0, 100.0, 1.0, 3.0])
    actual = criterion.target_classification_loss(logits, labels, domains, weights)
    expected = torch.stack(
        [
            (
                torch.nn.functional.cross_entropy(head, labels[4:], reduction="none")
                * weights[4:]
            ).sum()
            / weights[4:].sum()
            for head in logits[4:].unbind(1)
        ]
    ).mean()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.count_nonzero(logits.grad[:4]) == 0
    assert torch.count_nonzero(logits.grad[4:, 0]) > 0
    assert torch.count_nonzero(logits.grad[4:, 1]) > 0


def test_semi_supervised_fit_validates_labels_and_preserves_dataset():
    X, y, domains, _ = _make_gaussian_domains(n_samples=4)
    target_indices = np.flatnonzero(domains < 0)
    y[target_indices[:2]] = [2, 4]
    dataset = DeepDADataset(X, y, sample_domain=domains)
    model = _make_m3sda(method=M3SDASemiSupervised, max_epochs=1, batch_size=4)
    encoded = model._prepare_training_data(dataset, None, None, None, reset=True)
    np.testing.assert_array_equal(
        encoded.y.numpy()[target_indices], [0, 1, -1, -1, -1, -1, -1, -1]
    )
    np.testing.assert_array_equal(dataset.y.numpy(), y)
    model.fit(dataset, None)
    y[target_indices[0]] = 99
    with pytest.raises(ValueError, match="source classes"):
        model.fit(X, y, sample_domain=domains)


def test_semi_supervised_labels_change_training_and_zero_weight_disables_term():
    X, y, domains, target = _make_gaussian_domains(n_samples=6)
    annotated = y.copy()
    annotated[np.flatnonzero(domains < 0)[:4]] = [2, 4, 2, 4]
    baseline = _make_m3sda(max_epochs=2, batch_size=5).fit(X, y, sample_domain=domains)
    disabled = _make_m3sda(
        method=M3SDASemiSupervised, target_weight=0, max_epochs=2, batch_size=5
    )
    disabled.fit(X, annotated, sample_domain=domains)
    supervised = _make_m3sda(method=M3SDASemiSupervised, max_epochs=2, batch_size=5)
    supervised.fit(X, annotated, sample_domain=domains)
    np.testing.assert_allclose(
        baseline.predict_proba(target), disabled.predict_proba(target)
    )
    assert not np.allclose(
        baseline.predict_proba(target), supervised.predict_proba(target)
    )


def test_beta_discrepancy_normalization_and_zero_for_equal_heads():
    from skada.deep._multi_source_beta import classifier_discrepancy

    probabilities = torch.tensor([[[0.8, 0.2], [0.3, 0.7], [0.1, 0.9], [0.5, 0.5]]])
    discrepancy = classifier_discrepancy(probabilities.log())
    torch.testing.assert_close(discrepancy, torch.tensor(1.8))
    equal = probabilities[:, [0, 0, 2, 2]].log()
    torch.testing.assert_close(classifier_discrepancy(equal), torch.tensor(0.0))


def test_beta_phases_freeze_parameters_and_running_statistics():
    from skada.deep._multi_source_beta import M3SDABetaNet

    class RecordingBeta(M3SDABetaNet):
        def _optimization_step(self, loss, batch, phase):
            groups = [self.module_.feature_extractor, self.module_.classifiers]
            before = [
                {
                    name: value.detach().clone()
                    for name, value in group.state_dict().items()
                }
                for group in groups
            ]
            # Compare with the end of the previous phase, so forward-time
            # running-statistic updates are checked as well as optimizer steps.
            before = getattr(self, "previous_phase_state", before)
            super()._optimization_step(loss, batch, phase)
            self.phase_changes.append(
                (
                    phase,
                    [
                        any(
                            not torch.equal(before_group[name], value)
                            for name, value in group.state_dict().items()
                        )
                        for before_group, group in zip(before, groups)
                    ],
                )
            )
            self.previous_phase_state = [
                {
                    name: value.detach().clone()
                    for name, value in group.state_dict().items()
                }
                for group in groups
            ]

    X, y, domains, _ = _make_gaussian_domains(n_samples=4)
    torch.manual_seed(3)
    extractor = torch.nn.Sequential(
        torch.nn.Linear(2, 6), torch.nn.BatchNorm1d(6), torch.nn.ReLU()
    )
    classifier = torch.nn.Sequential(torch.nn.Linear(6, 2), torch.nn.BatchNorm1d(2))
    template = M3SDABeta(extractor, classifier, batch_size=16, max_epochs=1, verbose=0)
    model = RecordingBeta(**template.get_params(deep=False))
    model.phase_changes = []
    model.fit(X, y, sample_domain=domains)
    assert model.phase_changes == [
        ("joint", [True, True]),
        ("classifiers", [False, True]),
        ("features", [True, False]),
    ]
    assert all(parameter.requires_grad for parameter in model.module_.parameters())


def test_beta_target_labels_ignored_pairs_independent_and_optimizer_configurable():
    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    exposed = y.copy()
    exposed[domains < 0] = 99
    models = []
    for labels in (y, exposed):
        torch.manual_seed(0)
        model = M3SDABeta(
            torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.ReLU()),
            torch.nn.Linear(8, 2),
            max_epochs=1,
            batch_size=4,
            optimizer=torch.optim.SGD,
            optimizer__momentum=0.5,
            verbose=0,
        )
        model = clone(model)
        model.fit(X, labels, sample_domain=domains)
        models.append(model)
    np.testing.assert_allclose(
        models[0].predict_proba(target), models[1].predict_proba(target)
    )
    model = models[0]
    assert model.module_.n_heads_per_source == 2
    assert len(model.module_.classifiers) == 4
    assert isinstance(model.optimizer_, torch.optim.SGD)
    assert not torch.equal(
        model.module_.classifiers[0].weight, model.module_.classifiers[1].weight
    )
    assert all(
        np.isfinite(batch["discrepancy_min"]) for batch in model.history[-1, "batches"]
    )
    assert model.predict_features(target).shape == (len(target), 8)


def test_beta_pair_loss_has_the_same_source_scale_as_classic_m3sda():
    torch.manual_seed(0)
    criterion = MultiSourceCriterion(
        torch.nn.CrossEntropyLoss(reduction="none"), M3SDALoss()
    )
    criterion.source_domains = (2, 7)
    logits = torch.randn(5, 4, 3)
    domains = torch.tensor([7, 2, -1, 7, 2])
    labels = torch.tensor([2, 0, -1, 1, 2])
    expected = torch.zeros(())
    for source_index, domain in enumerate((2, 7)):
        mask = domains == domain
        expected += (
            sum(
                torch.nn.functional.cross_entropy(
                    logits[mask, 2 * source_index + head], labels[mask]
                )
                for head in (0, 1)
            )
            / 2
        )
    torch.testing.assert_close(
        criterion.classification_loss(logits, labels, domains), expected
    )


def test_beta_freezing_restores_user_parameter_flags_and_module_modes():
    from skada.deep._multi_source_beta import _frozen

    module = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.BatchNorm1d(4))
    module[0].bias.requires_grad_(False)
    module.train()
    module[1].eval()
    flags = [parameter.requires_grad for parameter in module.parameters()]
    modes = [child.training for child in module.modules()]
    with pytest.raises(RuntimeError, match="restore"):
        with _frozen(module):
            assert not any(parameter.requires_grad for parameter in module.parameters())
            assert not any(child.training for child in module.modules())
            raise RuntimeError("restore")
    assert [parameter.requires_grad for parameter in module.parameters()] == flags
    assert [child.training for child in module.modules()] == modes


class _ResidualNetwork(torch.nn.Module):
    """An ordinary full network with arbitrary names and a nonsequential graph."""

    def __init__(self, channels=4):
        super().__init__()
        self.signal = torch.nn.Conv1d(1, channels, 1)
        self.bypass = torch.nn.Conv1d(1, channels, 1)
        self.activation = torch.nn.Tanh()
        self.readout = torch.nn.Linear(channels, 2)

    def forward(self, X):
        features = self.activation(self.signal(X) + self.bypass(X))
        return self.readout(features.mean(-1))


class _ParameterHead(torch.nn.Module):
    """A valid head with custom constructor initialization and no reset method."""

    def __init__(self, n_features=4):
        super().__init__()
        self.weights = torch.nn.Parameter(torch.randn(n_features, 2) * 0.1)

    def forward(self, features):
        return features @ self.weights


@pytest.mark.parametrize("method", [M3SDA, M3SDABeta, M3SDASemiSupervised])
def test_native_spatial_features_are_preserved_for_classifier(method):
    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    X, target = X[:, None, :], target[:, None, :]
    extractor = torch.nn.Conv1d(1, 4, kernel_size=1)
    classifier = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten(), torch.nn.Linear(4, 2)
    )
    model = method(extractor, classifier, max_epochs=1, batch_size=4, verbose=0)
    model.fit(X, y, sample_domain=domains)
    assert model.predict_features(target).shape == (len(target), 8)
    assert model.predict_proba(target).shape == (len(target), 2)
    with torch.no_grad():
        spatial = model.module_.feature_extractor(torch.from_numpy(target))
        assert spatial.shape == (len(target), 4, 2)
        expected = torch.stack(
            [head(spatial).softmax(-1) for head in model.module_.classifiers]
        ).mean(0)
    np.testing.assert_allclose(model.predict_proba(target), expected.numpy(), rtol=1e-6)


@pytest.mark.parametrize("method", [M3SDA, M3SDABeta, M3SDASemiSupervised])
@pytest.mark.parametrize("as_class", [False, True])
def test_full_residual_network_with_named_classifier_and_alignment_layer(
    method, as_class
):
    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    network = _ResidualNetwork if as_class else _ResidualNetwork(channels=5)
    options = {"module__channels": 5} if as_class else {}
    model = method(
        network,
        classifier_name="readout",
        layer_name="activation",
        max_epochs=1,
        batch_size=4,
        verbose=0,
        **options,
    )
    model = clone(model)
    model.fit(X[:, None, :], y, sample_domain=domains)
    features = model.predict_features(target[:, None, :])
    assert features.shape == (len(target), 10)
    assert model.predict_proba(target[:, None, :]).shape == (len(target), 2)
    assert model.module_.classifiers[0].in_features == 5
    shared = model.module_.feature_extractor.network
    assert shared.signal.weight.grad is not None
    assert shared.bypass.weight.grad is not None
    assert not shared.activation._forward_hooks
    if not as_class:
        # The supplied network keeps its original classifier and remains usable.
        assert isinstance(network.readout, torch.nn.Linear)
        assert network(torch.from_numpy(target[:, None, :])).shape == (len(target), 2)


@pytest.mark.parametrize("method", [M3SDA, M3SDABeta, M3SDASemiSupervised])
def test_module_and_classifier_classes_use_skorch_constructor_parameters(method):
    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    model = method(
        torch.nn.Linear,
        torch.nn.Linear,
        module__in_features=2,
        module__out_features=5,
        module__classifier__in_features=5,
        module__classifier__out_features=2,
        max_epochs=1,
        batch_size=4,
        verbose=0,
    )
    model = clone(model)
    model.set_params(module__out_features=6, module__classifier__in_features=6)
    model.fit(X, y, sample_domain=domains)
    assert model.predict_features(target).shape == (len(target), 6)
    assert model.predict_proba(target).shape == (len(target), 2)


@pytest.mark.parametrize("method", [M3SDA, M3SDABeta, M3SDASemiSupervised])
def test_heterogeneous_source_classifiers_and_explicit_domain_mapping(method):
    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    heads = {
        7: torch.nn.Sequential(
            torch.nn.Linear(4, 6), torch.nn.Tanh(), torch.nn.Linear(6, 2)
        ),
        2: torch.nn.Linear(4, 2),
    }
    model = method(torch.nn.Linear(2, 4), heads, max_epochs=1, batch_size=4, verbose=0)
    model.fit(X, y, sample_domain=domains)
    stride = model.module_.n_heads_per_source
    assert isinstance(model.module_.classifiers[0], torch.nn.Linear)
    assert isinstance(model.module_.classifiers[stride], torch.nn.Sequential)
    assert model.predict_proba(target).shape == (len(target), 2)


def test_custom_beta_head_factory_needs_no_reset_parameters():
    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    model = M3SDABeta(
        torch.nn.Linear(2, 4),
        _ParameterHead,
        max_epochs=1,
        batch_size=4,
        verbose=0,
    ).fit(X, y, sample_domain=domains)
    assert not hasattr(model.module_.classifiers[0], "reset_parameters")
    assert not torch.equal(
        model.module_.classifiers[0].weights, model.module_.classifiers[1].weights
    )
    assert model.predict_proba(target).shape == (len(target), 2)


def test_alignment_selector_supports_structured_native_features():
    class DictionaryExtractor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(2, 4)

        def forward(self, X):
            return {"embedding": self.projection(X), "input": X}

    class DictionaryHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prediction = torch.nn.Linear(4, 2)

        def forward(self, features):
            return self.prediction(features["embedding"])

    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    model = M3SDA(
        DictionaryExtractor,
        DictionaryHead,
        feature_transform=lambda features: features["embedding"],
        max_epochs=1,
        batch_size=4,
        verbose=0,
    ).fit(X, y, sample_domain=domains)
    assert model.predict_features(target).shape == (len(target), 4)
    assert model.predict_proba(target).shape == (len(target), 2)


@pytest.mark.parametrize("method", [M3SDA, M3SDABeta, M3SDASemiSupervised])
def test_initialize_and_restore_weights_before_fit(method):
    from io import BytesIO

    X, y, domains, target = _make_gaussian_domains(n_samples=4)

    def build():
        return method(
            torch.nn.Linear(2, 4),
            torch.nn.Linear(4, 2),
            classes=[2, 4],
            module__source_domains=(2, 7),
            max_epochs=1,
            batch_size=4,
            verbose=0,
        )

    model = build().fit(X, y, sample_domain=domains)
    buffer = BytesIO()
    model.save_params(f_params=buffer)
    restored = build().initialize()
    buffer.seek(0)
    restored.load_params(f_params=buffer)
    np.testing.assert_allclose(
        model.predict_proba(target), restored.predict_proba(target)
    )
    restored.partial_fit(X, y, sample_domain=domains)
    assert restored.target_domain_ == -3


@pytest.mark.parametrize("method", [M3SDA, M3SDABeta, M3SDASemiSupervised])
def test_source_heads_can_use_inplace_layers_without_mutating_shared_features(method):
    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    classifier = torch.nn.Sequential(torch.nn.ReLU(inplace=True), torch.nn.Linear(4, 2))
    model = method(
        torch.nn.Linear(2, 4), classifier, max_epochs=1, batch_size=4, verbose=0
    )
    model.fit(X, y, sample_domain=domains)
    assert np.isfinite(model.history[-1, "train_loss"])
    assert model.predict_proba(target).shape == (len(target), 2)


def test_full_network_preserves_keyword_classifier_inputs():
    class KeywordHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output = torch.nn.Linear(4, 2)

        def forward(self, *, values):
            return self.output(values)

    class KeywordNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = torch.nn.Linear(2, 4)
            self.decision = KeywordHead()

        def forward(self, X):
            return self.decision(values=self.encode(X))

    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    model = M3SDA(
        KeywordNetwork,
        classifier_name="decision",
        max_epochs=1,
        batch_size=4,
        verbose=0,
    ).fit(X, y, sample_domain=domains)
    assert model.predict_features(target).shape == (len(target), 4)
    assert model.predict_proba(target).shape == (len(target), 2)


def test_explicit_class_order_is_preserved_for_pretrained_networks():
    X, y, domains, target = _make_gaussian_domains(n_samples=4)
    model = M3SDA(
        torch.nn.Linear(2, 4),
        torch.nn.Linear(4, 2),
        classes=[4, 2],
        module__source_domains=(2, 7),
        max_epochs=1,
        batch_size=4,
        verbose=0,
    ).initialize()
    encoded = model._prepare_training_data(X, y, domains, None, reset=False)
    assert torch.all(encoded.y[torch.from_numpy(y == 4)] == 0)
    assert torch.all(encoded.y[torch.from_numpy(y == 2)] == 1)
    model.partial_fit(X, y, sample_domain=domains)
    assert model.classes_.tolist() == [4, 2]
    probabilities = model.predict_proba(target)
    np.testing.assert_array_equal(
        model.predict(target), model.classes_[probabilities.argmax(1)]
    )
