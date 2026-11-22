"""Reusable building blocks for multi-source deep adaptation."""
# Author: Christopher Engoang
#
# License: BSD 3-Clause

from collections.abc import Mapping
from copy import copy
from math import ceil, log
from numbers import Integral

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.utils.multiclass import check_classification_targets
from skorch.utils import to_numpy, to_tensor
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from ._multi_source_network import (
    _alignment_tensor,
    _clone_head_inputs,
    _construct_network,
    _NetworkFeatures,
)
from .base import DomainAwareCriterion, DomainAwareNet


class MultiDomainBatchSampler(Sampler):
    """Draw the same number of samples from every individual domain.

    Parameters
    ----------
    dataset : DeepDADataset or torch.utils.data.Subset
        Dataset whose samples contain a ``sample_domain`` entry.
    batch_size : int
        Number of samples per domain, rather than total batch size.
    shuffle : bool, default=True
        Shuffle each domain independently, including when it is exhausted.
    generator : torch.Generator or None, default=None
        Random generator used for shuffling.

    Notes
    -----
    An epoch has ``ceil(largest_domain_size / batch_size)`` batches. Smaller
    domains are cycled, and the last batch is filled by cycling as well. Every
    batch therefore contains exactly ``batch_size * n_domains`` samples, even
    when a domain has fewer than ``batch_size`` observations. With shuffling
    disabled, observations are visited in their original within-domain order.
    """

    def __init__(self, dataset, batch_size, shuffle=True, generator=None):
        if not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer per domain")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator
        indices = {}
        for index in range(len(dataset)):
            data, _ = dataset[index]
            domain = int(data["sample_domain"])
            indices.setdefault(domain, []).append(index)
        if not indices:
            raise ValueError("Cannot sample an empty dataset")
        self.domain_indices = [indices[domain] for domain in sorted(indices)]
        self.n_batches = ceil(max(map(len, self.domain_indices)) / batch_size)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        orders = [[] for _ in self.domain_indices]
        positions = [0] * len(orders)
        for _ in range(len(self)):
            batch = []
            for domain_index, indices in enumerate(self.domain_indices):
                for _ in range(self.batch_size):
                    if positions[domain_index] == len(orders[domain_index]):
                        if self.shuffle:
                            permutation = torch.randperm(
                                len(indices), generator=self.generator
                            ).tolist()
                            orders[domain_index] = [indices[i] for i in permutation]
                        else:
                            orders[domain_index] = indices
                        positions[domain_index] = 0
                    batch.append(orders[domain_index][positions[domain_index]])
                    positions[domain_index] += 1
            yield batch


class MultiDomainDataLoader(DataLoader):
    """Load balanced batches using :class:`MultiDomainBatchSampler`.

    Parameters
    ----------
    dataset : DeepDADataset or torch.utils.data.Subset
        Training dataset.
    batch_size : int, default=64
        Number of samples per domain. The total batch size is multiplied by
        the number of domains, including target domains.
    shuffle : bool, default=True
        Shuffle observations independently within every domain.
    generator : torch.Generator or None, default=None
        Random generator used by both the sampler and the loader.
    **kwargs : dict
        Other PyTorch DataLoader options. Custom samplers and ``drop_last=True``
        are incompatible with complete balanced domain batches.
    """

    def __init__(self, dataset, batch_size=64, shuffle=True, generator=None, **kwargs):
        if kwargs.pop("sampler", None) is not None:
            raise ValueError("MultiDomainDataLoader defines its own sampler")
        if kwargs.pop("batch_sampler", None) is not None:
            raise ValueError("MultiDomainDataLoader defines its own batch sampler")
        if kwargs.pop("drop_last", False):
            raise ValueError("Balanced domain batches require drop_last=False")
        batch_sampler = MultiDomainBatchSampler(dataset, batch_size, shuffle, generator)
        super().__init__(
            dataset, batch_sampler=batch_sampler, generator=generator, **kwargs
        )


class MultiSourceModule(nn.Module):
    """Adapt configurable networks to a shared extractor and source heads.

    Parameters
    ----------
    feature_extractor : torch.nn.Module instance, class, or callable
        Shared extractor or a complete network with classifier_name provided.
    classifier : module specification, mapping, sequence, or None, default=None
        Head prototype, source-identifier mapping, or sequence in source order.
        None selects the named head in the complete network. Heads receive
        native features; their architectures need not match across sources.
    source_domains : tuple of int, default=()
        Source identifiers in head order, inferred by MultiSourceNet.
    classifier2 : module specification, mapping, sequence, or None, default=None
        Optional second head per source for M3SDA-beta.
    layer_name : str or None, default=None
        Alignment layer in a complete network, before classifier_name.
    classifier_name : str or None, default=None
        Explicit classification boundary in a complete network. Its first call
        supplies head inputs; downstream network operations are not executed.
    feature_transform : callable or None, default=None
        Select/transform alignment features, without changing native head inputs.
    n_heads_per_source : int, default=1
        One for baseline M3SDA, two for M3SDA-beta.
    **kwargs : dict
        Constructor arguments for the extractor/full network. Prefix classifier
        arguments with classifier__, and second-head arguments with classifier2__.

    Notes
    -----
    All instantiated networks and heads are independently owned copies.
    Moment features flatten all non-sample axes. Native spatial or structured
    features remain available to the heads. Training returns the standard
    five-item packet, with predictions of shape (samples, heads, classes).
    Evaluation returns log mean probabilities; softmax recovers probabilities.
    No classifier names, layer types, input dimensions or hidden sizes are guessed.
    """

    def __init__(
        self,
        feature_extractor,
        classifier=None,
        source_domains=(),
        classifier2=None,
        layer_name=None,
        classifier_name=None,
        feature_transform=None,
        n_heads_per_source=1,
        **kwargs,
    ):
        super().__init__()
        self.source_domains = tuple(source_domains)
        self.feature_transform = feature_transform
        self.feature_extractor, self.classifiers, self.n_heads_per_source = (
            _construct_network(
                feature_extractor,
                classifier,
                self.source_domains,
                classifier2,
                layer_name,
                classifier_name,
                n_heads_per_source,
                kwargs,
            )
        )

    def forward(
        self,
        X,
        sample_domain=None,
        sample_weight=None,
        return_features=False,
        sample_idx=None,
    ):
        """Extract shared features and evaluate the source heads."""
        native_features = self.feature_extractor(X)
        if isinstance(native_features, _NetworkFeatures):
            outputs = [
                head(
                    *_clone_head_inputs(native_features.head_args),
                    **_clone_head_inputs(native_features.head_kwargs),
                )
                for head in self.classifiers
            ]
            alignment = native_features.alignment_features
        else:
            outputs = [
                head(_clone_head_inputs(native_features)) for head in self.classifiers
            ]
            alignment = native_features
        features = _alignment_tensor(alignment, self.feature_transform)
        logits = torch.stack(outputs, dim=1)
        if logits.ndim != 3:
            raise ValueError(
                "Each classifier must return (n_samples, n_classes) logits"
            )
        if self.training:
            return logits, None, features, sample_domain, sample_idx
        log_proba = torch.logsumexp(logits.log_softmax(dim=-1), dim=1)
        log_proba = log_proba - log(len(self.classifiers))
        if return_features:
            return log_proba, features
        return log_proba


class MultiSourceCriterion(DomainAwareCriterion):
    """Sum source-specific classification losses and add an adaptation loss.

    Parameters
    ----------
    base_criterion : torch.nn.Module
        Per-observation classification criterion with ``reduction='none'``.
    adapt_criterion : torch.nn.Module
        Adaptation loss accepting the standard DomainAwareCriterion arguments
        plus ``sample_domain_s`` and ``sample_domain_t``.
    reg : float, default=1
        Adaptation weight relative to the sum of source classification losses.
    target_weight : float, default=0
        Weight of classification on known target labels, averaged over heads.
        Set use_target_labels=True on MultiSourceNet to retain those labels.

    Notes
    -----
    ``source_domains`` is assigned from the fitted MultiSourceModule by the net.
    Each source contributes its mean classification loss through its own head.
    With paired heads, average the pair losses within each source. With sample
    weights, each source uses its weighted mean. Target labels contribute only
    when target_weight is positive; all target features enter adaptation.
    """

    def __init__(self, base_criterion, adapt_criterion, reg=1, target_weight=0):
        super().__init__(
            base_criterion,
            adapt_criterion,
            reg=reg,
            reduction="none",
            pass_sample_domain=True,
        )
        self.target_weight = target_weight

    def classification_loss(self, logits, y_true, domains, sample_weight=None):
        """Sum source means, averaging classifier pairs within each source."""
        if logits.ndim != 3 or logits.shape[1] < len(self.source_domains):
            raise ValueError(
                "Predictions must have shape (samples, source heads, classes)"
            )
        n_heads = logits.shape[1] // len(self.source_domains)
        if logits.ndim != 3 or logits.shape[1] != len(self.source_domains) * n_heads:
            raise ValueError(
                "Predictions must have shape (samples, source heads, classes)"
            )
        if hasattr(self, "n_classes") and logits.shape[2] != self.n_classes:
            raise ValueError("Each classifier must output one logit per source class")
        source_loss = logits.new_zeros(())
        for source_index, domain in enumerate(self.source_domains):
            mask = domains == domain
            if not mask.any():
                raise ValueError(
                    "Every training batch must contain every source domain"
                )
            heads = logits[mask, source_index * n_heads : (source_index + 1) * n_heads]
            for head_logits in heads.unbind(dim=1):
                losses = self.base_criterion(head_logits, y_true[mask])
                source_loss = (
                    source_loss
                    + self._mean_loss(
                        losses, None if sample_weight is None else sample_weight[mask]
                    )
                    / n_heads
                )
        return source_loss

    @staticmethod
    def _mean_loss(losses, weights):
        if losses.ndim != 1:
            raise ValueError("base_criterion must return one loss per observation")
        if weights is None:
            return losses.mean()
        weights = weights.to(losses)
        denominator = weights.sum().clamp_min(torch.finfo(weights.dtype).eps)
        return (losses * weights).sum() / denominator

    def target_classification_loss(self, logits, y_true, domains, sample_weight=None):
        """Use only explicitly labeled target observations, through all heads."""
        mask = (domains < 0) & (y_true >= 0)
        if not self.target_weight or not mask.any():
            return logits.sum() * 0
        weights = None if sample_weight is None else sample_weight[mask]
        losses = [
            self._mean_loss(self.base_criterion(head, y_true[mask]), weights)
            for head in logits[mask].unbind(dim=1)
        ]
        return torch.stack(losses).mean()

    def forward(self, y_pred, y_true, sample_weight=None):
        """Route each source to its classifier and match domain features."""
        logits, domain_pred, features, domains, sample_idx = y_pred
        source_mask = domains >= 0
        source_loss = self.classification_loss(logits, y_true, domains, sample_weight)
        # Adaptation criteria see the ensemble prediction and individual domains.
        ensemble_logits = torch.logsumexp(logits.log_softmax(-1), dim=1)
        ensemble_logits = ensemble_logits - log(logits.shape[1])
        adaptation = self.adapt_criterion(
            y_s=y_true[source_mask],
            y_pred_s=ensemble_logits[source_mask],
            y_pred_t=ensemble_logits[~source_mask],
            features_s=features[source_mask],
            features_t=features[~source_mask],
            domain_pred_s=None if domain_pred is None else domain_pred[source_mask],
            domain_pred_t=None if domain_pred is None else domain_pred[~source_mask],
            sample_idx_s=None if sample_idx is None else sample_idx[source_mask],
            sample_idx_t=None if sample_idx is None else sample_idx[~source_mask],
            sample_domain_s=domains[source_mask],
            sample_domain_t=domains[~source_mask],
        )
        target_loss = self.target_classification_loss(
            logits, y_true, domains, sample_weight
        )
        return source_loss + self.reg * adaptation + self.target_weight * target_loss


class MultiSourceNet(DomainAwareNet):
    """Train a multi-head model using SKADA datasets and skorch training.

    Parameters
    ----------
    module : MultiSourceModule class
        Domain-aware module with a shared extractor and source-specific heads.
    use_target_labels : bool, default=False
        Retain and encode known target labels from y. Unknown labels are -1;
        known target labels must belong to the source class set. False masks
        all target labels, regardless of their supplied values.
    **kwargs : dict
        DomainAwareNet/skorch options, including ``module__feature_extractor``,
        ``module__classifier``, optimizer, callbacks, device and learning rate.
        Use MultiSourceCriterion and MultiDomainDataLoader for training.

    Notes
    -----
    This classifier requires at least two labeled sources and one unlabeled
    target. Source identifiers and class labels are inferred before module
    initialization. Alternatively, provide classes and module__source_domains
    to initialize/load parameters before fit. Target labels are masked unless
    use_target_labels=True.
    An automatic validation split is disabled: evaluate held-out data with
    ``score`` instead. ``partial_fit`` and warm starts require unchanged source
    identifiers, target identifier and source classes.
    """

    def __init__(self, module, use_target_labels=False, **kwargs):
        self.use_target_labels = use_target_labels
        super().__init__(module, **kwargs)

    @property
    def classes_(self):
        """Return the original class labels of the fitted source data."""
        if hasattr(self, "source_classes_"):
            return self.source_classes_
        if self.classes is not None:
            return np.asarray(self.classes)
        raise AttributeError(
            "Source classes are inferred by fit or supplied with classes"
        )

    def initialize_module(self):
        """Initialize heads in the order of the fitted source identifiers."""
        kwargs = self.get_params_for("module")
        declared = kwargs.get("source_domains")
        if not hasattr(self, "source_domains_"):
            if declared is None:
                raise ValueError(
                    "Supply module__source_domains and classes to initialize before fit"
                )
            domains = np.asarray(declared)
            if domains.ndim != 1 or len(domains) < 2 or not np.isfinite(domains).all():
                raise ValueError(
                    "source_domains must contain at least two source identifiers"
                )
            if (
                np.any(domains < 0)
                or np.any(domains != domains.astype(int))
                or len(np.unique(domains)) != len(domains)
            ):
                raise ValueError(
                    "source_domains must contain distinct non-negative integers"
                )
            if self.classes is None or len(self.classes) == 0:
                raise ValueError("Supply classes to initialize before fit")
            self.source_domains_ = np.sort(domains.astype(int))
            self.source_classes_ = np.asarray(self.classes)
        elif declared is not None and not np.array_equal(
            np.sort(declared), self.source_domains_
        ):
            raise ValueError("Declared source_domains do not match the fitted sources")
        kwargs["source_domains"] = tuple(self.source_domains_.tolist())
        self.module_ = self.initialized_instance(self.module, kwargs)
        return self

    def initialize_criterion(self):
        """Give the criterion the same domain-to-head mapping as the module."""
        super().initialize_criterion()
        self.criterion_.source_domains = self.module_.source_domains
        self.criterion_.n_classes = len(self.classes_)
        return self

    def _prepare_training_data(self, X, y, sample_domain, sample_weight, reset):
        if self.train_split is not None:
            raise ValueError(
                "MultiSourceNet requires train_split=None; "
                "score held-out data separately"
            )
        dataset = self._prepare_input(X, y, sample_domain, sample_weight)
        domains = to_numpy(dataset.sample_domain)
        if not np.isfinite(domains).all() or np.any(domains != domains.astype(int)):
            raise ValueError("sample_domain must contain finite integer identifiers")
        labels = to_numpy(dataset.y)
        sources = np.unique(domains[domains >= 0])
        targets = np.unique(domains[domains < 0])
        if len(sources) < 2:
            raise ValueError("MultiSourceNet requires at least two source domains")
        if len(targets) != 1:
            raise ValueError("MultiSourceNet requires exactly one target domain")
        source_labels = labels[domains >= 0]
        check_classification_targets(source_labels)
        if np.any(source_labels == -1):
            raise ValueError("Every source observation must have a class label")
        classes = np.unique(source_labels)
        if self.classes is not None:
            declared_classes = np.asarray(self.classes)
            if declared_classes.ndim != 1 or not np.array_equal(
                np.sort(declared_classes), classes
            ):
                raise ValueError(
                    "classes must match the labeled source classes without duplicates"
                )
            classes = declared_classes
        if reset:
            self.source_domains_ = sources
            self.target_domain_ = targets[0]
            self.source_classes_ = classes
        elif (
            not np.array_equal(sources, self.source_domains_)
            or targets[0] != getattr(self, "target_domain_", targets[0])
            or not np.array_equal(classes, self.classes_)
        ):
            raise ValueError("Warm starts require unchanged domains and source classes")
        self.target_domain_ = targets[0]
        if dataset.has_weights:
            weights = to_numpy(dataset.sample_weight)
            if not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError("sample_weight must be finite and non-negative")
        # Copy only the container and labels; do not mutate the caller's dataset.
        encoded = copy(dataset)
        encoded.y = torch.full_like(dataset.y, -1, dtype=torch.long)
        mask = dataset.sample_domain >= 0
        class_indices = {label: index for index, label in enumerate(classes.tolist())}
        encoded.y[mask] = to_tensor(
            np.array([class_indices[label] for label in source_labels]),
            device=dataset.y.device,
        ).long()
        if self.use_target_labels:
            known = (domains < 0) & (labels != -1)
            if not np.isin(labels[known], classes).all():
                raise ValueError(
                    "Known target labels must belong to the source classes"
                )
            encoded.y[to_tensor(known, device=dataset.y.device)] = to_tensor(
                np.array(
                    [class_indices[label] for label in labels[known]], dtype=np.int64
                ),
                device=dataset.y.device,
            ).long()
        encoded.has_y = encoded.y != -1
        return encoded

    def fit(self, X, y=None, sample_domain=None, sample_weight=None, **fit_params):
        """Fit labeled sources and an unlabeled target through skorch."""
        reset = not self.warm_start or not self.initialized_
        dataset = self._prepare_training_data(X, y, sample_domain, sample_weight, reset)
        if reset:
            self.initialize()
        # Call skorch directly: the dataset has already been prepared and encoded.
        return super().partial_fit(dataset, None, **fit_params)

    def partial_fit(
        self,
        X,
        y=None,
        classes=None,
        sample_domain=None,
        sample_weight=None,
        **fit_params,
    ):
        """Continue training with the same domain and class configuration."""
        reset = not self.initialized_
        dataset = self._prepare_training_data(X, y, sample_domain, sample_weight, reset)
        if classes is not None and not np.array_equal(classes, self.classes_):
            raise ValueError("classes must match the labeled source classes")
        return super().partial_fit(dataset, None, **fit_params)

    def get_loss(self, y_pred, y_true, X, *args, **kwargs):
        """Apply source weights inside the per-domain classification means."""
        return self.criterion_(y_pred, y_true, sample_weight=X.get("sample_weight"))

    def predict(
        self, X, sample_domain=None, sample_weight=None, allow_source=False, **kwargs
    ):
        """Map predicted class indices back to source labels."""
        indices = super().predict(
            X, sample_domain, sample_weight, allow_source, **kwargs
        )
        return self.classes_[indices]

    def _prepare_prediction_input(
        self, X, y=None, sample_domain=None, sample_weight=None
    ):
        # As in shallow SKADA estimators, arrays without domain metadata are targets.
        if sample_domain is None and not isinstance(X, (Mapping, Dataset)):
            sample_domain = np.full(len(X), -1, dtype=int)
        return self._prepare_input(X, y, sample_domain, sample_weight)

    def predict_proba(
        self,
        X,
        sample_domain=None,
        sample_weight=None,
        allow_source=False,
        **kwargs,
    ):
        """Average head probabilities, treating arrays without metadata as targets."""
        dataset = self._prepare_prediction_input(X, None, sample_domain, sample_weight)
        if not allow_source and not (dataset.sample_domain < 0).any():
            raise ValueError(
                "No target observations; use allow_source=True for sources"
            )
        return super().predict_proba(dataset, allow_source=allow_source, **kwargs)

    def score(
        self,
        X,
        y,
        sample_domain=None,
        sample_weight=None,
        allow_source=False,
        **kwargs,
    ):
        """Score the selected domains using matching labels and observation weights."""
        dataset = self._prepare_prediction_input(X, y, sample_domain, sample_weight)
        if not allow_source:
            dataset = dataset.select_target()
        predictions = self.predict(dataset, allow_source=True, **kwargs)
        weights = to_numpy(dataset.sample_weight) if dataset.has_weights else None
        return accuracy_score(to_numpy(dataset.y), predictions, sample_weight=weights)
