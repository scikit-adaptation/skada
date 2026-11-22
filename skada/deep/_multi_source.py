"""Moment matching for multi-source domain adaptation."""
# Author: Christopher Engoang
#
# License: BSD 3-Clause

from functools import partial
from itertools import combinations

import torch
from torch import nn

from ._multi_source_base import (
    MultiDomainDataLoader,
    MultiSourceCriterion,
    MultiSourceModule,
    MultiSourceNet,
)
from .base import BaseDALoss


class M3SDALoss(BaseDALoss):
    """Match raw feature moments between individual source and target domains.

    Parameters
    ----------
    moment_order : int, default=2
        Highest element-wise raw moment to match. The paper uses orders 1 and 2.

    Notes
    -----
    For each order, add the mean source-target distance and the mean distance
    over source-source pairs. The second raw moment is not a covariance matrix.
    """

    def __init__(self, moment_order=2):
        super().__init__()
        if not isinstance(moment_order, int) or moment_order < 1:
            raise ValueError("moment_order must be a positive integer")
        self.moment_order = moment_order

    def forward(
        self,
        features_s,
        features_t,
        sample_domain_s=None,
        sample_domain_t=None,
        **kwargs,
    ):
        """Compute moment distances using source identifiers to group features.

        Parameters
        ----------
        features_s : torch.Tensor or sequence of torch.Tensor
            Pooled source features with ``sample_domain_s``, or an explicit
            sequence containing one feature tensor per source.
        features_t : torch.Tensor
            Target features of shape ``(n_target_samples, n_features)``.
        sample_domain_s : torch.Tensor or None, default=None
            Source identifier for each pooled source observation.
        sample_domain_t : torch.Tensor or None, default=None
            Target identifiers. If given, exactly one target is required.
        **kwargs : dict
            Other DomainAwareCriterion arguments, unused by moment matching.

        Returns
        -------
        loss : torch.Tensor
            Scalar sum of moment distances through ``moment_order``.
        """
        if isinstance(features_s, (list, tuple)):
            sources = features_s
        elif sample_domain_s is not None:
            sources = [
                features_s[sample_domain_s == domain]
                for domain in torch.unique(sample_domain_s)
            ]
        else:
            raise ValueError("Pooled source features require sample_domain_s")
        n_sources = len(sources)
        if n_sources < 2:
            raise ValueError("M3SDA requires at least two source domains")
        if len(features_t) == 0 or any(len(source) == 0 for source in sources):
            raise ValueError("Every source and target must contain observations")
        if sample_domain_t is not None and len(torch.unique(sample_domain_t)) != 1:
            raise ValueError("M3SDA requires exactly one target domain")
        loss = features_t.new_zeros(())
        n_pairs = n_sources * (n_sources - 1) / 2
        for order in range(1, self.moment_order + 1):
            source_moments = [features.pow(order).mean(0) for features in sources]
            target_moment = features_t.pow(order).mean(0)
            loss = (
                loss
                + sum(
                    torch.linalg.vector_norm(moment - target_moment)
                    for moment in source_moments
                )
                / n_sources
            )
            loss = (
                loss
                + sum(
                    torch.linalg.vector_norm(first - second)
                    for first, second in combinations(source_moments, 2)
                )
                / n_pairs
            )
        return loss


def _make_multi_source_net(
    net_class,
    module,
    classifier,
    reg,
    moment_order,
    base_criterion,
    layer_name,
    classifier_name,
    feature_transform,
    kwargs,
):
    """Configure defaults while retaining normal skorch parameter overrides."""
    if not isinstance(module, nn.Module) and not callable(module):
        raise TypeError("module must be a PyTorch module instance, class, or factory")
    if classifier is None and classifier_name is None:
        raise ValueError("Supply a separate classifier or an explicit classifier_name")
    if reg < 0:
        raise ValueError("reg must be non-negative")
    if base_criterion is None:
        base_criterion = nn.CrossEntropyLoss(reduction="none")
    options = dict(
        module=MultiSourceModule,
        module__feature_extractor=module,
        module__classifier=classifier,
        module__layer_name=layer_name,
        module__classifier_name=classifier_name,
        module__feature_transform=feature_transform,
        iterator_train=MultiDomainDataLoader,
        criterion=MultiSourceCriterion,
        criterion__base_criterion=base_criterion,
        criterion__adapt_criterion=M3SDALoss(moment_order),
        criterion__reg=reg,
        train_split=None,
        predict_nonlinearity=partial(torch.softmax, dim=-1),
    )
    options.update(kwargs)
    return net_class(**options)


def M3SDA(
    module,
    classifier=None,
    reg=1.0,
    moment_order=2,
    base_criterion=None,
    layer_name=None,
    classifier_name=None,
    feature_transform=None,
    **kwargs,
):
    """Create M3SDA using SKADA's domain-aware datasets and skorch training.

    Parameters
    ----------
    module : torch.nn.Module instance, class, or callable
        Shared extractor, or a complete network when classifier_name is given.
        Constructor arguments use ``module__<argument>`` skorch parameters.
    classifier : module specification, mapping, sequence, or None, default=None
        Head instance/class/factory, or one specification per source. Mappings
        use source identifiers; sequences follow sorted source order. None uses
        the explicitly named classifier from a complete network. Heads receive
        native feature shapes and must return ``(n_samples, n_classes)`` logits.
        Constructor arguments use ``module__classifier__<argument>``.
    reg : float, default=1.0
        Moment-matching weight relative to the sum of source classification
        losses, as in Equation 2 of the paper.
    moment_order : int, default=2
        Highest element-wise raw feature moment to match.
    base_criterion : torch.nn.Module or None, default=None
        Per-observation classification criterion. Defaults to CrossEntropyLoss
        with ``reduction='none'``. Target labels are never used.
    layer_name : str or None, default=None
        Alignment layer in a complete network. None matches the features at
        the input of classifier_name. No layer names or types are inferred.
    classifier_name : str or None, default=None
        Explicit path of the classification block in a complete network. The
        shared graph runs up to this block; independent heads replace its call.
    feature_transform : callable or None, default=None
        Optional selector/transform applied only to alignment features. Use it
        to select a tensor from tuple or dictionary outputs. Its output is
        flattened over non-sample axes for moment matching. Native features
        remain unchanged for classification.
    **kwargs : dict
        DomainAwareNet/skorch parameters such as ``max_epochs``, ``lr``,
        ``optimizer``, ``callbacks`` and ``device``. ``batch_size`` is the number
        of observations per domain; total batch size includes all sources and
        the target. ``train_split`` must be None.

    Returns
    -------
    net : MultiSourceNet
        Classifier using a shared extractor and one head per labeled source.
        Inference averages the source-head probabilities for every domain.

    Notes
    -----
    Pass NumPy arrays, tensors, dictionaries, or DeepDADataset to ``fit``.
    Domain identifiers follow SKADA's convention: sources are non-negative
    and the target is negative. Labels are encoded from the sources only.
    The training loop, optimizer, history and callbacks are provided by skorch.
    This implements baseline M3SDA, not the alternating M3SDA-beta procedure.

    References
    ----------
    .. [1] Peng et al. Moment Matching for Multi-Source Domain Adaptation.
           ICCV, 2019.
    """
    return _make_multi_source_net(
        MultiSourceNet,
        module,
        classifier,
        reg,
        moment_order,
        base_criterion,
        layer_name,
        classifier_name,
        feature_transform,
        kwargs,
    )


# Backward-compatible factory name from the first draft of PR #341.
M3SDAAdapter = M3SDA


def M3SDASemiSupervised(
    module,
    classifier=None,
    reg=1.0,
    moment_order=2,
    target_weight=1.0,
    base_criterion=None,
    layer_name=None,
    classifier_name=None,
    feature_transform=None,
    **kwargs,
):
    """Extend M3SDA with classification on partially labeled target data.

    Parameters
    ----------
    module : torch.nn.Module instance, class, or callable
        Shared extractor or a complete network, as in M3SDA.
    classifier : module specification, mapping, sequence, or None, default=None
        Source heads, as in M3SDA. None uses classifier_name in a full network.
    reg : float, default=1
        Moment-matching weight relative to summed source classification.
    moment_order : int, default=2
        Highest element-wise raw moment to match.
    target_weight : float, default=1
        Weight of target cross-entropy averaged over known observations and
        all source heads. Empty labeled-target batches contribute zero.
    base_criterion : torch.nn.Module or None, default=None
        Per-observation classification criterion, default CrossEntropyLoss.
    layer_name : str or None, default=None
        Named alignment layer in a complete network, as in M3SDA.
    classifier_name : str or None, default=None
        Explicit classification boundary in a complete network.
    feature_transform : callable or None, default=None
        Alignment-only selector or transform; native head inputs are preserved.
    **kwargs : dict
        MultiSourceNet/skorch options. ``batch_size`` is per domain.

    Returns
    -------
    net : MultiSourceNet
        Multi-source classifier retaining the supplied target labels.

    Notes
    -----
    Supply known target labels directly in ``y`` and use -1 for unknown labels.
    Known labels must belong to the source class set. All target observations
    still contribute to moment matching. No pseudo-labels are generated.
    With no known target labels the objective reduces exactly to M3SDA.
    This semi-supervised extension is not the original unsupervised paper's
    method, and uses additional annotation information in comparisons.
    """
    if target_weight < 0:
        raise ValueError("target_weight must be non-negative")
    net = M3SDA(
        module,
        classifier,
        reg,
        moment_order,
        base_criterion,
        layer_name=layer_name,
        classifier_name=classifier_name,
        feature_transform=feature_transform,
        **kwargs,
    )
    net.set_params(use_target_labels=True, criterion__target_weight=target_weight)
    return net
