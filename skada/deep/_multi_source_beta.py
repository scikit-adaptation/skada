"""Alternating M3SDA-beta optimization using the common deep API."""
# Author: Christopher Engoang
#
# License: BSD 3-Clause

from contextlib import contextmanager
from numbers import Integral

import torch
from skorch.dataset import unpack_data
from skorch.utils import to_tensor

from ._multi_source import _make_multi_source_net
from ._multi_source_base import (
    MultiSourceNet,
)


def classifier_discrepancy(logits):
    """Sum pairwise probability L1 distances, averaged over target observations.

    ``logits`` has shape ``(target_samples, 2 * n_sources, n_classes)``.
    Adjacent heads form a source-specific pair. Class distances are summed,
    rather than averaged, so the scale does not shrink with class count.
    """
    if logits.ndim != 3 or logits.shape[1] % 2 or not len(logits):
        raise ValueError("Expected nonempty target logits with two heads per source")
    probabilities = logits.softmax(-1)
    distances = (probabilities[:, 0::2] - probabilities[:, 1::2]).abs()
    return distances.sum(-1).mean(0).sum()


@contextmanager
def _frozen(module):
    """Freeze parameters and running statistics, restoring their exact states."""
    parameters = list(module.parameters())
    gradients = [parameter.requires_grad for parameter in parameters]
    modes = [(child, child.training) for child in module.modules()]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        module.eval()
        yield
    finally:
        for parameter, requires_grad in zip(parameters, gradients):
            parameter.requires_grad_(requires_grad)
        for child, training in modes:
            child.training = training


class M3SDABetaNet(MultiSourceNet):
    """Run M3SDA-beta's three phases within each skorch training batch.

    Parameters
    ----------
    module : MultiSourceModule class
        Shared feature extractor with two classifiers per source.
    discrepancy_weight : float, default=1
        Weight of target classifier discrepancy in phases B and C.
    n_steps : int, default=1
        Number of feature-only discrepancy minimization steps in phase C.
    **kwargs : dict
        MultiSourceNet/skorch parameters. Optimizers requiring a closure, such
        as LBFGS, are not supported by alternating updates.

    Notes
    -----
    One skorch optimizer maintains state for all parameters. Frozen parameters
    have no gradients, so only the intended group is updated in each phase.
    Gradient callbacks are notified after every backward pass. Batch and epoch
    callbacks retain their usual skorch behavior. The recorded train loss is
    phase A's supervised-plus-moment objective; discrepancy values are recorded
    separately in the batch history.
    """

    def __init__(self, module, discrepancy_weight=1, n_steps=1, **kwargs):
        self.discrepancy_weight = discrepancy_weight
        self.n_steps = n_steps
        super().__init__(module, **kwargs)

    def initialize_optimizer(self, *args, **kwargs):
        """Validate alternating optimization and initialize skorch's optimizer."""
        if not isinstance(self.n_steps, Integral) or self.n_steps < 1:
            raise ValueError("n_steps must be a positive integer")
        if self.discrepancy_weight < 0:
            raise ValueError("discrepancy_weight must be non-negative")
        super().initialize_optimizer(*args, **kwargs)
        if isinstance(self.optimizer_, torch.optim.LBFGS):
            raise ValueError(
                "M3SDA-beta does not support optimizers requiring a closure"
            )
        return self

    def _optimization_step(self, loss, batch, phase):
        """Backpropagate one phase and retain the optimizer and callback API."""
        self.optimizer_.zero_grad(set_to_none=True)
        loss.backward()
        self.notify(
            "on_grad_computed",
            named_parameters=list(self.get_all_learnable_params()),
            batch=batch,
            training=True,
            phase=phase,
        )
        self.optimizer_.step()

    def train_step(self, batch, **fit_params):
        """Alternate joint training, head maximization, and feature minimization."""
        self._set_training(True)
        inputs, labels = unpack_data(batch)
        inputs = to_tensor(inputs, device=self.device)
        labels = to_tensor(labels, device=self.device)
        domains = inputs["sample_domain"]
        target_mask = domains < 0

        # A: learn all trainable parameters with source supervision and moments.
        predictions = self.infer(inputs, **fit_params)
        loss = self.get_loss(predictions, labels, X=inputs, training=True)
        self._optimization_step(loss, batch, phase="joint")

        # B: fix G, including running statistics, and maximize pair disagreement
        # while maintaining the source classification objective (Equation 3).
        with _frozen(self.module_.feature_extractor):
            head_predictions = self.infer(inputs, **fit_params)
            source_loss = self.criterion_.classification_loss(
                head_predictions[0], labels, domains, inputs.get("sample_weight")
            )
            discrepancy_max = classifier_discrepancy(head_predictions[0][target_mask])
            head_loss = source_loss - self.discrepancy_weight * discrepancy_max
            self._optimization_step(head_loss, batch, phase="classifiers")

        # C: fix both classifiers of each source; adapt only G (Equation 4).
        target_inputs = {name: value[target_mask] for name, value in inputs.items()}
        with _frozen(self.module_.classifiers):
            for _ in range(self.n_steps):
                target_predictions = self.infer(target_inputs, **fit_params)
                discrepancy_min = classifier_discrepancy(target_predictions[0])
                self._optimization_step(
                    self.discrepancy_weight * discrepancy_min, batch, phase="features"
                )
        self.history.record_batch("discrepancy_max", discrepancy_max.item())
        self.history.record_batch("discrepancy_min", discrepancy_min.item())
        return {"loss": loss, "y_pred": predictions}


def M3SDABeta(
    module,
    classifier=None,
    classifier2=None,
    reg=1.0,
    moment_order=2,
    discrepancy_weight=1.0,
    n_steps=1,
    base_criterion=None,
    layer_name=None,
    classifier_name=None,
    feature_transform=None,
    **kwargs,
):
    """Create the three-phase M3SDA-beta method from Peng et al. (2019).

    Parameters
    ----------
    module : torch.nn.Module instance, class, or callable
        Shared extractor or a complete network, as in M3SDA.
    classifier : module specification, mapping, sequence, or None, default=None
        First source heads, as in M3SDA. May differ across sources. None uses
        classifier_name from the complete network.
    classifier2 : module specification, mapping, sequence, or None, default=None
        Explicit second heads, optionally with different architectures. When
        omitted, classes/factories construct fresh partners. Module instances
        may use reset_parameters as a convenience; custom instances without a
        reset method need a factory or explicit partners. A complete-network
        class/factory can also initialize its own custom heads independently.
    reg : float, default=1
        Moment weight in phase A, relative to summed source classification.
    moment_order : int, default=2
        Highest element-wise raw moment to match.
    discrepancy_weight : float, default=1
        Target pair-discrepancy weight in phases B and C.
    n_steps : int, default=1
        Number of feature-only minimization updates per batch.
    base_criterion : torch.nn.Module or None, default=None
        Per-observation classification loss, default CrossEntropyLoss.
    layer_name : str or None, default=None
        Named alignment layer in a complete network, as in M3SDA.
    classifier_name : str or None, default=None
        Explicit classification boundary in a complete network.
    feature_transform : callable or None, default=None
        Alignment-only selector/transform. Native classifier inputs are preserved.
    **kwargs : dict
        MultiSourceNet/skorch options. ``batch_size`` is per domain. Constructor
        options use module__<argument>, module__classifier__<argument>, and
        module__classifier2__<argument>.

    Returns
    -------
    net : M3SDABetaNet
        Multi-source classifier averaging all ``2 * n_sources`` probabilities.

    Notes
    -----
    Target labels are ignored. Each source contributes the average CE of its
    pair; those source losses are summed. Discrepancy sums class-wise absolute
    probability differences, averages observations and sums source pairs.
    A batch performs ``2 + n_steps`` updates, so equal epochs do not imply equal
    training cost versus M3SDA. The three phases implement Equations 2--4; these
    explicit normalization and ensemble choices define this implementation.

    References
    ----------
    .. [1] Peng et al. Moment Matching for Multi-Source Domain Adaptation.
           ICCV, 2019. https://arxiv.org/abs/1812.01754
    """
    kwargs.setdefault("module__classifier2", classifier2)
    kwargs.setdefault("module__n_heads_per_source", 2)
    return _make_multi_source_net(
        M3SDABetaNet,
        module,
        classifier,
        reg,
        moment_order,
        base_criterion,
        layer_name,
        classifier_name,
        feature_transform,
        dict(discrepancy_weight=discrepancy_weight, n_steps=n_steps, **kwargs),
    )
