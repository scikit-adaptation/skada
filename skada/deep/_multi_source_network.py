"""Network construction without assumptions about layer types or feature shapes."""
# Author: Christopher Engoang
#
# License: BSD 3-Clause

from collections import namedtuple
from collections.abc import Mapping
from copy import deepcopy

import torch
from torch import nn

_NetworkFeatures = namedtuple(
    "_NetworkFeatures", ["head_args", "head_kwargs", "alignment_features"]
)


def _clone_head_inputs(value):
    """Isolate heads using in-place layers while keeping gradients connected to G."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        result = value.copy()
        result.update({key: _clone_head_inputs(item) for key, item in value.items()})
        return result
    if isinstance(value, tuple):
        items = [_clone_head_inputs(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_clone_head_inputs(item) for item in value]
    return value


def _build_module(specification, parameters):
    """Follow skorch's instance/class/factory construction convention."""
    if isinstance(specification, nn.Module):
        module = type(specification)(**parameters) if parameters else specification
    elif callable(specification):
        module = specification(**parameters)
    else:
        raise TypeError("Supply a PyTorch module instance, class, or factory")
    if not isinstance(module, nn.Module):
        raise TypeError("A network factory must return a PyTorch module")
    return deepcopy(module)


def _source_specifications(specification, source_domains):
    if isinstance(specification, Mapping):
        if set(specification) != set(source_domains):
            raise ValueError(
                "Classifier mappings must contain exactly the source identifiers"
            )
        return [specification[domain] for domain in source_domains]
    if isinstance(specification, (list, tuple, nn.ModuleList)):
        if len(specification) != len(source_domains):
            raise ValueError(
                "Provide one classifier per source, in sorted domain order"
            )
        return list(specification)
    return [specification] * len(source_domains)


def _fresh_classifier(specification, parameters):
    """Create an independent beta partner without guessing constructor arguments."""
    if not isinstance(specification, nn.Module) or parameters:
        return _build_module(specification, parameters)
    partner = deepcopy(specification)
    reset_layers = [
        layer for layer in partner.modules() if hasattr(layer, "reset_parameters")
    ]
    if not reset_layers:
        raise ValueError(
            "Independent beta initialization requires a classifier class/factory, "
            "an explicit classifier2, or an instance with reset_parameters"
        )
    for layer in reset_layers:
        layer.reset_parameters()
    return partner


class _FeatureCapture(Exception):
    def __init__(self, args, kwargs):
        self.head_args = args
        self.head_kwargs = kwargs


class _ClassifierBoundary(nn.Module):
    def forward(self, *args, **kwargs):
        # Stop before the designated classifier. Do not run unused downstream
        # layers or infer the classifier from a module's name, type, or position.
        raise _FeatureCapture(args, kwargs)


class _NetworkFeatureExtractor(nn.Module):
    """Run an existing network up to an explicitly named classification block."""

    def __init__(self, network, classifier_name, layer_name):
        super().__init__()
        self.network = network
        self.layer_name = layer_name
        parent_name, _, child_name = classifier_name.rpartition(".")
        parent = network.get_submodule(parent_name) if parent_name else network
        setattr(parent, child_name, _ClassifierBoundary())
        if layer_name is not None:
            network.get_submodule(layer_name)

    def forward(self, X):
        captured = []
        handle = None
        if self.layer_name is not None:
            layer = self.network.get_submodule(self.layer_name)
            handle = layer.register_forward_hook(
                lambda module, args, output: captured.append(output)
            )
        try:
            try:
                self.network(X)
            except _FeatureCapture as boundary:
                if self.layer_name is not None:
                    if not captured:
                        raise ValueError(
                            "layer_name must be executed before classifier_name"
                        )
                    alignment = captured[-1]
                elif len(boundary.head_args) == 1 and not boundary.head_kwargs:
                    alignment = boundary.head_args[0]
                elif not boundary.head_args and len(boundary.head_kwargs) == 1:
                    alignment = next(iter(boundary.head_kwargs.values()))
                else:
                    alignment = {
                        "args": boundary.head_args,
                        "kwargs": boundary.head_kwargs,
                    }
                return _NetworkFeatures(
                    boundary.head_args, boundary.head_kwargs, alignment
                )
            raise ValueError("The network did not call classifier_name during forward")
        finally:
            if handle is not None:
                handle.remove()


def _construct_network(
    feature_extractor,
    classifier,
    source_domains,
    classifier2,
    layer_name,
    classifier_name,
    n_heads_per_source,
    parameters,
):
    """Build a shared extractor and independently owned, possibly different heads."""
    module_parameters, head_parameters, second_parameters = {}, {}, {}
    for name, value in parameters.items():
        if name.startswith("classifier2__"):
            second_parameters[name[len("classifier2__") :]] = value
        elif name.startswith("classifier__"):
            head_parameters[name[len("classifier__") :]] = value
        else:
            name = name.removeprefix("feature_extractor__")
            module_parameters[name] = value
    extractor = _build_module(feature_extractor, module_parameters)
    full_network = classifier_name is not None
    inferred_classifier = classifier is None
    if full_network:
        if not classifier_name:
            raise ValueError(
                "classifier_name must identify a named classification block"
            )
        original_classifier = extractor.get_submodule(classifier_name)
        if inferred_classifier:
            classifier = original_classifier
    elif classifier is None:
        raise ValueError(
            "Supply a classifier or identify classifier_name in a complete network"
        )
    elif layer_name is not None:
        raise ValueError(
            "layer_name is used with classifier_name on a complete network"
        )

    first_specs = _source_specifications(classifier, source_domains)
    second_specs = (
        None
        if classifier2 is None
        else _source_specifications(classifier2, source_domains)
    )
    if n_heads_per_source not in (1, 2):
        raise ValueError("Use one head per source, or two for M3SDA-beta")
    if classifier2 is not None:
        n_heads_per_source = 2
    heads = []
    for index, first_spec in enumerate(first_specs):
        heads.append(_build_module(first_spec, head_parameters))
        if n_heads_per_source == 2:
            if second_specs is not None:
                partner = _build_module(second_specs[index], second_parameters)
            elif (
                full_network
                and inferred_classifier
                and not isinstance(feature_extractor, nn.Module)
            ):
                # A fresh full-network constructor also initializes arbitrary
                # custom heads; no reset_parameters method is needed.
                fresh = _build_module(feature_extractor, module_parameters)
                partner = deepcopy(fresh.get_submodule(classifier_name))
            else:
                partner = _fresh_classifier(
                    first_spec, second_parameters or head_parameters
                )
            heads.append(partner)
    if full_network:
        extractor = _NetworkFeatureExtractor(extractor, classifier_name, layer_name)
    return extractor, nn.ModuleList(heads), n_heads_per_source


def _alignment_tensor(features, feature_transform):
    """Select alignment features and flatten only the loss representation."""
    if feature_transform is not None:
        features = feature_transform(_clone_head_inputs(features))
    if not isinstance(features, torch.Tensor) or features.ndim == 0:
        raise ValueError(
            "Moment features must be a batched tensor; use feature_transform "
            "to select a tensor from structured outputs"
        )
    return features.flatten(start_dim=1) if features.ndim > 1 else features[:, None]
