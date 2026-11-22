Multi-source deep domain adaptation
==================================

The multi-source API retains SKADA's ``fit(X, y, sample_domain=...)`` interface.
Every observation has an integer domain identifier: non-negative identifiers
are labeled sources and a negative identifier is the unlabeled target.
Identifiers need not be consecutive, and zero is a valid source identifier.
M3SDA requires at least two sources and exactly one target. It infers the class
ordering from the sources and masks target labels internally.

Integration with the existing deep API
--------------------------------------

DeepCoral, DAN, MCC, DANN and the other deep factories configure a PyTorch
module, a domain-aware criterion and a training iterator through DomainAwareNet.
M3SDA follows the same construction pattern: MultiSourceNet inherits from
DomainAwareNet, and MultiSourceCriterion inherits from DomainAwareCriterion.
Dataset conversion, metadata routing, optimizers, history, callbacks,
scikit-learn cloning and make_da_pipeline use that existing framework.
M3SDA-beta specializes skorch's training step for alternating optimization.

The signatures and sampling semantics are not identical to all existing
methods. Most existing methods take a complete network and layer_name, and
their standard sampler balances pooled sources against the target. M3SDA
preserves individual source identities, balances every domain separately, and
needs source-specific heads. For a complete network, classifier_name therefore
explicitly identifies the classification boundary in addition to the optional
alignment layer. For example::

    from skada.deep import DeepCoral, M3SDA

    coral = DeepCoral(network, layer_name="embedding", train_split=None)
    m3sda = M3SDA(
        network,
        layer_name="embedding",
        classifier_name="readout",
    )

These names are examples supplied by the caller. Neither the classification
boundary nor a network architecture is inferred. Use named arguments when
switching methods: M3SDA's second positional argument is classifier, whereas
DeepCoral's is layer_name. The batch_size of M3SDA is per individual domain.
These extensions do not change the existing methods' defaults, and do not
turn their pooled-source objectives into source-specific adaptation losses.

Configurable networks
---------------------

Like the other deep method factories, :func:`skada.deep.M3SDA` returns a
:class:`skada.deep.base.DomainAwareNet` subclass trained by skorch. Supply an
extractor and a classifier as ordinary PyTorch module instances::

    import torch
    from skada.deep import M3SDA

    extractor = torch.nn.Sequential(
        torch.nn.Linear(20, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 32),
        torch.nn.ReLU(),
    )
    classifier = torch.nn.Linear(32, 3)
    model = M3SDA(
        extractor,
        classifier,
        reg=0.1,
        batch_size=16,
        max_epochs=20,
        optimizer=torch.optim.Adam,
        lr=0.001,
        device="cpu",
    )
    model.fit(X, y, sample_domain=sample_domain)
    probabilities = model.predict_proba(X_target)
    features = model.predict_features(X_target)

The example architecture above is not a default or a requirement. Extractors
may return spatial, sequential or structured features. Classifiers receive
those native outputs. Only the tensor used for moment matching is flattened
across non-sample axes; the classifier inputs and their graph are preserved.
``predict_features`` returns this alignment representation.

Classes and factories
~~~~~~~~~~~~~~~~~~~~~

Module instances, PyTorch module classes and callables returning modules are
supported. With a class or factory, pass constructor arguments through skorch::

    model = M3SDA(
        torch.nn.Conv1d,
        torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool1d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(16, 3),
        ),
        module__in_channels=1,
        module__out_channels=16,
        module__kernel_size=3,
    )

Here the head receives native convolutional maps, performs its own pooling,
and outputs class logits. There is no flattening requirement on G. When a head
is also a class, its constructor options use
``module__classifier__<argument>``. Second-head options for beta use
``module__classifier2__<argument>``. Normal ``set_params`` and scikit-learn
cloning work with these options. Configured instances are copied rather than
trained in place; constructor overrides follow skorch's convention and
reinstantiate their class with the supplied arguments.

Complete networks
~~~~~~~~~~~~~~~~~

A complete existing network does not need to be rewritten as a Sequential or
split manually. Explicitly identify its classification block::

    model = M3SDA(
        MyNetwork,
        classifier_name="readout",
        layer_name="embedding",
        module__width=64,
    )

These are example names chosen by the caller, not reserved names. The adapter
executes the original graph up to the first invocation of ``classifier_name``
and independently applies source heads to that invocation's original positional
and keyword inputs. Residual branches and other preceding graph operations
remain intact. Operations after this classification boundary are not run;
inference uses the M3SDA ensemble instead. No final layer is guessed from its
name, position or type. A network without a suitable named classification block
can still use an explicit extractor/head pair or a caller-provided adapter.

``layer_name`` optionally selects an alignment-layer output executed before
that boundary. With no layer name, alignment uses the classifier's input.
The layer used for moments can therefore differ from the input representation
used by the heads. For structured outputs or multiple classifier inputs,
provide ``feature_transform`` to select the tensor for alignment, for example
``lambda output: output["embedding"]``. It is applied only to the alignment
representation. Heads can also contain in-place layers: their inputs are cloned
with gradients connected to G, so one head cannot modify another head's tensor
or the features used for moments.

Different classifiers by source
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A shared head prototype is a convenience rather than a mandatory architecture.
Provide a mapping of source identifiers to instances/classes/factories::

    heads = {
        0: torch.nn.Linear(32, 3),
        7: torch.nn.Sequential(
            torch.nn.Linear(32, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 3),
        ),
    }
    model = M3SDA(extractor, heads)

A sequence in sorted source-identifier order is also accepted. Beta's second
heads can use their own mapping. A complete network may likewise supply
replacement heads while identifying ``classifier_name``. Every head must output
one logit per common source class; this is the classification contract of the
method, not a requirement on hidden dimensions or layer types. Parameters are
independent across heads and the extractor is shared. Inference averages head
probabilities, including for sources evaluated with ``allow_source=True``.

Use skorch parameters such as ``optimizer__weight_decay``, callbacks,
``max_epochs`` and ``lr``. ``model.history`` contains the training history.
NumPy arrays, tensors, dictionaries and
:class:`skada.deep.base.DeepDADataset` use the existing input conversion.
The estimator also integrates with ``make_da_pipeline`` and metadata routing.

Initialization and pretrained parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Domain identifiers and class labels are normally inferred at fit time. For
initialization or loading weights before fitting, provide explicit metadata::

    model = M3SDA(
        extractor,
        classifier,
        classes=[0, 1, 2],
        module__source_domains=(0, 7),
    )
    model.initialize()
    model.load_params(f_params="model_weights.pt")

The architecture is still supplied by the caller; it is not inferred from a
checkpoint. Explicit class ordering is respected, including a non-sorted order.
Use ``partial_fit`` to continue training the loaded model. A regular ``fit``
reinitializes parameters unless warm_start=True, following skorch semantics.

Batch sampling by individual domain
-----------------------------------

:class:`skada.deep.MultiDomainBatchSampler` and
:class:`skada.deep.MultiDomainDataLoader` balance every distinct domain,
including the target. ``batch_size`` denotes observations **per domain**.
For three sources and one target, ``batch_size=16`` produces 64 observations
per optimization step.

An epoch contains ``ceil(largest_domain_size / batch_size)`` steps. Smaller
domains are cycled; all batches are filled, including the final one. Cycling
reshuffles a domain when ``shuffle=True`` and preserves its original order
otherwise. A seeded ``torch.Generator`` can be supplied using
``iterator_train__generator``. Sampling supports dataset subsets as well.

The existing ``DomainBalancedDataLoader`` keeps its pooled source/target
semantics. Existing deep methods do not change their batch sizes or sampling.

Passing domain identities to losses
-----------------------------------

:class:`skada.deep.base.DomainAwareCriterion` has an opt-in
``pass_sample_domain=True`` option. An adaptation loss then receives
``sample_domain_s`` and ``sample_domain_t``, aligned respectively with
``features_s`` and ``features_t`` and the other source/target arguments.
The default is False, so existing custom adaptation losses do not need to
accept new keywords.

:class:`skada.deep.MultiSourceCriterion` uses this domain-aware loss interface.
It routes each source's classification loss through its corresponding head,
sums per-source means and adds ``reg * adaptation_loss``. Optional observation
weights normalize classification within each source; they do not weight the
feature moments. Target labels enter classification only in the semi-supervised
extension. Adaptation losses receive log mean head probabilities as
``y_pred_s`` and ``y_pred_t``.

M3SDA groups the shared features by source identifier, matching the first and
second element-wise raw moments between every source and the target, and
between source pairs. The order-two term is a raw moment, not a full covariance
alignment. The source-target and source-source terms are averaged separately.

Training and evaluation contract
--------------------------------

:class:`skada.deep.MultiSourceModule`,
:class:`skada.deep.MultiSourceCriterion` and
:class:`skada.deep.MultiSourceNet` separate the network, objective and training
responsibilities. MultiSourceModule keeps the standard five-item training
packet ``(predictions, domain_predictions, features, sample_domain, sample_idx)``.
Its training predictions have shape ``(batch, heads, classes)``. Evaluation
returns log mean probabilities; softmax recovers the mean probabilities.

Use ``train_split=None`` and evaluate separate held-out data with ``score``.
The existing generic validation path does not compute multi-domain validation
objectives, and random class-stratified splitting would also use masked labels.
Keep physical samples or subjects separated where repeated observations exist.
Warm starts and ``partial_fit`` retain the existing heads and require the same
source identifiers, target identifier and source class set.

The initial standalone draft API (``input_dim``, ``hidden_dim``,
``random_state`` and ``transform``) is replaced by configurable PyTorch modules,
PyTorch seeds, skorch parameters and ``predict_features``.

M3SDA-beta
----------

:func:`skada.deep.M3SDABeta` uses the same input interface and configurable
extractor as M3SDA. Each source has a pair of classifiers. Supply optional
``classifier2`` specifications, or use classes/factories that construct fresh,
independently initialized heads. Full-network classes/factories also construct
their own fresh heads, including custom heads without reset_parameters.

For a configured head instance, resetting resettable submodules remains an
optional convenience. An arbitrary instance without a reset method must supply
an explicit partner or a factory: the library cannot infer its intended
constructor arguments or initialization policy. It does not guess constructor
arguments or add arbitrary noise to a copied head. Factory initialization is
controlled by the caller; independently owned parameters do not guarantee
different initial values for a deterministic factory. Adjacent heads
form pairs in sorted source-domain order; inference averages all head
probabilities.

:class:`skada.deep.M3SDABetaNet` implements the three alternating phases from
Equations 2--4 in Peng et al. (2019), https://arxiv.org/abs/1812.01754:

1. Update G and all classifiers using source supervision and moment matching.
2. Freeze G, including running statistics, and update the classifiers to
   minimize source classification loss minus target pair discrepancy.
3. Freeze all classifiers, including running statistics, and update G to
   minimize target pair discrepancy. Repeat this phase ``n_steps`` times.

Source classification averages the two head losses within a source and sums
over sources. Discrepancy is the L1 distance between probability vectors,
summed over classes, averaged over target observations, and summed over source
pairs. Its coefficient is ``discrepancy_weight`` (default 1).

An optimizer supplied through skorch maintains the state of every trainable
parameter. Frozen parameters have no gradients and are excluded from updates
in the relevant phase. Closure-based optimizers such as LBFGS are unsupported.
Gradient callbacks receive a ``phase`` keyword with values ``joint``,
``classifiers`` or ``features``. The usual batch and epoch callbacks still run.
The history's training loss is the phase-A objective; ``discrepancy_max`` and
``discrepancy_min`` are additional batch-history diagnostics measured before
their respective updates.

With ``n_steps=1``, beta performs three optimizer updates per batch. Equal epochs
with M3SDA therefore do not represent equal training cost or equal parameter
counts. More training epochs for the baseline are a useful control, but not an
exact compute match. Neither beta nor moment matching guarantees improvement
for all shift sizes or all data distributions. Target labels are ignored.

Partially labeled target data
----------------------------

:func:`skada.deep.M3SDASemiSupervised` is an extension of baseline M3SDA, rather
than the unsupervised algorithm in the original paper. Supply known target
labels directly in ``y`` and mask unknown labels with -1. Every supplied target
label must belong to the source class set. The caller's dataset is not mutated.

Its objective is::

    sum_source_mean_CE + reg * moment_loss + target_weight * labeled_target_CE

The target term averages over labeled target observations in the batch and
over all source heads. Unknown target labels are omitted; batches with no known
target labels contribute zero target classification loss. Optional sample
weights also apply to the labeled-target mean. All target observations still
contribute to moment matching, regardless of annotation availability. There
are no pseudo-labels. With zero annotations the objective and optimizer updates
reduce exactly to baseline M3SDA.

The semi-supervised factory configures ``use_target_labels=True`` on
MultiSourceNet and ``target_weight`` on MultiSourceCriterion. The base M3SDA
factory retains its label-masking behavior. Avoid comparing the two protocols
without stating the extra target-annotation budget.

Controlled examples
-------------------

``make_multi_source_gaussian(shift=...)`` scales domain translations without
altering class separation, covariance or balance. The default behavior without
``shift`` remains compatible with the original generator. ``plot_m3sda.py``
uses a smaller shift of 0.5. ``plot_m3sda_comparison.py`` compares shifts of 0.5
and 1.0 over five paired seeds using independent test draws. It reports every
domain, includes a source-only and a longer-training reference, and gives the
semi-supervised extension a representative class-balanced 10% target-training
label subset. Stratified selection is a simulation using training truth;
unselected labels and all test labels remain unavailable to model training.
The figures show input domains and independent performance comparisons;
no coordinates of G are visualized. Moment diagnostics use the full feature
space and do not imply target class-conditional alignment.
