"""``verify_realizations`` — the projection-contract harness, run in the core on einheit.

**The contract:** every realization of a structure has the same projection onto its ports (cost
ports included, read as epigraphs). It is checked by sampling, in the core
(``einheit.form._core``, the architecture page ``structures``): every formulation is solved toward
random directions over the ports and must reach the same status and optimal value; every
formulation's optimal port point must be reachable by every other one; and slices pin some ports
at the midpoint of two points found so far, which is where a formulation that encodes the convex
hull of a non-convex projection is caught. A declared relaxation must do no worse than the exact
formulations and reach their points.

Values are einheit's: two optima agree within a relative ``1e-5``, and a point is pinned within
einheit's tolerances. This module draws the samples (the caller's ``sampler``, in Python) and
states the structure's promises in the model; the core does the rest.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from einheit.form.bind import core_model, read
from einheit.form.registry import ensure_installed
from einheit.form.structure import Structure, StructureCall

__all__ = ["Mismatch", "VerificationReport", "verify_realizations"]

#: Draws one instance of a structure's inputs, keyed by input name.
Sampler = Callable[[random.Random], Mapping[str, object]]

_INSTANCE = "s"


@dataclass(frozen=True, slots=True)
class Mismatch:
    """One disagreement between two realizations, with enough to reproduce it."""

    sample: int
    data: Mapping[str, object]
    direction: tuple[tuple[str, int], ...]
    """The objective over the ports: ``(port column, weight)``; a pinned port reads
    ``port=value`` with weight 0."""
    what: str


@dataclass
class VerificationReport:
    """What the harness checked and every disagreement it found."""

    structure: str
    formulations: tuple[str, ...]
    samples: int = 0
    solves: int = 0
    reaches: int = 0
    """Cross-realization reachability checks."""
    slices: int = 0
    """Probes with some ports pinned inside the projection."""
    bounds: int = 0
    """Direction checks of a declared relaxation against the exact formulations."""
    mismatches: list[Mismatch] = field(default_factory=lambda: list[Mismatch]())

    def _repr_html_(self) -> str:
        from einheit.form.display import verification_html

        return verification_html(self)

    @property
    def ok(self) -> bool:
        return not self.mismatches

    def summary(self) -> str:
        head = (
            f"{self.structure}: {len(self.formulations)} realizations, {self.samples} samples, "
            f"{self.solves} solves, {self.reaches} reach checks, {self.slices} slices"
            + (f", {self.bounds} bound checks" if self.bounds else "")
        )
        if self.ok:
            return head + " — the projections agree"
        return head + f" — {len(self.mismatches)} mismatch(es); first: {self.mismatches[0].what}"


def verify_realizations(
    structure: type[Structure],
    sampler: Sampler,
    *,
    samples: int = 8,
    directions: int = 6,
    slices: int = 12,
    seed: int = 0,
    time_limit: float | None = None,
) -> VerificationReport:
    """Cross-check every realization of ``structure`` on ``samples`` sampled instances."""
    from einheit.form.model import Model

    rng = random.Random(seed)
    names = structure.formulations()
    template = structure.__template__
    costs = {
        f"{_INSTANCE}.{name}": str(template.graph.node(node).get("sense") or "min")
        for name, node in template.ports.items()
        if template.graph.node(node).get("port_kind") == "cost"
    }
    relaxing = {
        name
        for name, node in template.formulations.items()
        if template.graph.node(node).get("relaxes") is True
    }
    model = Model(structure.__name__)
    instance = model.add(StructureCall(structure, {}), name=_INSTANCE)
    instance.promise(model)
    ensure_installed()
    core = core_model(model.graph, model.roots)
    drawn = [dict(sampler(rng)) for _ in range(samples)]
    read_samples = [
        read(core, {f"{_INSTANCE}.{k}": v for k, v in sample.items()}) for sample in drawn
    ]
    found = core.model.verify(
        samples=read_samples,
        formulations=list(names),
        relaxing=relaxing,
        ports={f"{_INSTANCE}.{name}" for name in template.ports},
        costs=costs,
        directions=directions,
        slices=slices,
        seed=seed,
        time_limit=time_limit,
    )
    solved, solves, reaches, sliced, bounds, mismatches = found
    return VerificationReport(
        structure.__name__,
        names,
        samples=solved,
        solves=solves,
        reaches=reaches,
        slices=sliced,
        bounds=bounds,
        mismatches=[
            Mismatch(sample, drawn[sample], tuple(direction), what)
            for sample, direction, what in mismatches
        ],
    )
