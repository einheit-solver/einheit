"""The einheit_form error hierarchy.

Every failure mode of the IR core is a distinct, catchable type — the modeling layer is an
agent-facing surface, so a caller must be able to tell "you misused a symbolic
value" from "your model has an escaping binder" without parsing a message.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from einheit.form._core import DataGapReport

__all__ = [
    "AlgorithmError",
    "BinderHygieneError",
    "CostPortSignError",
    "DataGapError",
    "EinheitFormError",
    "NameCollisionError",
    "NonlinearError",
    "PluginError",
    "SchemaError",
    "SolverError",
    "SymbolicValueError",
    "TypeMismatchError",
]


class EinheitFormError(Exception):
    """Base class for every einheit_form error."""


class SymbolicValueError(EinheitFormError):
    """A symbolic object was used where a concrete Python value was demanded.

    Raised by the hostility layer (R7): ``bool(expr)``, ``iter(expr)``, ``len(expr)``,
    ``int(expr)``, ``float(expr)`` and friends. A model is a *program over data*, so no symbolic
    node can answer a question about instance data at modeling time.
    """


class SchemaError(EinheitFormError):
    """A node violated the closed kind schema — wrong arity, or a missing/unknown attribute.

    The kind schema is the language specification; a violation is a bug in the builder, not a
    modeling mistake, and is rejected at construction.
    """


class BinderHygieneError(EinheitFormError):
    """A binder symbol escaped its scope, or an occurrence resolves to no enclosing binder."""


class TypeMismatchError(EinheitFormError):
    """An index expression does not belong to the set it is used to index."""


class NameCollisionError(EinheitFormError):
    """Two different declarations share a name.

    Instance data is keyed by declaration name, so a name must identify exactly one set,
    parameter, or variable — otherwise bind could not tell which declaration a table belongs to.
    """


class NonlinearError(EinheitFormError):
    """An expression is not linear in the decision variables once its data is bound.

    A product of two variable terms, or a division by one, has no row in a linear model. The check
    runs on the bound expression, so ``p * x`` with a parameter ``p`` is fine and ``x * x`` is not.
    """


class CostPortSignError(EinheitFormError):
    """The objective pushes a cost port against its sense, so the port would not be tight.

    A cost port ``c`` of sense ``min`` promises only ``c ≥ cost``; it equals the cost at an
    optimum exactly when the objective pushes ``c`` down. The model refuses a constant coefficient
    of the wrong sign when the objective is stated, and bind refuses a bound one.
    """


class DataGapError(EinheitFormError):
    """Bind found gaps between the model's demands and the supplied data.

    Carries the full machine-readable :class:`~einheit.form.bind.DataGapReport` — the message is
    a summary for a human; an agent reads :attr:`report`.
    """

    def __init__(self, report: DataGapReport) -> None:
        self.report: DataGapReport = report
        super().__init__(report.summary())


class SolverError(EinheitFormError):
    """einheit stopped without a proof (a time limit, say), or a loop could not prove what it
    found — never an incumbent passed off as an optimum."""


class AlgorithmError(EinheitFormError):
    """An algorithm a solve named failed while it ran."""


class PluginError(EinheitFormError):
    """A plugin library could not be loaded: an installed package names one that is missing or
    is not a plugin, or its plugin is refused (a name taken, an invalid item)."""
