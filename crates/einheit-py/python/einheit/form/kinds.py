"""The closed node-kind set — einheit_form's language specification.

The schema of every kind — its arity, whether it owns a binder, its attribute contract — is the
Rust core's (``einheit.form._core``, the architecture page ``ir``), and every node is checked
against it when it is interned. This module names the kinds for the Python surface.

Adding, removing, or re-shaping a kind is a **format version event**, never a quiet frontend detail:
:data:`FORMAT_VERSION`, which the core defines, is bumped with it, and the bump changes every model
fingerprint.
"""

from __future__ import annotations

from enum import StrEnum

from einheit.form import _core

__all__ = ["ELEMENT_KINDS", "FORMAT_VERSION", "NodeKind"]

#: Bumped whenever the kind set or a kind's shape changes. Part of every fingerprint.
#:
#: * v0 — the M1 IR core.
#: * v1 — scalars: ``SetProduct`` takes zero factors (the unit set ``{()}``) and an access takes
#:   zero index children; ``ParamDecl`` carries a required ``dtype``.
#: * v2 — structures: ``Port`` is a variable declaration with a ``port_kind``; ``Formulation``
#:   holds statements and may be the ``default``; ``StructAttach`` holds an instance's ports and
#:   realizations; ``StructDecl`` holds a structure's inputs, ports and realizations.
#: * v3 — selection: a ``Formulation`` also holds its applicability predicates (``Rel``) and its
#:   lazy cut generators; an ``AlgorithmRef`` has a ``role`` (``oracle``, ``cuts``, ``lazy``) and
#:   its own predicates; a ``StructAttach`` names its ``inputs`` and ends with one argument each.
#: * v4 — substitution: a ``StructAttach`` names the ``ports`` it was given, holds only its own
#:   (ungiven) ports, and ends with one argument per given port, then one per input.
#: * v5 — optional inputs: a ``ParamDecl`` may carry ``optional``. An optional parameter may be
#:   absent from the data; a formulation that reads an absent one is not eligible.
#: * v6 — relaxations: a ``Formulation`` may carry ``relaxes``. It bounds the structure instead of
#:   encoding it, and selection never picks it unasked.
#: * v7 — column generation: a ``SetDecl`` or ``SetSubset`` may carry ``local`` (its members are
#:   generated, never data), and an ``AlgorithmRef`` may have the role ``pricing``.
#: * v8 — versioned references: an ``AlgorithmRef`` may carry ``version``, a requirement on the
#:   release that may resolve it.
#: * v9 — indicators: ``Indicator`` (a binary condition and a relation) is the body of a
#:   ``Constraint`` or ``ConstraintFam`` inside a ``Formulation``; a consumer enforces it natively,
#:   and a formulation holding one is eligible only where the consumer can.
FORMAT_VERSION: int = _core.FORMAT_VERSION


class NodeKind(StrEnum):
    """The closed set of DAG node kinds (§9). Keeping it small is a feature."""

    # --- data leaves (§3.1): the only places instance data can enter -------------------------
    SET_DECL = "SetDecl"
    PARAM_DECL = "ParamDecl"
    VAR_DECL = "VarDecl"
    ELEMENT_LIT = "ElementLit"

    # --- sets: derived (computed from parents) and free-but-bounded (§4.1) -------------------
    SET_PRODUCT = "SetProduct"
    SET_SUBSET = "SetSubset"
    SET_FILTER = "SetFilter"
    SET_UNION = "SetUnion"
    SET_INTERSECT = "SetIntersect"

    # --- set access (§3.3, §4.2) ------------------------------------------------------------
    ELEMENT_REF = "ElementRef"
    PROJECT = "Project"
    INDEX_SYM = "IndexSym"

    # --- scalar expressions -----------------------------------------------------------------
    PARAM_ACCESS = "ParamAccess"
    VAR_ACCESS = "VarAccess"
    CONST = "Const"
    ARITH = "Arith"
    REL = "Rel"
    SUM = "Sum"
    INDICATOR = "Indicator"

    # --- statements -------------------------------------------------------------------------
    CONSTRAINT_FAM = "ConstraintFam"
    CONSTRAINT = "Constraint"
    OBJECTIVE = "Objective"

    # --- structures (§7): the module system ------------------------------------------------
    STRUCT_DECL = "StructDecl"
    STRUCT_ATTACH = "StructAttach"
    PORT = "Port"
    FORMULATION = "Formulation"
    ALGORITHM_REF = "AlgorithmRef"


#: The node kinds whose value is an element rather than a number.
ELEMENT_KINDS = frozenset({NodeKind.INDEX_SYM, NodeKind.ELEMENT_REF, NodeKind.PROJECT})
