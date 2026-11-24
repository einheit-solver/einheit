"""einheit.form (``ef``) — einheit_form, the abstract modeling layer for einheit (MIP/LP).

A preview: its interfaces, file format and structure library may change between releases.

A Python DAG-IR modeling language whose defining property is *total abstraction*: a model is a
program over data, not a container of data. Nothing here ever holds an instance value; data enters
in a separate bind step against the demands the DAG already states.

What exists today:

* the closed node-kind set (:mod:`einheit.form.kinds`) — the language's vocabulary, whose schema
  the native core holds;
* the hash-consed DAG (:mod:`einheit.form.graph`) — the core's graph, with interning, de Bruijn
  binder abstraction, binder hygiene, the canonical order and the model fingerprint;
* the hostile symbolic surface (:mod:`einheit.form.symbolic`) — handles that refuse every
  concrete-value protocol;
* the :class:`~einheit.form.model.Model` builder facade;
* the native core (``einheit.form._core``, built from Rust) — static demand analysis, bind into a
  machine-readable :class:`~einheit.form.bind.DataGapReport` and, on success, the
  :class:`~einheit.form.flat.FlatModel` the expansion produced (:mod:`einheit.form.bind` hands it
  the data :mod:`einheit.form.data` reads);
* the artifact (:mod:`einheit.form.codec`) — the canonical model file, its JSON twin, the data
  file;
* structures (:mod:`einheit.form.structure`) — the module system, with its projection-contract
  harness (:mod:`einheit.form.verify`) and library (:mod:`einheit.form.library`);
* selection and algorithms — ``when=`` preferences, algorithms named by string
  (:mod:`einheit.form.registry`), and the solve path: :func:`~einheit.form.problem.problem` binds a
  model for a solver, and ``einheit.solve`` solves the :class:`~einheit.form.problem.Problem` with
  its cut and column loops (:mod:`einheit.form.solve` holds the solution and one structure's solve).

The guides are at https://docs.einheit.tech.
"""

from __future__ import annotations

from einheit.form.bind import (
    BindMode,
    DataDemand,
    DataGapReport,
    DtypeViolation,
    Instance,
    MembershipViolation,
    Obligation,
    ParamDemand,
    SetDemand,
)
from einheit.form.data import Elem
from einheit.form.errors import (
    AlgorithmError,
    BinderHygieneError,
    CostPortSignError,
    DataGapError,
    EinheitFormError,
    NameCollisionError,
    NonlinearError,
    PluginError,
    SchemaError,
    SolverError,
    SymbolicValueError,
    TypeMismatchError,
)
from einheit.form.flat import Column, FlatModel, ObjectiveLevel, Row
from einheit.form.graph import Graph, check_binder_hygiene, free_symbols
from einheit.form.kinds import FORMAT_VERSION, NodeKind
from einheit.form.model import Model, ParamDType, Statement, VarType
from einheit.form.node import Node, NodeId
from einheit.form.problem import Problem, problem
from einheit.form.solve import Release, Solution
from einheit.form.structure import (
    Algorithm,
    Cuts,
    Formulation,
    Input,
    Port,
    Structure,
    card,
    formulation,
)
from einheit.form.symbolic import (
    ElementExpr,
    Expr,
    IndicatorExpr,
    ParamRef,
    RelExpr,
    SetExpr,
    VarRef,
)
from einheit.form.version import __version__

__all__ = [
    "FORMAT_VERSION",
    "Algorithm",
    "AlgorithmError",
    "BindMode",
    "BinderHygieneError",
    "Column",
    "CostPortSignError",
    "Cuts",
    "DataDemand",
    "DataGapError",
    "DataGapReport",
    "DtypeViolation",
    "EinheitFormError",
    "Elem",
    "ElementExpr",
    "Expr",
    "FlatModel",
    "Formulation",
    "Graph",
    "IndicatorExpr",
    "Input",
    "Instance",
    "MembershipViolation",
    "Model",
    "NameCollisionError",
    "Node",
    "NodeId",
    "NodeKind",
    "NonlinearError",
    "ObjectiveLevel",
    "Obligation",
    "ParamDType",
    "ParamDemand",
    "ParamRef",
    "PluginError",
    "Port",
    "Problem",
    "RelExpr",
    "Release",
    "Row",
    "SchemaError",
    "SetDemand",
    "SetExpr",
    "Solution",
    "SolverError",
    "Statement",
    "Structure",
    "SymbolicValueError",
    "TypeMismatchError",
    "VarRef",
    "VarType",
    "__version__",
    "card",
    "check_binder_hygiene",
    "formulation",
    "free_symbols",
    "problem",
]
