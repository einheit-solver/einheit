"""``Model`` — the builder facade over the IR.

This is the only thing a modeler holds. Every method returns a symbolic handle onto an interned
node; nothing here evaluates, stores instance data, or keeps a Python callable alive (R1, R6).

Binders are **explicit** at this layer: ``m.sum(a, body)`` names the symbol it binds rather than
inferring it from the body. The decorator/lambda sugar (``@m.forall(N)``) lowers
onto exactly these calls and is deliberately non-load-bearing, so the canonical form stays the one
the serializer sees.

Statements are validated for binder hygiene at :meth:`Model.add` / :meth:`Model.minimize` time, so
an escaping symbol is reported on the line that wrote the constraint. The same goes for the other
construction-time refusals: a strict relation in a constraint, a decision variable inside a filter
predicate or a parameter default, a declaration over an open (binder-dependent) index set, and two
declarations sharing a name.

A scalar is a declaration over the **unit set** — the product of zero factors, whose one member is
``()`` — so ``m.param("C")`` and ``m.var("z")`` need no second encoding of indexing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeVar, cast, overload

from einheit.form import codec
from einheit.form.bind import (
    BindMode,
    DataDemand,
    DataGapReport,
    Instance,
    Selection,
    analyze_demand,
    bind,
    check_data,
)
from einheit.form.errors import (
    BinderHygieneError,
    CostPortSignError,
    NameCollisionError,
    TypeMismatchError,
)
from einheit.form.graph import Graph, check_binder_hygiene, free_symbols
from einheit.form.kinds import ELEMENT_KINDS, NodeKind
from einheit.form.node import AttrValue, NodeId
from einheit.form.symbolic import (
    ElementExpr,
    Expr,
    IndicatorExpr,
    Operand,
    ParamRef,
    RelExpr,
    SetExpr,
    Symbolic,
    VarRef,
    traces_to,
)

if TYPE_CHECKING:
    from einheit.form.problem import Problem
    from einheit.form.structure import Binding, Structure, StructureCall

__all__ = ["Model", "ParamDType", "Statement", "VarType", "attach_into", "build_statement"]

S = TypeVar("S", bound="Structure")

#: Declaration kinds whose names instance data and flat columns are keyed by.
_DECLARATIONS = (
    NodeKind.SET_DECL,
    NodeKind.SET_SUBSET,
    NodeKind.PARAM_DECL,
    NodeKind.VAR_DECL,
    NodeKind.PORT,
)

VarType = Literal["cont", "int", "bin"]
ParamDType = Literal["real", "int"]
Sense = Literal["min", "max"]
#: What a constraint states: a relation, or (in a formulation) an indicator of one.
Body: TypeAlias = "RelExpr | IndicatorExpr"

#: The relations a constraint may state — a strict inequality has no closed feasible region.
_CONSTRAINT_OPS = frozenset({"le", "ge", "eq"})


class Statement(Symbolic):
    """A model statement: a constraint, a constraint family, or the objective."""

    __slots__ = ()


class Model:
    """A model under construction — a DAG plus the statement roots that make it a model."""

    __slots__ = ("_constraints", "_declared", "_graph", "_instances", "_name", "_objectives")

    def __init__(self, name: str = "model") -> None:
        self._name = name
        self._graph = Graph()
        self._constraints: list[NodeId] = []
        self._objectives: list[NodeId] = []
        self._declared: dict[str, NodeId] = {}
        self._instances: set[str] = set()

    def __repr__(self) -> str:
        return f"Model({self._name!r}, {len(self.roots)} statement(s))"

    def _repr_html_(self) -> str:
        from einheit.form.display import model_html

        return model_html(self)

    @property
    def name(self) -> str:
        return self._name

    @property
    def graph(self) -> Graph:
        return self._graph

    # ------------------------------------------------------------------ sets ----------------

    def set(self, name: str) -> SetExpr:
        """Declare a free root set (§4.1) — a data leaf whose elements arrive at bind."""
        node = self._declare(name, NodeKind.SET_DECL, (), {"name": name})
        return SetExpr(self._graph, node)

    def productset(self, **axes: SetExpr) -> SetExpr:
        """A derived product set with named axes (§4.2) — e.g. ``m.productset(tail=N, head=N)``.

        With no axes it is the unit set ``{()}`` (:meth:`unit`).
        """
        children = tuple(factor.node_id for factor in axes.values())
        names: AttrValue = tuple(axes.keys())
        node = self._graph.intern(NodeKind.SET_PRODUCT, children, {"axes": names})
        return SetExpr(self._graph, node)

    def unit(self) -> SetExpr:
        """The unit set ``{()}`` — the product of zero factors, the index set of every scalar."""
        return SetExpr(self._graph, self._graph.intern(NodeKind.SET_PRODUCT, (), {"axes": ()}))

    def subset(self, parent: SetExpr, name: str) -> SetExpr:
        """A free set carrying the structural obligation ``self ⊆ parent`` (§4.1).

        Together with :meth:`set` this is the *only* place set data enters — which is what makes
        "where does data enter this model" a syntactic question.
        """
        self._require_closed(parent, f"the parent of subset {name!r}")
        node = self._declare(name, NodeKind.SET_SUBSET, (parent.node_id,), {"name": name})
        return SetExpr(self._graph, node)

    def local_set(self, name: str, parent: SetExpr | None = None) -> SetExpr:
        """A set leaf whose members are generated while solving, never supplied as data — what
        :meth:`Formulation.local_set <einheit.form.structure.Formulation.local_set>` declares.
        With ``parent`` it carries ``self ⊆ parent``."""
        if parent is None:
            node = self._declare(name, NodeKind.SET_DECL, (), {"name": name, "local": True})
        else:
            self._require_closed(parent, f"the parent of local set {name!r}")
            attrs: dict[str, AttrValue] = {"name": name, "local": True}
            node = self._declare(name, NodeKind.SET_SUBSET, (parent.node_id,), attrs)
        return SetExpr(self._graph, node)

    def union(self, *sets: SetExpr) -> SetExpr:
        return self._nary_set(NodeKind.SET_UNION, sets, "union")

    def intersect(self, *sets: SetExpr) -> SetExpr:
        return self._nary_set(NodeKind.SET_INTERSECT, sets, "intersection")

    def _nary_set(self, kind: NodeKind, sets: tuple[SetExpr, ...], what: str) -> SetExpr:
        if len(sets) < 2:
            raise TypeMismatchError(f"a set {what} needs at least two operands")
        children = tuple(operand.node_id for operand in sets)
        return SetExpr(self._graph, self._graph.intern(kind, children))

    # ------------------------------------------------------------------ declarations --------

    @overload
    def param(
        self,
        name: str,
        *,
        index: SetExpr,
        default: Operand | None = None,
        dtype: ParamDType = "real",
        optional: bool = False,
    ) -> ParamRef: ...

    @overload
    def param(
        self,
        name: str,
        *,
        index: None = None,
        default: Operand | None = None,
        dtype: ParamDType = "real",
        optional: bool = False,
    ) -> Expr: ...

    def param(
        self,
        name: str,
        *,
        index: SetExpr | None = None,
        default: Operand | None = None,
        dtype: ParamDType = "real",
        optional: bool = False,
    ) -> ParamRef | Expr:
        """Declare a parameter over ``index`` — or, with no index, a scalar parameter.

        A ``default`` is a DAG expression, never arbitrary Python (§6.3): it lets demand analysis
        tell *sparse-but-defaulted* apart from *missing*. It must be closed and must not depend on
        a decision variable. ``dtype`` is what bind checks every supplied value against.
        An ``optional`` parameter may be absent from the data altogether: a structure's
        formulation that reads an absent one is not eligible, and selection passes it over.
        """
        if optional and default is not None:
            raise TypeMismatchError(
                f"parameter {name!r} is optional or has a default, not both: an optional one is "
                "either given whole or absent"
            )
        domain = self.unit() if index is None else index
        self._require_closed(domain, f"the index set of parameter {name!r}")
        children: tuple[NodeId, ...] = (domain.node_id,)
        if default is not None:
            expr = self._as_expr(default)
            self._require_closed(expr, f"the default of parameter {name!r}")
            if _reaches(self._graph, expr.node_id, NodeKind.VAR_ACCESS):
                raise TypeMismatchError(
                    f"the default of parameter {name!r} depends on a decision variable"
                )
            children = (domain.node_id, expr.node_id)
        attrs: dict[str, AttrValue] = {"name": name, "dtype": dtype}
        if optional:
            attrs["optional"] = True
        node = self._declare(name, NodeKind.PARAM_DECL, children, attrs)
        ref = ParamRef(self._graph, node)
        return ref if index is not None else ref[()]

    @overload
    def var(
        self,
        name: str,
        *,
        index: SetExpr,
        lb: float = 0.0,
        ub: float = math.inf,
        vtype: VarType = "cont",
    ) -> VarRef: ...

    @overload
    def var(
        self,
        name: str,
        *,
        index: None = None,
        lb: float = 0.0,
        ub: float = math.inf,
        vtype: VarType = "cont",
    ) -> Expr: ...

    def var(
        self,
        name: str,
        *,
        index: SetExpr | None = None,
        lb: float = 0.0,
        ub: float = math.inf,
        vtype: VarType = "cont",
    ) -> VarRef | Expr:
        """Declare a decision variable over ``index`` — or, with no index, a scalar variable.

        Bounds are constants. Bounds *over parameters* are a real modeling need and a deliberate
        later addition — a new child slot on ``VarDecl``, hence a format-version event (§8.4), not
        something to smuggle in as an attribute. Until then, write them as constraints.
        """
        domain = self.unit() if index is None else index
        self._require_closed(domain, f"the index set of variable {name!r}")
        node = self._declare(
            name,
            NodeKind.VAR_DECL,
            (domain.node_id,),
            {"name": name, "vtype": vtype, "lb": float(lb), "ub": float(ub)},
        )
        ref = VarRef(self._graph, node)
        return ref if index is not None else ref[()]

    def const(self, value: float) -> Expr:
        return Expr(self._graph, self._graph.intern(NodeKind.CONST, (), {"value": float(value)}))

    # ------------------------------------------------------------------ binders -------------

    @overload
    def sum(self, binder: ElementExpr, body: Expr, *, over: SetExpr | None = None) -> Expr: ...

    @overload
    def sum(self, binder: SetExpr, body: Callable[[ElementExpr], Operand]) -> Expr: ...

    def sum(
        self,
        binder: ElementExpr | SetExpr,
        body: Expr | Callable[[ElementExpr], Operand],
        *,
        over: SetExpr | None = None,
    ) -> Expr:
        """``Σ`` over ``binder`` ranging over ``over`` (default: the binder's own set).

        One node regardless of instance size — the sum is *parametric* in its binder (R1).
        ``m.sum(A, lambda a: cost[a] * x[a])`` is shorthand for the same node: the function runs
        once, on a fresh symbol of ``A``, and is then dead.
        """
        if isinstance(binder, SetExpr):
            fn = _shorthand(body, over, "sum")
            symbol = binder.element()
            return self.sum(symbol, self._as_expr(fn(symbol)))
        if not isinstance(body, Expr):
            raise TypeMismatchError("sum(binder, body) takes an expression as its body")
        domain = self._binder_domain(binder, over, "a sum")
        closed = self._graph.abstract(body.node_id, binder.uid)
        return Expr(self._graph, self._graph.intern(NodeKind.SUM, (domain, closed)))

    @overload
    def forall(
        self,
        binder: ElementExpr,
        body: Body,
        *,
        over: SetExpr | None = None,
        name: str | None = None,
    ) -> Statement: ...

    @overload
    def forall(
        self, binder: SetExpr, body: Callable[[ElementExpr], Body], *, name: str | None = None
    ) -> Statement: ...

    @overload
    def forall(
        self, binder: SetExpr, body: None = None, *, name: str | None = None
    ) -> Callable[[Callable[[ElementExpr], Body]], Statement]: ...

    def forall(
        self,
        binder: ElementExpr | SetExpr,
        body: Body | Callable[[ElementExpr], Body] | None = None,
        *,
        over: SetExpr | None = None,
        name: str | None = None,
    ) -> Statement | Callable[[Callable[[ElementExpr], Body]], Statement]:
        """A constraint family: ``body`` holds for every ``binder`` in ``over``.

        Shorthand, the same node: ``m.forall(A, lambda a: x[a] <= cap[a], name="cap")`` builds
        the family; as a decorator, ``@m.forall(A, name="cap")`` over ``def _(a): return …``
        builds it **and adds it to the model**, returning the statement. The body is a relation,
        or — in a formulation — an indicator (:meth:`Expr.implies`).
        """
        if isinstance(binder, SetExpr):
            domain_set = binder
            if body is None:
                if over is not None:
                    raise TypeMismatchError("forall(set, …) takes no over=: filter the set")

                def declare(fn: Callable[[ElementExpr], Body]) -> Statement:
                    return self.add(self.forall(domain_set, fn, name=name))

                return declare
            fn = _shorthand(body, over, "forall")
            symbol = domain_set.element()
            return self.forall(symbol, fn(symbol), name=name)
        if not isinstance(body, RelExpr | IndicatorExpr):
            raise TypeMismatchError("forall(binder, body) takes a relation as its body")
        domain = self._binder_domain(binder, over, "a constraint family")
        _require_constraint_body(self._graph, body)
        closed = self._graph.abstract(body.node_id, binder.uid)
        attrs = {"name": name} if name is not None else None
        node = self._graph.intern(NodeKind.CONSTRAINT_FAM, (domain, closed), attrs)
        return Statement(self._graph, node)

    def _binder_domain(self, binder: ElementExpr, over: SetExpr | None, role: str) -> NodeId:
        binder.require_free(f"the binder of {role}")
        if over is None:
            return binder.set_id
        if not traces_to(self._graph, over.node_id, binder.set_id):
            raise TypeMismatchError(f"the binder of {role} does not range over the given set")
        return over.node_id

    # ------------------------------------------------------------------ statements ----------

    @overload
    def add(self, item: StructureCall[S], *, name: str | None = None) -> S: ...

    @overload
    def add(self, item: Statement | Body, *, name: str | None = None) -> Statement: ...

    def add(
        self, item: StructureCall[Any] | Statement | Body, *, name: str | None = None
    ) -> object:
        """Add a constraint, a constraint family, or a structure (§7.4) to the model.

        A structure call — ``NetworkFlow(nodes=N, arcs=A, flow=x)`` — is spliced in as an
        instance, and its handle returned. What the call gives is substituted: an input reads
        the set, parameter or number given; a port reads the variable (or, if scalar, the
        expression) given, so the model never holds a duplicate of it. What it omits is exposed:
        an input becomes the instance's own data leaf, named ``<name>.<input>``, and a port a
        variable of the instance, read off the handle. ``name`` is optional for either: an
        unnamed constraint is numbered, an unnamed instance named after its structure
        (``networkflow1``).
        """
        from einheit.form.structure import StructureCall

        if isinstance(item, StructureCall):
            instance, node, rows = attach_into(
                self, item, name if name is not None else self.auto_name(item)
            )
            self._constraints.append(node)
            self._constraints.extend(row.node_id for row in rows)
            return instance
        if isinstance(item, IndicatorExpr) or (
            isinstance(item, Statement) and _states_indicator(self._graph, item.node_id)
        ):
            raise TypeMismatchError(
                "an indicator is a formulation's statement; a model states an implication as "
                "Implication(lhs=…, rhs=…), which keeps a MIP formulation for a consumer that "
                "cannot enforce an indicator"
            )
        if isinstance(item, RelExpr):
            node = build_statement(self._graph, item, name)
        else:
            node = named_statement(self._graph, item.node_id, name)
            check_binder_hygiene(self._graph, (node,))
        self._constraints.append(node)
        return Statement(self._graph, node)

    def auto_name(self, call: StructureCall[Any], *, prefix: str = "") -> str:
        """The first free instance name ``<structure><k>`` (under ``prefix``, when nested)."""
        base = call.structure.__name__.lower()
        k = 1
        while f"{prefix}{base}{k}" in self._instances:
            k += 1
        return f"{base}{k}"

    def minimize(
        self, expr: Expr, *, priority: int | None = None, weight: float = 1.0
    ) -> Statement:
        """Minimize ``expr``.

        Without ``priority`` this states the model's one objective, replacing every objective
        stated before. With ``priority`` it adds ``weight * expr`` to that objective level:
        levels are optimized lexicographically, highest priority first, each with the levels
        above it held at their optima, and the objectives of one level are summed by weight.
        """
        return self._objective_stmt(expr, "min", priority, weight)

    def maximize(
        self, expr: Expr, *, priority: int | None = None, weight: float = 1.0
    ) -> Statement:
        """Maximize ``expr``; ``priority`` and ``weight`` as for :meth:`minimize`."""
        return self._objective_stmt(expr, "max", priority, weight)

    def _objective_stmt(
        self, expr: Expr, sense: Sense, priority: int | None, weight: float
    ) -> Statement:
        attrs: dict[str, AttrValue] = {"sense": sense}
        if priority is None:
            if weight != 1.0:
                raise TypeMismatchError("a weight needs a priority: weights sum within a level")
            self._objectives.clear()
        else:
            attrs["priority"] = int(priority)
            attrs["weight"] = float(weight)
        node = self._graph.intern(NodeKind.OBJECTIVE, (expr.node_id,), attrs)
        check_binder_hygiene(self._graph, (node,))
        _check_objective_signs(self._graph, node)
        self._objectives.append(node)
        return Statement(self._graph, node)

    # ------------------------------------------------------------------ the artifact --------

    @property
    def roots(self) -> tuple[NodeId, ...]:
        """The statement roots, in a fixed order: constraints and attachments as added, then the
        objectives as stated."""
        return (*self._constraints, *self._objectives)

    def fingerprint(self) -> str:
        """The model's content hash — identical for alpha-equivalent models (§3.2).

        The SHA-256 of the canonical body of :meth:`to_bytes`: the same value the file's header
        carries and a reader verifies.
        """
        return codec.fingerprint(self._graph, self.roots)

    def canonical_text(self) -> str:
        """The JSON twin of the model file — the human-readable form of the artifact (§8.3)."""
        return codec.encode_model_json(self._graph, self.roots)

    def to_bytes(self) -> bytes:
        """The canonical model file: byte-identical for alpha-equivalent models (§8)."""
        return codec.encode_model(self._graph, self.roots)

    def to_json(self) -> str:
        """The JSON twin of :meth:`to_bytes`; reads back to the same model."""
        return codec.encode_model_json(self._graph, self.roots)

    def save(self, path: str | Path) -> None:
        """Write the model file — or its JSON twin when the path ends in ``.json``."""
        target = Path(path)
        if target.suffix == ".json":
            target.write_text(self.to_json(), encoding="utf-8")
        else:
            target.write_bytes(self.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes, *, name: str = "model") -> Model:
        """Read a canonical model file; raises :class:`~einheit.form.codec.ArtifactError`."""
        return cls._from_graph(*codec.decode_model(data), name=name)

    @classmethod
    def from_json(cls, text: str, *, name: str = "model") -> Model:
        """Read a model file's JSON twin."""
        return cls._from_graph(*codec.decode_model_json(text), name=name)

    @classmethod
    def load(cls, path: str | Path, *, name: str | None = None) -> Model:
        """Read a model file, or its twin when the path ends in ``.json``."""
        source = Path(path)
        label = name if name is not None else source.name.split(".")[0]
        if source.suffix == ".json":
            return cls.from_json(source.read_text(encoding="utf-8"), name=label)
        return cls.from_bytes(source.read_bytes(), name=label)

    @classmethod
    def _from_graph(cls, graph: Graph, roots: tuple[NodeId, ...], *, name: str) -> Model:
        model = cls(name)
        model._graph = graph
        for root in roots:
            if graph.node(root).kind is NodeKind.OBJECTIVE:
                if model._objectives and graph.node(root).get("priority") is None:
                    raise TypeMismatchError(
                        "a model has one objective unless each states a priority; the file roots "
                        "two without one"
                    )
                model._objectives.append(root)
            else:
                model._constraints.append(root)
        for node_id in graph.reachable(roots):
            node = graph.node(node_id)
            if node.kind is NodeKind.STRUCT_ATTACH:
                model._instances.add(node.str_attr("name"))
            if node.kind in _DECLARATIONS:
                owner = model._declared.setdefault(node.str_attr("name"), node_id)
                if owner != node_id:
                    raise NameCollisionError(f"the file declares {node.str_attr('name')!r} twice")
        return model

    def check(self) -> None:
        """Re-validate binder hygiene across every root."""
        check_binder_hygiene(self._graph, self.roots)

    # ------------------------------------------------------------------ data ----------------

    def demand(self) -> DataDemand:
        """What data this model needs — the static answer, before any data exists (§6.1)."""
        return analyze_demand(self._graph, self.roots)

    def check_data(
        self,
        data: Mapping[str, object],
        *,
        mode: BindMode = "demand",
        select: Selection | None = None,
        enforces: Collection[str] = (),
    ) -> DataGapReport:
        """The gap report for ``data``, without raising — model → report → fetch → re-bind."""
        return check_data(
            self._graph, self.roots, data, mode=mode, select=select, enforces=enforces
        )

    def bind(
        self,
        data: Mapping[str, object],
        *,
        mode: BindMode = "demand",
        select: Selection | None = None,
        enforces: Collection[str] = (),
    ) -> Instance:
        """Bind ``data`` and expand the model; raise :class:`DataGapError` on any gap (§6.2).

        ``mode="demand"`` (the default) requires only the parameter entries the statements touch
        under the chosen realizations; ``mode="strict"`` requires every parameter any realization
        reads, over its whole index set (§6.3). ``select`` maps an attached instance's name to
        the formulation it is flattened with; an instance it does not name takes its default.
        ``enforces`` names what the solver the flat model is for enforces natively
        (``("indicator",)``); without it no formulation stating an indicator is picked.
        """
        return bind(self._graph, self.roots, data, mode=mode, select=select, enforces=enforces)

    def problem(
        self,
        data: Mapping[str, object],
        *,
        select: Selection | None = None,
        mode: BindMode = "demand",
        solver: str = "einheit.mip",
        settings: Mapping[str, bool | int | float | str] | None = None,
        required: bool = False,
        version: str | None = None,
    ) -> Problem:
        """Bind ``data`` for a solver: the problem ``einheit.solve`` solves — see
        :func:`einheit.form.problem.problem`."""
        from einheit.form.problem import problem

        return problem(
            self,
            data,
            select=select,
            mode=mode,
            solver=solver,
            settings=settings,
            required=required,
            version=version,
        )

    # ------------------------------------------------------------------ internals -----------

    def _declare(
        self, name: str, kind: NodeKind, children: tuple[NodeId, ...], attrs: dict[str, AttrValue]
    ) -> NodeId:
        node = self._graph.intern(kind, children, attrs)
        owner = self._declared.setdefault(name, node)
        if owner != node:
            raise NameCollisionError(
                f"{name!r} is already declared as a {self._graph.node(owner).kind}; instance data "
                "is keyed by name, so a name must identify one declaration"
            )
        return node

    def _require_closed(self, expr: SetExpr | Expr, role: str) -> None:
        if free_symbols(self._graph, (expr.node_id,)):
            raise BinderHygieneError(
                f"{role} depends on a binder symbol; a declaration must mean the same thing "
                "everywhere it is used, so it cannot vary with an enclosing sum or family"
            )

    def _as_expr(self, value: Operand) -> Expr:
        if isinstance(value, Expr):
            return value
        return self.const(float(value))


def named_statement(graph: Graph, node: NodeId, name: str | None) -> NodeId:
    """``node`` (a constraint or family) carrying ``name``: an unnamed statement takes it, one
    already named the same is kept, and one named otherwise is refused — a name picked at
    construction and another at ``add`` cannot both be meant."""
    if name is None:
        return node
    statement = graph.node(node)
    existing = statement.get("name")
    if existing == name:
        return node
    if existing is not None:
        raise TypeMismatchError(
            f"this statement is already named {existing!r}; add it without a name, or build it "
            f"with name={name!r}"
        )
    attrs: dict[str, AttrValue] = dict(statement.attrs)
    attrs["name"] = name
    return graph.intern(statement.kind, statement.children, attrs)


def build_statement(graph: Graph, rel: Body, name: str | None) -> NodeId:
    """A ``Constraint`` over ``rel``, validated: a non-strict relation of scalars, or an indicator
    of one, closed."""
    _require_constraint_body(graph, rel)
    attrs = {"name": name} if name is not None else None
    node = graph.intern(NodeKind.CONSTRAINT, (rel.node_id,), attrs)
    check_binder_hygiene(graph, (node,))
    return node


def attach_into(
    model: Model, call: StructureCall[S], name: str
) -> tuple[S, NodeId, list[Statement]]:
    """Splice the structure ``call`` names into ``model``'s graph as instance ``name``.

    Returns the instance handle, its ``StructAttach`` node, and the rows the caller adds where the
    attachment lives (the model, or an enclosing formulation): a given port's declared bounds,
    where its argument can reach past them.
    """
    from einheit.form.structure import Template, bind_arguments, handles_for, splice
    from einheit.form.structure import (
        _instance as make_instance,  # pyright: ignore[reportPrivateUsage]
    )

    structure = call.structure
    template = getattr(structure, "__template__", None)
    if not isinstance(template, Template):
        raise TypeMismatchError("add() takes a structure call such as NetworkFlow(...)")
    if name in model._instances:  # pyright: ignore[reportPrivateUsage]
        raise NameCollisionError(
            f"an instance named {name!r} is already attached; a selection names instances, so "
            "each needs its own name"
        )
    model._instances.add(name)  # pyright: ignore[reportPrivateUsage]
    graph = model.graph
    binding = bind_arguments(template, graph, name, call.args)
    parts = template.graph.node(template.decl).children
    copied = splice(
        template.graph, parts, graph, name, binding.replace, binding.inline, binding.substitute
    )
    # A given port is not the instance's own: the model's variable or expression stands in.
    ports = [copied[p] for n, p in template.ports.items() if n not in binding.ports]
    forms = [copied[f] for f in template.formulations.values()]
    refs = [copied[r] for r in template.references]
    # The arguments, last: one per given port (in declaration order), then one per input — the
    # node that stands for the input in this model: the argument given, the instance's own leaf,
    # or an inlined scalar. They are what an algorithm reads the instance through (§7.6).
    port_arguments = list(binding.arguments.values())
    arguments = [binding.inline.get(leaf, copied[leaf]) for leaf in template.inputs.values()]
    attrs: dict[str, AttrValue] = {
        "name": name,
        "struct": template.name,
        "ports": tuple(binding.arguments),
        "inputs": tuple(template.inputs),
    }
    node = graph.intern(
        NodeKind.STRUCT_ATTACH, (*ports, *forms, *refs, *port_arguments, *arguments), attrs
    )
    for decl in graph.reachable((node,)):
        found = graph.node(decl)
        if found.kind in _DECLARATIONS:
            owner = model._declared.setdefault(found.str_attr("name"), decl)  # pyright: ignore[reportPrivateUsage]
            if owner != decl:
                raise NameCollisionError(
                    f"attaching {name!r} declares {found.str_attr('name')!r}, which the model "
                    "already declares"
                )
    handles = handles_for(template, graph, copied, binding.inline, binding.ports)
    return make_instance(structure, handles), node, _port_bounds(model, name, binding)


def _port_bounds(model: Model, instance: str, binding: Binding) -> list[Statement]:
    """A given port's declared bounds, as rows, where its argument can reach past them."""
    rows: list[Statement] = []
    for bound in binding.bounds:
        label = f"{instance}.{bound.port}"
        arg = bound.argument
        for side, value in (("lb", bound.lb), ("ub", bound.ub)):
            if value is None:
                continue
            if isinstance(arg, VarRef):
                assert bound.index is not None
                e = SetExpr(model.graph, bound.index).element()
                body = arg[e] >= value if side == "lb" else arg[e] <= value
                rows.append(model.forall(e, body, name=f"{label}.{side}"))
            else:
                rel = arg >= value if side == "lb" else arg <= value
                rows.append(
                    Statement(model.graph, build_statement(model.graph, rel, f"{label}.{side}"))
                )
    return rows


def _shorthand(body: object, over: SetExpr | None, what: str) -> Callable[[ElementExpr], Any]:
    """The function of ``m.<what>(set, fn)`` shorthand — refusing the explicit form's ``over=``."""
    if over is not None:
        raise TypeMismatchError(f"{what}(set, fn) takes no over=: give the filtered set instead")
    if isinstance(body, Symbolic) or not callable(body):
        raise TypeMismatchError(
            f"{what}(set, …) takes a function of the set's element; "
            f"{what}(binder, …) takes an expression"
        )
    return cast("Callable[[ElementExpr], Any]", body)


def _reaches(graph: Graph, root: NodeId, kind: NodeKind) -> bool:
    return any(graph.node(n).kind is kind for n in graph.reachable((root,)))


def _require_constraint_body(graph: Graph, body: Body) -> None:
    """A constraint's body: a relation, or an indicator whose relation is one."""
    _require_constraint_rel(graph, body.relation if isinstance(body, IndicatorExpr) else body)


def _require_constraint_rel(graph: Graph, rel: RelExpr) -> None:
    """A constraint relates two scalar expressions by ``≤``, ``≥`` or ``=``."""
    node = graph.node(rel.node_id)
    op = node.str_attr("op")
    if op not in _CONSTRAINT_OPS:
        raise TypeMismatchError(
            f"a constraint cannot state the strict relation {op!r}: a strict inequality has no "
            "closed feasible region; use <=, >= or =="
        )
    if any(graph.node(child).kind in ELEMENT_KINDS for child in node.children):
        raise TypeMismatchError(
            "a constraint relates scalar expressions; an element comparison belongs in a "
            "filter predicate (`set.where(...)`)"
        )


# ---------------------------------------------------------------------- construction checks --


def _states_indicator(graph: Graph, statement: NodeId) -> bool:
    """Whether ``statement`` (a constraint or a family) has an indicator as its body."""
    node = graph.node(statement)
    body = {NodeKind.CONSTRAINT: 0, NodeKind.CONSTRAINT_FAM: 1}.get(node.kind)
    return body is not None and graph.node(node.children[body]).kind is NodeKind.INDICATOR


def _check_objective_signs(graph: Graph, objective: NodeId) -> None:
    """Refuse an objective whose *constant* coefficient on a cost port has the wrong sign.

    A ``min`` port must be pushed down (coefficient ≥ 0 when minimizing, ≤ 0 when maximizing), a
    ``max`` port up. The walk follows constant coefficients through ``+``, ``-``, negation,
    scaling and sums, so the error lands on the line that wrote the objective; a coefficient that
    depends on data is judged by bind, once it is a number.
    """
    node = graph.node(objective)
    weight = node.get("weight")
    positive = not isinstance(weight, (int, float)) or weight >= 0
    minimizing = (node.str_attr("sense") == "min") == positive
    for port, signs in _port_signs(graph, node.children[0]).items():
        decl = graph.node(port)
        port_sense = "max" if decl.get("sense") == "max" else "min"
        need = 1 if (port_sense == "min") == minimizing else -1
        if -need in signs:
            name = decl.str_attr("name")
            direction, side = ("up", "above") if port_sense == "min" else ("down", "below")
            raise CostPortSignError(
                f"the objective pushes cost port {name!r} {direction}: a {port_sense!r} port only "
                f"bounds its cost from {side}, so this objective would not make it tight — flip "
                "the coefficient's sign or the port's sense"
            )


def _port_signs(graph: Graph, root: NodeId) -> dict[NodeId, set[int]]:
    """For each cost port in the expression, the signs its constant coefficients carry."""
    found: dict[NodeId, set[int]] = {}
    stack: list[tuple[NodeId, int]] = [(root, 1)]
    while stack:
        node_id, sign = stack.pop()
        node = graph.node(node_id)
        if node.kind is NodeKind.VAR_ACCESS:
            decl = graph.node(node.children[0])
            if decl.kind is NodeKind.PORT and decl.get("port_kind") == "cost":
                found.setdefault(node.children[0], set()).add(sign)
        elif node.kind is NodeKind.SUM:
            stack.append((node.children[1], sign))
        elif node.kind is NodeKind.ARITH:
            op = node.str_attr("op")
            if op == "add":
                stack.extend((child, sign) for child in node.children)
            elif op == "sub":
                stack.append((node.children[0], sign))
                stack.append((node.children[1], -sign))
            elif op == "neg":
                stack.append((node.children[0], -sign))
            elif op in ("mul", "div"):
                left, right = node.children
                right_sign = _constant_sign(graph, right)
                if right_sign is not None:
                    stack.append((left, sign * right_sign))
                left_sign = _constant_sign(graph, left)
                if op == "mul" and left_sign is not None:
                    stack.append((right, sign * left_sign))
    return found


def _constant_sign(graph: Graph, node_id: NodeId) -> int | None:
    node = graph.node(node_id)
    if node.kind is NodeKind.CONST:
        value = node.attr("value")
        if isinstance(value, int | float) and not isinstance(value, bool):
            return 1 if value > 0 else -1 if value < 0 else 0
    return None
