"""Structures — the module system (§7): reusable components with interchangeable realizations.

A **structure** declares its *inputs* (sets and parameters it reads), its *ports* (variables a
parent may couple through, including epigraph cost ports), and one or more **formulations** —
MIP encodings of the same meaning. Every structure carries at least one formulation (R5); a
formulation is a guaranteed, solvable fallback for anything else attached later.

::

    class NetworkFlow(Structure):
        nodes = Input.set()
        arcs = Input.subset(tail="nodes", head="nodes")
        cost = Input.param("arcs")
        balance = Input.param("nodes")
        flow = Port.var("arcs")
        total = Port.cost()

        @formulation(default=True)
        def arc_based(self, f: Formulation) -> None:
            n, a = self.nodes.element(), self.arcs.element()
            ...
            f.charge(self.total, f.sum(a, self.cost[a] * self.flow[a]))

**Declaration is tracing.** When the class is created, each formulation body runs exactly once,
against symbolic inputs in the structure's own graph, and what it builds is a DAG fragment; the
Python function is then dead (§5.3, R6). ``Structure.declaration()`` is that template: a
``StructDecl`` over the inputs, the ports and one ``Formulation`` per realization.

**A structure call is a value, and adding it splices it.** ``NetworkFlow(nodes=N, arcs=A, flow=x)``
is a :class:`StructureCall`; ``m.add(call, name="freight")`` copies the template into the parent
graph with every name the structure owns prefixed by the instance (``freight.arc_based.y``).
**Given means substituted:** an input or a port given an argument is replaced by it wherever the
structure reads it, so the structure reads the model's own sets, parameters and variables and
duplicates none of them — the structure's demands *become* the parent's demands, and bind needs no
second scope. **Omitted means exposed:** an input left unbound becomes the instance's own data leaf
(``freight.cost``), a port left unbound a variable of the instance (``freight.total``), read off
the handle ``add`` returns. The result is one ``StructAttach`` holding the instance's own ports and
all its formulations, still unselected: that is the hyper-model, and a selection picks one
realization per instance when it is bound.

**Coupling is only through ports.** A formulation's internal variables and statements are private
to it (§7.3). Structures have no objective: a cost is a ``Port.cost()`` the formulation
``charge``s, and the root objective composes the cost ports it wants (§7.5).

**Applicability and algorithms (§7.6).** ``@formulation(when=...)`` states when a non-default
formulation is preferred, as predicates over the inputs' data — ``card(self.points) >= 20`` — which
are DAG nodes like everything else, never Python. ``Algorithm("einheit.knapsack_dp")`` and
``Cuts("einheit.knapsack_cover")`` reference registered algorithms by namespaced id, and
``f.lazy(id)`` makes a separator part of a formulation's definition. A reference serializes as its
id and its predicates; whoever cannot resolve it still holds the default formulation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, Self, TypeVar, cast, overload

from einheit.form.errors import SchemaError, TypeMismatchError
from einheit.form.graph import Graph, free_symbols
from einheit.form.kinds import NodeKind
from einheit.form.node import AttrValue, NodeId
from einheit.form.symbolic import ElementExpr, Expr, ParamRef, SetExpr, VarRef, traces_to

if TYPE_CHECKING:
    import random

    from einheit.form.model import Body, Model, ParamDType, Statement, VarType
    from einheit.form.symbolic import RelExpr

__all__ = [
    "Algorithm",
    "Cuts",
    "Formulation",
    "Input",
    "Port",
    "Structure",
    "StructureCall",
    "Template",
    "card",
    "formulation",
    "splice",
]

H = TypeVar("H")
S = TypeVar("S", bound="Structure")


# ---------------------------------------------------------------------- the descriptors ------


class _Member(Generic[H]):
    """A declared input or port. Read on a structure instance, it is that instance's handle."""

    name: str = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @overload
    def __get__(self, instance: None, owner: type) -> Self: ...

    @overload
    def __get__(self, instance: object, owner: type) -> H: ...

    def __get__(self, instance: object | None, owner: type) -> Self | H:
        if instance is None:
            return self
        handles = cast("dict[str, object]", instance.__dict__["_handles"])
        return cast("H", handles[self.name])


@dataclass(eq=False)
class _SetInput(_Member[SetExpr]):
    parent: str | None = None
    axes: tuple[tuple[str, str], ...] = ()


@dataclass(eq=False)
class _ParamInput(_Member[ParamRef]):
    index: str
    default: float | None
    dtype: str
    optional: bool = False


@dataclass(eq=False)
class _ScalarInput(_Member[Expr]):
    default: float | None
    dtype: str
    optional: bool = False


@dataclass(eq=False)
class _VarPort(_Member[VarRef]):
    index: str
    lb: float
    ub: float
    vtype: str
    cost: Literal["min", "max"] | None = None


@dataclass(eq=False)
class _ScalarPort(_Member[Expr]):
    lb: float
    ub: float
    vtype: str
    cost: Literal["min", "max"] | None


class Input:
    """Factories for a structure's inputs — the data it reads, bound at attachment."""

    @staticmethod
    def set() -> _SetInput:
        """A set input."""
        return _SetInput()

    @staticmethod
    def subset(parent: str | None = None, **axes: str) -> _SetInput:
        """A subset input: of the input named ``parent``, or of a product of set inputs by axis
        (``Input.subset(tail="nodes", head="nodes")``) — members carry those axes."""
        if (parent is None) == (not axes):
            raise SchemaError("a subset input names either its parent or its product's axes")
        return _SetInput(parent=parent, axes=tuple(axes.items()))

    @staticmethod
    def param(
        index: str, *, default: float | None = None, dtype: str = "real", optional: bool = False
    ) -> _ParamInput:
        """A parameter input over the set input named ``index``. An ``optional`` one may be absent:
        a formulation that reads it is then not eligible (a big-M bound is the classic case)."""
        return _ParamInput(index=index, default=default, dtype=dtype, optional=optional)

    @staticmethod
    def scalar(
        *, default: float | None = None, dtype: str = "real", optional: bool = False
    ) -> _ScalarInput:
        """A scalar parameter input; at attachment it may also be given a number or an
        expression over the parent's parameters. An ``optional`` one may be absent, which makes
        the formulations that read it ineligible."""
        return _ScalarInput(default=default, dtype=dtype, optional=optional)


class Port:
    """Factories for a structure's ports — the only variables a parent may couple through."""

    @staticmethod
    def var(index: str, *, lb: float = 0.0, ub: float = math.inf, vtype: str = "cont") -> _VarPort:
        """A port variable over the set input named ``index``."""
        return _VarPort(index=index, lb=lb, ub=ub, vtype=vtype)

    @staticmethod
    def scalar(*, lb: float = 0.0, ub: float = math.inf, vtype: str = "cont") -> _ScalarPort:
        """A scalar port variable."""
        return _ScalarPort(lb=lb, ub=ub, vtype=vtype, cost=None)

    @staticmethod
    @overload
    def cost(sense: Literal["min", "max"] = "min", *, index: None = None) -> _ScalarPort: ...

    @staticmethod
    @overload
    def cost(sense: Literal["min", "max"] = "min", *, index: str) -> _VarPort: ...

    @staticmethod
    def cost(
        sense: Literal["min", "max"] = "min", *, index: str | None = None
    ) -> _ScalarPort | _VarPort:
        """An **epigraph cost port** (§7.5): ``c`` with ``c ≥ cost`` (``sense="min"``) or
        ``c ≤ value`` (``"max"``), enforced by each formulation's :meth:`Formulation.charge`.
        It is tight exactly when the root objective pushes it the way its sense says.

        With ``index=`` (a set input's name) it is one epigraph per element — a cost per period,
        say — so a parent can weigh the elements apart; the sign check then applies per element.
        """
        if index is not None:
            return _VarPort(index=index, lb=-math.inf, ub=math.inf, vtype="cont", cost=sense)
        return _ScalarPort(lb=-math.inf, ub=math.inf, vtype="cont", cost=sense)


# ---------------------------------------------------------------------- formulations -------


#: A ``when=`` condition: called once at declaration with the structure's handles, it returns the
#: predicate (or predicates, all of which must hold) as data relations — DAG nodes, never Python.
When = Callable[[Any], "RelExpr | Sequence[RelExpr]"]


@dataclass(frozen=True)
class _FormulationMark:
    default: bool
    when: When | None
    relaxes: bool = False


def formulation(
    fn: Callable[[Any, Formulation], None] | None = None,
    *,
    default: bool = False,
    when: When | None = None,
    relaxes: bool = False,
) -> Any:
    """Mark a method as a formulation — a MIP encoding of the structure (§7.2).

    Usable bare (``@formulation``) or with arguments. At most one formulation is the ``default``
    (without one the first declared is); the default is the guaranteed fallback, so it has no
    ``when`` and no lazy cuts. ``when`` makes a formulation *preferred* whenever its predicates
    hold on the bound data: selection takes the first such formulation in declaration order.

    ``relaxes=True`` declares a bound rather than an encoding: the formulation's projection onto
    the ports contains the structure's. Selection never picks it unasked, a solve that uses it
    reports a ``bound``, and the harness checks the containment instead of equality. It is never
    the default and states no ``when``.
    """

    def mark(f: Callable[[Any, Formulation], None]) -> Callable[[Any, Formulation], None]:
        f.__dict__["__einheit_formulation__"] = _FormulationMark(default, when, relaxes)
        return f

    return mark(fn) if fn is not None else mark


@dataclass(frozen=True)
class _Reference:
    """A reference to a registered algorithm, declared on a structure."""

    id: str
    role: Literal["oracle", "cuts"]
    when: When | None
    version: str | None = None


def Algorithm(id: str, *, when: When | None = None, version: str | None = None) -> _Reference:
    """A registered algorithm that solves the structure given its port bounds (§7.6).

    It is used when its predicates hold and the registry resolves ``id`` at a version meeting
    ``version`` (``">=1.2, <2"``, ``"^1.0"``); otherwise the structure's formulations stand in, so
    an unresolvable reference costs nothing but speed.
    """
    _check_id(id)
    _check_version(id, version)
    return _Reference(id, "oracle", when, version)


def Cuts(id: str, *, when: When | None = None, version: str | None = None) -> _Reference:
    """A registered separator of valid inequalities over the ports (§11.6's ``@cuts``).

    Cuts strengthen whichever formulation is picked, inside a cutting-plane loop; being valid for
    the structure's projection, they are valid for every realization. ``version`` constrains the
    releases that may resolve it, as for :func:`Algorithm`.
    """
    _check_id(id)
    _check_version(id, version)
    return _Reference(id, "cuts", when, version)


def _check_version(id: str, version: str | None) -> None:
    from einheit.form.registry import check_requirement

    if version is None:
        return
    try:
        check_requirement(version)
    except SchemaError as error:
        raise SchemaError(f"{id}: {error}") from error


def _ref_attrs(id: str, role: str, version: str | None) -> dict[str, AttrValue]:
    attrs: dict[str, AttrValue] = {"id": id, "role": role}
    if version is not None:
        attrs["version"] = version
    return attrs


def _check_id(id: str) -> None:
    namespace, _, name = id.partition(".")
    if not namespace or not name:
        raise SchemaError(f"an algorithm id is namespaced, like 'einheit.knapsack_dp'; got {id!r}")


def card(members: SetExpr) -> Expr:
    """The number of members of ``members`` — ``Σ 1`` over the set, for ``when=`` predicates."""
    graph = members.graph
    one = graph.intern(NodeKind.CONST, (), {"value": 1.0})
    return Expr(graph, graph.intern(NodeKind.SUM, (members.node_id, one)))


class Formulation:
    """The builder a formulation body writes with: a model scoped to one realization.

    Everything it creates is private to the formulation: its variables and statements are named
    ``<formulation>.<name>`` in the template, and ``<instance>.<formulation>.<name>`` once
    attached. It has no objective (a cost goes through :meth:`charge`) and declares no data (an
    input belongs on the structure).
    """

    def __init__(self, template: Model, name: str) -> None:
        self._model = template
        self._name = name
        self.statements: list[NodeId] = []
        self.lazies: list[tuple[str, str | None]] = []
        self.pricers: list[tuple[str, str | None]] = []
        self.local_sets: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    def _local(self, name: str) -> str:
        return f"{self._name}.{name}"

    # -- expressions, delegated to the template model ----------------------------------------

    def const(self, value: float) -> Expr:
        return self._model.const(value)

    def unit(self) -> SetExpr:
        return self._model.unit()

    def productset(self, **axes: SetExpr) -> SetExpr:
        return self._model.productset(**axes)

    def union(self, *sets: SetExpr) -> SetExpr:
        return self._model.union(*sets)

    def intersect(self, *sets: SetExpr) -> SetExpr:
        return self._model.intersect(*sets)

    @overload
    def sum(self, binder: ElementExpr, body: Expr, *, over: SetExpr | None = None) -> Expr: ...

    @overload
    def sum(self, binder: SetExpr, body: Callable[[ElementExpr], Any]) -> Expr: ...

    def sum(
        self,
        binder: ElementExpr | SetExpr,
        body: Expr | Callable[[ElementExpr], Any],
        *,
        over: SetExpr | None = None,
    ) -> Expr:
        return self._model.sum(binder, body, over=over)  # pyright: ignore[reportCallIssue, reportArgumentType]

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
        """A constraint family, named under this formulation. As a decorator
        (``@f.forall(A, name="cap")``) it builds the family and adds it to the formulation."""
        local = self._local(name) if name is not None else None
        if isinstance(binder, SetExpr) and body is None:
            domain = binder

            def declare(fn: Callable[[ElementExpr], Body]) -> Statement:
                return self.add(self._model.forall(domain, fn, name=local))

            return declare
        return self._model.forall(binder, body, over=over, name=local)  # pyright: ignore[reportCallIssue, reportArgumentType]

    # -- private variables --------------------------------------------------------------------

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
        """A variable private to this formulation."""
        if index is None:
            return self._model.var(self._local(name), lb=lb, ub=ub, vtype=vtype)
        return self._model.var(self._local(name), index=index, lb=lb, ub=ub, vtype=vtype)

    # -- statements ---------------------------------------------------------------------------

    @overload
    def add(self, item: StructureCall[S], *, name: str | None = None) -> S: ...

    @overload
    def add(self, item: Statement | Body, *, name: str | None = None) -> Statement: ...

    def add(
        self, item: StructureCall[Any] | Statement | Body, *, name: str | None = None
    ) -> object:
        """Add a constraint, a family, or a structure (nesting, §10.1) to this formulation —
        never to the parent. A structure is spliced under ``<formulation>.<name>`` and its handle
        returned; an unnamed one is named after its structure. A constraint may be an indicator
        (``self.on.implies(self.row <= 0)``): the formulation is then picked only by a consumer
        that enforces indicators."""
        from einheit.form.model import Statement, attach_into, build_statement, named_statement

        if isinstance(item, StructureCall):
            chosen = (
                name if name is not None else self._model.auto_name(item, prefix=f"{self._name}.")
            )
            local = self._local(chosen)
            instance, node, rows = attach_into(self._model, item, local)
            self.statements.append(node)
            self.statements.extend(row.node_id for row in rows)
            return instance
        if isinstance(item, Statement):
            node = named_statement(
                self._model.graph, item.node_id, self._local(name) if name is not None else None
            )
        else:
            node = build_statement(
                self._model.graph, item, self._local(name) if name is not None else None
            )
        self.statements.append(node)
        return Statement(self._model.graph, node)

    def local_set(self, name: str, **axes: SetExpr) -> SetExpr:
        """A set this formulation owns: its members are generated while solving, by the pricing
        algorithm :meth:`price` names, and never supplied as data. With ``axes`` it is a subset of
        their product — how a generated member relates to the structure's own sets (a path's
        arcs, say). Its members' identities are the pricing algorithm's to choose."""
        parent = self._model.productset(**axes) if axes else None
        self.local_sets.append(name)
        return self._model.local_set(self._local(name), parent)

    def price(self, id: str, *, version: str | None = None) -> None:
        """Generate this formulation's local sets with pricing algorithm ``id``: given the duals
        of the formulation's rows in the linear relaxation, it returns members whose columns
        improve it (column generation). Such a formulation is picked only by a consumer that runs
        the column loop and resolves ``id``."""
        _check_id(id)
        _check_version(id, version)
        self.pricers.append((id, version))

    def lazy(self, id: str, *, version: str | None = None) -> None:
        """Make separator ``id`` part of this formulation: its statements alone are a relaxation,
        and the cuts the separator returns on integer points complete it (DFJ subtour
        elimination is the classic case). Such a formulation is picked only by a consumer that
        runs a cut loop and resolves ``id``."""
        _check_id(id)
        _check_version(id, version)
        self.lazies.append((id, version))

    def charge(
        self,
        port: Expr | VarRef,
        cost: Expr | float | Callable[[ElementExpr], Expr | float],
        *,
        name: str = "charge",
    ) -> Statement:
        """Enforce a cost port's epigraph: ``port ≥ cost`` for a ``min`` port, ``≤`` for ``max``.

        For an indexed cost port, ``cost`` is a function of the element, and the epigraph is a
        family over the port's set: ``f.charge(self.cost, lambda t: setup[t] * on[t])``.
        """
        graph = self._model.graph
        if isinstance(port, VarRef):
            decl = graph.node(port.node_id)
            if decl.kind is not NodeKind.PORT or decl.get("port_kind") != "cost":
                raise TypeMismatchError("charge() takes a cost port (Port.cost())")
            if not callable(cost) or isinstance(cost, Expr):
                raise TypeMismatchError(
                    "an indexed cost port is charged per element: pass a function of the element"
                )
            per_element = cost
            down = decl.get("sense") != "max"
            domain = SetExpr(graph, decl.children[0])
            return self.add(
                self.forall(
                    domain,
                    lambda t: port[t] >= per_element(t) if down else port[t] <= per_element(t),
                    name=name,
                )
            )
        sense = _cost_sense(graph, port)
        if sense is None or (callable(cost) and not isinstance(cost, Expr)):
            raise TypeMismatchError("charge() takes a scalar cost port and its cost expression")
        rel = port >= cost if sense == "min" else port <= cost
        return self.add(rel, name=name)

    # -- refused ------------------------------------------------------------------------------

    def minimize(self, expr: Expr) -> None:
        raise TypeMismatchError(
            "a structure has no objective — declare a Port.cost() and charge() it; the root "
            "objective composes the cost ports it wants (§7.5)"
        )

    maximize = minimize

    def param(self, *args: object, **kwargs: object) -> None:
        raise TypeMismatchError("a formulation declares no data; add an Input to the structure")

    set = param
    subset = param


def _cost_sense(graph: Graph, port: Expr) -> Literal["min", "max"] | None:
    node = graph.node(port.node_id)
    if node.kind is not NodeKind.VAR_ACCESS:
        return None
    decl = graph.node(node.children[0])
    if decl.kind is not NodeKind.PORT or decl.get("port_kind") != "cost":
        return None
    return "max" if decl.get("sense") == "max" else "min"


# ---------------------------------------------------------------------- the template -------


@dataclass
class Template:
    """A structure traced into its own graph: its declaration and where each part lives."""

    name: str
    model: Model
    inputs: dict[str, NodeId]
    """Input name → its data leaf in the template (``SetDecl``/``SetSubset``/``ParamDecl``)."""
    input_specs: dict[str, _Member[Any]]
    ports: dict[str, NodeId]
    port_specs: dict[str, _Member[Any]]
    formulations: dict[str, NodeId]
    default: str
    decl: NodeId
    references: list[NodeId] = field(default_factory=lambda: list[NodeId]())
    """The structure's ``AlgorithmRef``s (oracles and cut generators), in declaration order."""
    named_references: dict[str, NodeId] = field(default_factory=lambda: dict[str, NodeId]())
    """Each reference by the class attribute that declares it, which a subclass overrides."""

    @property
    def graph(self) -> Graph:
        return self.model.graph


@dataclass(frozen=True, slots=True)
class StructureCall(Generic[S]):
    """A structure applied to arguments — a value; ``model.add`` splices it into the model.

    ``args`` maps input and port names to what is given for them. What is given is substituted;
    what is omitted is exposed (an input as the instance's data, a port as its variable).
    """

    structure: type[S]
    args: Mapping[str, object]


class Structure:
    """Base class of every structure. Subclass it; calling it builds a :class:`StructureCall`."""

    __template__: ClassVar[Template]
    sample: ClassVar[Callable[..., dict[str, object]]]
    """An instance generator, ``sample(rng, **options)``, for a structure that offers one: every
    structure of the core library does, and one defined in Python may."""

    def __new__(cls, **args: object) -> StructureCall[Self]:  # pyright: ignore[reportInconsistentConstructor]
        """``NetworkFlow(nodes=N, arcs=A, flow=x)`` is a call, not an instance: ``model.add``
        splices it and returns the instance's handle."""
        return StructureCall(cls, dict(args))

    def __init_subclass__(cls, core: str | None = None, **kwargs: object) -> None:
        """``class Knapsack(Structure, core="Knapsack")`` is the core library's structure of
        that name: its template is the one the core builds, its inputs and ports are read off it,
        and a subclass adds to it as to any structure."""
        super().__init_subclass__(**kwargs)
        if core is not None:
            cls.__core__ = core
            cls.__template__ = _from_core(cls, core)
        else:
            cls.__template__ = _trace(cls)

    @classmethod
    def formulations(cls) -> tuple[str, ...]:
        """The names of this structure's formulations, the default first."""
        t = cls.__template__
        return (t.default, *(n for n in t.formulations if n != t.default))

    def promise(self, m: Model) -> None:
        """State in ``m`` what this instance's inputs promise about its ports: facts the caller's
        model keeps, stated by no formulation.

        A big-M bound is the classic case: ``bound`` promises ``row ≤ bound`` wherever the
        implication is off, and a formulation that relies on it is exact only where it holds.
        :func:`~einheit.form.verify.verify_realizations` calls it on its instance handle, so every
        formulation's model states the promise and realizations are compared where it holds.
        Nothing by default.
        """

    @classmethod
    def declaration(cls) -> tuple[Graph, NodeId]:
        """The structure on its own: the ``StructDecl`` in its template graph."""
        return cls.__template__.graph, cls.__template__.decl

    @classmethod
    def to_bytes(cls) -> bytes:
        """The structure's own canonical file — interface plus one fragment per formulation."""
        from einheit.form.codec import encode_model

        return encode_model(cls.__template__.graph, (cls.__template__.decl,))


def _instance(cls: type[S], handles: dict[str, object]) -> S:
    obj = object.__new__(cls)
    obj.__dict__["_handles"] = handles
    return obj


def _trace(cls: type[Structure]) -> Template:
    from einheit.form.model import Model

    base = _core_base(cls)
    seed = _core_template(base.__core__, cls.__name__) if base is not None else None  # pyright: ignore[reportAttributeAccessIssue]
    model = seed.model if seed is not None else Model(cls.__name__)
    graph = model.graph
    inputs: dict[str, NodeId] = dict(seed.inputs) if seed is not None else {}
    input_specs: dict[str, _Member[Any]] = dict(seed.input_specs) if seed is not None else {}
    ports: dict[str, NodeId] = dict(seed.ports) if seed is not None else {}
    port_specs: dict[str, _Member[Any]] = dict(seed.port_specs) if seed is not None else {}
    handles: dict[str, object] = _template_handles(seed) if seed is not None else {}
    marked: list[tuple[str, Callable[[Any, Formulation], None], _FormulationMark]] = []
    references: dict[str, _Reference | NodeId] = (
        dict(seed.named_references) if seed is not None else {}
    )

    def set_input(ref: str, owner: str) -> SetExpr:
        handle = handles.get(ref)
        if not isinstance(handle, SetExpr):
            raise SchemaError(f"{cls.__name__}.{owner} names {ref!r}, which is not a set input")
        return handle

    for name, member in _declared_members(cls, base):
        if isinstance(member, _SetInput):
            if member.parent is not None:
                handle = model.subset(set_input(member.parent, name), name)
            elif member.axes:
                factors = {axis: set_input(ref, name) for axis, ref in member.axes}
                handle = model.subset(model.productset(**factors), name)
            else:
                handle = model.set(name)
            inputs[name], input_specs[name], handles[name] = handle.node_id, member, handle
        elif isinstance(member, _ParamInput):
            dtype = cast("ParamDType", member.dtype)
            ref = model.param(
                name,
                index=set_input(member.index, name),
                default=member.default,
                dtype=dtype,
                optional=member.optional,
            )
            inputs[name], input_specs[name], handles[name] = ref.node_id, member, ref
        elif isinstance(member, _ScalarInput):
            dtype = cast("ParamDType", member.dtype)
            expr = model.param(name, default=member.default, dtype=dtype, optional=member.optional)
            decl = graph.node(expr.node_id).children[0]
            inputs[name], input_specs[name], handles[name] = decl, member, expr
        elif isinstance(member, _VarPort):
            index = set_input(member.index, name)
            node = _port(
                graph, name, index.node_id, member.lb, member.ub, member.vtype, member.cost
            )
            ports[name], port_specs[name] = node, member
            handles[name] = VarRef(graph, node)
        elif isinstance(member, _ScalarPort):
            unit = model.unit().node_id
            node = _port(graph, name, unit, member.lb, member.ub, member.vtype, member.cost)
            ports[name], port_specs[name] = node, member
            handles[name] = VarRef(graph, node)[()]
        elif isinstance(member, _Reference):
            references[name] = member
        elif callable(member) and hasattr(member, "__dict__"):
            mark = cast("dict[str, object]", member.__dict__).get("__einheit_formulation__")
            if isinstance(mark, _FormulationMark):
                fn = cast("Callable[[Any, Formulation], None]", member)
                marked.append((name, fn, mark))

    # Every formulation by name, in declaration order: a core base's first, as their nodes, then
    # the ones declared here, as their bodies. A body named like an inherited formulation
    # replaces it in place, as a method overrides a base class's.
    inherited: dict[str, NodeId] = dict(seed.formulations) if seed is not None else {}
    ordered: dict[str, NodeId | tuple[Callable[[Any, Formulation], None], _FormulationMark]] = {
        **inherited
    }
    for name, fn, mark in marked:
        ordered[name] = (fn, mark)
    if not ordered:
        raise SchemaError(
            f"{cls.__name__} declares no formulation — every structure carries at least one MIP "
            "formulation, the fallback anything else it offers degrades to (R5)"
        )

    def flags(entry: NodeId | tuple[object, _FormulationMark]) -> tuple[bool, bool]:
        if isinstance(entry, tuple):
            return entry[1].default, entry[1].relaxes
        node = graph.node(entry)
        return node.get("default") is True, node.get("relaxes") is True

    defaults = [name for name, entry in ordered.items() if flags(entry)[0]]
    if len(defaults) > 1:
        raise SchemaError(f"{cls.__name__} marks {len(defaults)} formulations as the default")
    exact = [name for name, entry in ordered.items() if not flags(entry)[1]]
    if not exact:
        raise SchemaError(
            f"{cls.__name__} declares only relaxations — a structure needs one exact formulation"
        )
    default = defaults[0] if defaults else exact[0]

    view = _instance(cls, handles)
    formulations: dict[str, NodeId] = {}
    for name, entry in ordered.items():
        if not isinstance(entry, tuple):
            # An inherited formulation, marked the default exactly when it is the default here.
            node = graph.node(entry)
            attrs: dict[str, AttrValue] = dict(node.attrs)
            attrs.pop("default", None)
            if name == default:
                attrs["default"] = True
            formulations[name] = graph.intern(NodeKind.FORMULATION, node.children, attrs)
            continue
        fn, mark = entry
        builder = Formulation(model, name)
        fn(view, builder)
        if not builder.statements:
            raise SchemaError(f"{cls.__name__}.{name} states nothing")
        predicates = _predicates(graph, view, mark.when, f"{cls.__name__}.{name}")
        if name == default and (predicates or builder.lazies or mark.relaxes):
            raise SchemaError(
                f"{cls.__name__}.{name} is the default — picked whenever no when= preference "
                "holds — so it is exact, states no when= and needs no lazy cuts"
            )
        if mark.relaxes and predicates:
            raise SchemaError(
                f"{cls.__name__}.{name} is a relaxation, which selection never prefers — "
                "it states no when="
            )
        if bool(builder.local_sets) != bool(builder.pricers):
            raise SchemaError(
                f"{cls.__name__}.{name}: a local set is populated only by a pricing algorithm, "
                "so a formulation declares both (f.local_set and f.price) or neither"
            )
        if name == default and builder.pricers:
            raise SchemaError(
                f"{cls.__name__}.{name} is the default, which every consumer can realize — "
                "it generates no columns"
            )
        lazies = [
            *(
                graph.intern(NodeKind.ALGORITHM_REF, (), _ref_attrs(id, "lazy", version))
                for id, version in builder.lazies
            ),
            *(
                graph.intern(NodeKind.ALGORITHM_REF, (), _ref_attrs(id, "pricing", version))
                for id, version in builder.pricers
            ),
        ]
        traced: dict[str, AttrValue] = {"name": name}
        if name == default:
            traced["default"] = True
        if mark.relaxes:
            traced["relaxes"] = True
        children = (*builder.statements, *predicates, *lazies)
        formulations[name] = graph.intern(NodeKind.FORMULATION, children, traced)
    named = {
        name: ref
        if not isinstance(ref, _Reference)
        else graph.intern(
            NodeKind.ALGORITHM_REF,
            _predicates(graph, view, ref.when, f"{cls.__name__} {ref.id}"),
            _ref_attrs(ref.id, ref.role, ref.version),
        )
        for name, ref in references.items()
    }
    refs = list(named.values())
    decl = graph.intern(
        NodeKind.STRUCT_DECL,
        (*inputs.values(), *ports.values(), *formulations.values(), *refs),
        {"name": cls.__name__},
    )
    return Template(
        cls.__name__,
        model,
        inputs,
        input_specs,
        ports,
        port_specs,
        formulations,
        default,
        decl,
        refs,
        named,
    )


def _core_base(cls: type) -> type[Structure] | None:
    """The nearest class above ``cls`` that is a structure of the core library, if any."""
    for klass in cls.__mro__[1:]:
        if "__core__" in vars(klass):
            return cast("type[Structure]", klass)
    return None


_CORE_REFERENCES: dict[str, list[str]] = {}


def _core_template(core: str, name: str) -> Template:
    """The core library's structure ``core`` as a template named ``name``: read from its file,
    each input and port recovered as the declaration the Python surface writes."""
    from einheit.form import _core
    from einheit.form.codec import _producer, decode_model  # pyright: ignore[reportPrivateUsage]
    from einheit.form.model import _DECLARATIONS, Model  # pyright: ignore[reportPrivateUsage]

    if not _CORE_REFERENCES:
        _CORE_REFERENCES.update(_core.library_structures())
    if core not in _CORE_REFERENCES:
        raise SchemaError(f"the core library has no structure {core!r}")
    graph, roots = decode_model(_core.library_template(core, _producer()))
    (decl,) = roots
    model = Model(name)
    model._graph = graph  # pyright: ignore[reportPrivateUsage]
    for node_id in graph.reachable(roots):
        node = graph.node(node_id)
        if node.kind in _DECLARATIONS:
            model._declared.setdefault(node.str_attr("name"), node_id)  # pyright: ignore[reportPrivateUsage]
    inputs: dict[str, NodeId] = {}
    input_specs: dict[str, _Member[Any]] = {}
    ports: dict[str, NodeId] = {}
    port_specs: dict[str, _Member[Any]] = {}
    formulations: dict[str, NodeId] = {}
    refs: list[NodeId] = []
    default = ""
    for part in graph.node(decl).children:
        node = graph.node(part)
        if node.kind is NodeKind.FORMULATION:
            formulations[node.str_attr("name")] = part
            if node.get("default") is True:
                default = node.str_attr("name")
        elif node.kind is NodeKind.ALGORITHM_REF:
            refs.append(part)
        elif node.kind is NodeKind.PORT:
            ports[node.str_attr("name")] = part
            port_specs[node.str_attr("name")] = _port_spec(graph, part)
        else:
            inputs[node.str_attr("name")] = part
            input_specs[node.str_attr("name")] = _input_spec(graph, part)
    for member_name, spec in (*input_specs.items(), *port_specs.items()):
        spec.name = member_name
    return Template(
        name,
        model,
        inputs,
        input_specs,
        ports,
        port_specs,
        formulations,
        default,
        decl,
        refs,
        dict(zip(_CORE_REFERENCES[core], refs, strict=True)),
    )


def _is_unit(graph: Graph, node_id: NodeId) -> bool:
    node = graph.node(node_id)
    return node.kind is NodeKind.SET_PRODUCT and not node.children


def _constant(graph: Graph, node_id: NodeId) -> float:
    value = graph.node(node_id).attr("value")
    assert isinstance(value, int | float) and not isinstance(value, bool)
    return float(value)


def _input_spec(graph: Graph, leaf: NodeId) -> _Member[Any]:
    """The declaration an input's leaf was written from."""
    node = graph.node(leaf)
    if node.kind is NodeKind.SET_DECL:
        return _SetInput()
    if node.kind is NodeKind.SET_SUBSET:
        parent = graph.node(node.children[0])
        if parent.kind is NodeKind.SET_PRODUCT:
            names = parent.attr("axes")
            axes = tuple(str(a) for a in names) if isinstance(names, tuple) else ()
            factors = (graph.node(c).str_attr("name") for c in parent.children)
            return _SetInput(axes=tuple(zip(axes, factors, strict=True)))
        return _SetInput(parent=parent.str_attr("name"))
    index = node.children[0]
    default = _constant(graph, node.children[1]) if len(node.children) > 1 else None
    dtype = node.str_attr("dtype")
    optional = node.get("optional") is True
    if _is_unit(graph, index):
        return _ScalarInput(default=default, dtype=dtype, optional=optional)
    return _ParamInput(
        index=graph.node(index).str_attr("name"),
        default=default,
        dtype=dtype,
        optional=optional,
    )


def _port_spec(graph: Graph, port: NodeId) -> _Member[Any]:
    """The declaration a port was written from."""
    node = graph.node(port)
    sense = node.get("sense") if node.get("port_kind") == "cost" else None
    cost = cast("Literal['min', 'max'] | None", sense)
    lb, ub, vtype = _constant_attr(node, "lb"), _constant_attr(node, "ub"), node.str_attr("vtype")
    if _is_unit(graph, node.children[0]):
        return _ScalarPort(lb=lb, ub=ub, vtype=vtype, cost=cost)
    index = graph.node(node.children[0]).str_attr("name")
    return _VarPort(index=index, lb=lb, ub=ub, vtype=vtype, cost=cost)


def _constant_attr(node: object, name: str) -> float:
    return _float_attr(node, name)


def _template_handles(template: Template) -> dict[str, object]:
    """A template's inputs and ports as handles in its own graph, for a subclass's formulations
    and ``when=`` predicates."""
    copied = {node: node for node in (*template.inputs.values(), *template.ports.values())}
    return handles_for(template, template.graph, copied, {})


_HANDLE_TYPES: dict[type, str] = {
    _SetInput: "SetExpr",
    _ParamInput: "ParamRef",
    _ScalarInput: "Expr",
    _VarPort: "VarRef",
    _ScalarPort: "Expr",
}
"""The handle each kind of member reads as on an instance: what a library class annotates."""


def _from_core(cls: type[Structure], core: str) -> Template:
    """The core library's structure ``core`` as ``cls``'s template, its inputs and ports set on
    ``cls`` as descriptors, and a ``sample`` drawing from the core's sampler unless ``cls``
    defines one."""
    template = _core_template(core, cls.__name__)
    members = {**template.input_specs, **template.port_specs}
    # The class body annotates every input and port with its handle's type, which is what a
    # type checker reads; they must be the template's, kind for kind.
    annotated = cast("dict[str, object]", vars(cls).get("__annotations__", {}))
    expected = {name: _HANDLE_TYPES[type(spec)] for name, spec in members.items()}
    found = {name: str(kind) for name, kind in annotated.items()}
    if found != expected:
        raise SchemaError(
            f"{cls.__name__} annotates its handles as {found}; the core's {core} has {expected}"
        )
    for name, spec in members.items():
        if name in vars(cls):
            raise SchemaError(f"{cls.__name__}.{name} is the core structure's own")
        setattr(cls, name, spec)
    if "sample" not in vars(cls):

        def sample(rng: random.Random, **options: object) -> dict[str, object]:
            from einheit.form import _core

            return _core.library_sample(core, rng.getrandbits(64), options)

        sample.__doc__ = f"An instance of {core} drawn from ``rng``, by the core's sampler."
        cls.sample = staticmethod(sample)  # pyright: ignore[reportAttributeAccessIssue]
    return template


def _predicates(graph: Graph, view: object, when: When | None, owner: str) -> list[NodeId]:
    """Trace a ``when=`` into predicate nodes: closed data relations, no decision variable."""
    from einheit.form.symbolic import RelExpr

    if when is None:
        return []
    produced = cast("object", when(view))  # a user's lambda: typed only by convention
    items = cast("Sequence[object]", produced) if isinstance(produced, Sequence) else (produced,)
    nodes: list[NodeId] = []
    for item in items:
        if not isinstance(item, RelExpr) or item.graph is not graph:
            raise TypeMismatchError(f"{owner}'s when= must give relations over the inputs")
        if free_symbols(graph, (item.node_id,)):
            raise TypeMismatchError(f"{owner}'s when= cannot depend on a binder symbol")
        if any(graph.node(n).kind is NodeKind.VAR_ACCESS for n in graph.reachable((item.node_id,))):
            raise TypeMismatchError(
                f"{owner}'s when= reads a decision variable; applicability is decided by data"
            )
        nodes.append(item.node_id)
    return nodes


def _declared_members(cls: type, stop: type | None = None) -> list[tuple[str, object]]:
    """Inputs, ports and formulations in declaration order, base classes first — below
    ``stop`` (a core structure, whose own are already in its template) when it is given."""
    seen: dict[str, object] = {}
    above = set(stop.__mro__) if stop is not None else set[type]()
    for klass in reversed(cls.__mro__):
        if klass in above:
            continue
        for name, value in vars(klass).items():
            if name.startswith("__"):
                continue
            seen[name] = value
    return list(seen.items())


def _port(
    graph: Graph,
    name: str,
    index: NodeId,
    lb: float,
    ub: float,
    vtype: str,
    cost: Literal["min", "max"] | None,
) -> NodeId:
    attrs: dict[str, AttrValue] = {
        "name": name,
        "port_kind": "var" if cost is None else "cost",
        "vtype": vtype,
        "lb": float(lb),
        "ub": float(ub),
    }
    if cost is not None:
        attrs["sense"] = cost
    return graph.intern(NodeKind.PORT, (index,), attrs)


# ---------------------------------------------------------------------- splicing ------------


def splice(
    source: Graph,
    roots: Sequence[NodeId],
    target: Graph,
    instance: str,
    replace: Mapping[NodeId, NodeId],
    inline: Mapping[NodeId, NodeId],
    substitute: Mapping[NodeId, NodeId] | None = None,
) -> dict[NodeId, NodeId]:
    """Copy the sub-DAG under ``roots`` from ``source`` into ``target`` for one instance.

    ``replace`` maps an input's leaf, or a port given a variable, to the target node standing in
    for it; ``inline`` maps a scalar input's ``ParamDecl``, and ``substitute`` a scalar ``Port``, to
    a target *expression* that replaces every access to it. Every other name the structure owns is
    prefixed with ``instance``. Binder occurrences are de Bruijn indices and the fragments are
    closed, so they copy unchanged. The copy runs in the core.
    """
    return target.splice(source, roots, instance, replace, inline, substitute or {})


@dataclass
class Binding:
    """What an attachment's arguments do to the template, checked against its declared shape."""

    replace: dict[NodeId, NodeId] = field(default_factory=lambda: dict[NodeId, NodeId]())
    """An input's leaf, or a port given a variable, → the target node standing in for it."""
    inline: dict[NodeId, NodeId] = field(default_factory=lambda: dict[NodeId, NodeId]())
    """A scalar input's ``ParamDecl`` → the expression replacing every access to it."""
    substitute: dict[NodeId, NodeId] = field(default_factory=lambda: dict[NodeId, NodeId]())
    """A scalar port given an expression → that expression, replacing every access to it."""
    ports: dict[str, object] = field(default_factory=lambda: dict[str, object]())
    """A given port's name → its argument (a ``VarRef`` or an ``Expr``), in declaration order."""
    arguments: dict[str, NodeId] = field(default_factory=lambda: dict[str, NodeId]())
    """A given port's name → the node the ``StructAttach`` records as its argument."""
    bounds: list[PortBound] = field(default_factory=lambda: list[PortBound]())
    """The port bounds a given argument does not already imply — rows the caller adds."""


@dataclass(frozen=True)
class PortBound:
    """A given port's declared bounds, where its argument can reach past them."""

    port: str
    argument: VarRef | Expr
    index: NodeId | None
    """The port's index set in the target (``None`` for a scalar port)."""
    lb: float | None
    ub: float | None


def bind_arguments(
    template: Template, target: Graph, instance: str, args: Mapping[str, object]
) -> Binding:
    """Check an attachment's arguments and map each given input and port to what stands in for
    it. Given means substituted: nothing a structure is given is duplicated in the model."""
    unknown = sorted(set(args) - set(template.inputs) - set(template.ports))
    if unknown:
        raise TypeMismatchError(f"{template.name} has no input or port {', '.join(unknown)}")
    binding = Binding()
    replace, inline = binding.replace, binding.inline
    source = template.graph
    for name, spec in template.input_specs.items():
        if name not in args:
            continue
        arg = args[name]
        leaf = template.inputs[name]
        if isinstance(spec, _SetInput):
            if not isinstance(arg, SetExpr) or arg.graph is not target:
                raise TypeMismatchError(f"{template.name}.{name} takes a set of this model")
            _require_closed(target, arg.node_id, template.name, name)
            if spec.parent is not None or spec.axes:
                parent = splice(
                    source, (source.node(leaf).children[0],), target, instance, replace, inline
                )[source.node(leaf).children[0]]
                if not traces_to(target, arg.node_id, parent):
                    raise TypeMismatchError(
                        f"{template.name}.{name} must be a subset of its declared parent "
                        "(given the other set arguments)"
                    )
            replace[leaf] = arg.node_id
        elif isinstance(spec, _ParamInput):
            if not isinstance(arg, ParamRef) or arg.graph is not target:
                raise TypeMismatchError(f"{template.name}.{name} takes a parameter of this model")
            index = source.node(leaf).children[0]
            spliced = splice(source, (index,), target, instance, replace, inline)[index]
            if not traces_to(target, spliced, arg.index_set):
                raise TypeMismatchError(
                    f"{template.name}.{name}'s index set must cover the structure's "
                    f"{spec.index!r} (given the set arguments)"
                )
            if spec.dtype == "int" and target.node(arg.node_id).get("dtype") != "int":
                raise TypeMismatchError(f"{template.name}.{name} takes an int parameter")
            replace[leaf] = arg.node_id
        elif isinstance(spec, _ScalarInput):
            expr = _scalar_argument(target, arg, template.name, name)
            inline[leaf] = expr
    for name in template.port_specs:
        if name in args:
            _bind_port(template, target, instance, name, args[name], binding)
    return binding


def _bind_port(
    template: Template, target: Graph, instance: str, name: str, arg: object, binding: Binding
) -> None:
    """Substitute port ``name`` by ``arg``: a variable of the model, or (scalar) an expression."""
    source = template.graph
    port_id = template.ports[name]
    port = source.node(port_id)
    where = f"{template.name}.{name}"
    if port.get("port_kind") == "cost":
        raise TypeMismatchError(
            f"{where} is a cost port: it stays the instance's own, read off the handle, because "
            "the objective's sign check reads the port itself"
        )
    lb, ub = _float_attr(port, "lb"), _float_attr(port, "ub")
    integer = port.get("vtype") != "cont"
    index = port.children[0]
    scalar = source.node(index).kind is NodeKind.SET_PRODUCT and not source.node(index).children
    if isinstance(arg, VarRef):
        if arg.graph is not target:
            raise TypeMismatchError(f"{where} takes a variable of this model")
        spliced = splice(source, (index,), target, instance, binding.replace, binding.inline)[index]
        decl = target.node(arg.node_id)
        if decl.children[0] != spliced:
            raise TypeMismatchError(
                f"{where} is indexed over its own set: give a variable indexed over exactly that "
                "set (given the set arguments)"
            )
        if integer and decl.get("vtype") == "cont":
            raise TypeMismatchError(f"{where} is integer; it takes an integer variable")
        binding.replace[port_id] = arg.node_id
        binding.arguments[name] = arg.node_id
        low, high = _float_attr(decl, "lb"), _float_attr(decl, "ub")
        bound_index: NodeId | None = spliced
    elif isinstance(arg, Expr) and arg.graph is target:
        if not scalar:
            raise TypeMismatchError(f"{where} is indexed: it takes a variable of this model")
        if free_symbols(target, (arg.node_id,)):
            raise TypeMismatchError(f"{where} cannot depend on a binder symbol")
        if integer and not _integer_variable(target, arg.node_id):
            raise TypeMismatchError(f"{where} is integer; it takes an integer variable")
        from einheit.form.ranges import implied_range

        binding.substitute[port_id] = arg.node_id
        binding.arguments[name] = arg.node_id
        low, high = implied_range(target, arg.node_id)
        bound_index = None
    else:
        raise TypeMismatchError(
            f"{where} is a port: give it a variable of this model, or an expression if it is "
            "scalar, or leave it out to read it off the handle"
        )
    binding.ports[name] = arg
    need_lb = lb if lb > low else None
    need_ub = ub if ub < high else None
    if need_lb is not None or need_ub is not None:
        binding.bounds.append(PortBound(name, arg, bound_index, need_lb, need_ub))


def _float_attr(node: object, name: str) -> float:
    from einheit.form.node import Node

    assert isinstance(node, Node)
    value = node.attr(name)
    assert isinstance(value, int | float) and not isinstance(value, bool)
    return float(value)


def _integer_variable(graph: Graph, node_id: NodeId) -> bool:
    node = graph.node(node_id)
    if node.kind is not NodeKind.VAR_ACCESS:
        return False
    return graph.node(node.children[0]).get("vtype") in ("int", "bin")


def _scalar_argument(target: Graph, arg: object, structure: str, name: str) -> NodeId:
    from einheit.form.symbolic import Expr as ExprType

    if isinstance(arg, bool):
        raise TypeMismatchError(f"{structure}.{name} takes a number, not a bool")
    if isinstance(arg, int | float):
        return target.intern(NodeKind.CONST, (), {"value": float(arg)})
    if not isinstance(arg, ExprType) or arg.graph is not target:
        raise TypeMismatchError(f"{structure}.{name} takes a number or an expression")
    _require_closed(target, arg.node_id, structure, name)
    if any(target.node(n).kind is NodeKind.VAR_ACCESS for n in target.reachable((arg.node_id,))):
        raise TypeMismatchError(f"{structure}.{name} is data; it cannot read a decision variable")
    return arg.node_id


def _require_closed(graph: Graph, node: NodeId, structure: str, name: str) -> None:
    if free_symbols(graph, (node,)):
        raise TypeMismatchError(f"{structure}.{name} cannot depend on a binder symbol")


def handles_for(
    template: Template,
    target: Graph,
    copied: Mapping[NodeId, NodeId],
    inline: Mapping[NodeId, NodeId],
    given: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """The attached instance's handles: its inputs and ports in the parent's terms — a given
    port reads as its argument."""
    handles: dict[str, object] = {}
    for name, leaf in template.inputs.items():
        spec = template.input_specs[name]
        if isinstance(spec, _SetInput):
            handles[name] = SetExpr(target, copied[leaf])
        elif isinstance(spec, _ParamInput):
            handles[name] = ParamRef(target, copied[leaf])
        elif leaf in inline:
            handles[name] = Expr(target, inline[leaf])
        else:
            handles[name] = ParamRef(target, copied[leaf])[()]
    for name, port in template.ports.items():
        if given is not None and name in given:
            handles[name] = given[name]
            continue
        spec = template.port_specs[name]
        ref = VarRef(target, copied[port])
        handles[name] = ref[()] if isinstance(spec, _ScalarPort) else ref
    return handles
