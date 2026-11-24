"""The native core of einheit.form, built into ``einheit._einheit`` from ``crates/einheit-py``."""

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias, TypedDict

from einheit.form.data import Elem

FORMAT_VERSION: int
KINDS: list[str]

class Graph:
    """The core's model graph: the arena every model is interned in."""

    def __init__(self) -> None: ...
    def __len__(self) -> int: ...
    def _intern(
        self, kind: str, children: Sequence[int], attrs: Mapping[str, object] | None
    ) -> int: ...
    def _raw(self, node_id: int) -> tuple[str, tuple[int, ...], tuple[tuple[str, Any], ...]]: ...
    def fresh_uid(self) -> int: ...
    def _free_sym(self, uid: int) -> int: ...
    def _bound_sym(self, debruijn: int) -> int: ...
    def _abstract(self, body: int, uid: int) -> int: ...
    def _reachable(self, roots: Sequence[int]) -> list[int]: ...
    def _check_hygiene(self, roots: Sequence[int]) -> None: ...
    def _free_symbols(self, roots: Sequence[int]) -> set[int]: ...
    def _encode_body(self, roots: Sequence[int]) -> bytes: ...
    def _fingerprint(self, roots: Sequence[int]) -> str: ...
    def _encode_model(self, roots: Sequence[int], producer: str) -> bytes: ...
    def _model_json(self, roots: Sequence[int], producer: str) -> str: ...
    def _load(self, data: bytes) -> list[int]: ...
    def _splice(
        self,
        source: Graph,
        roots: Sequence[int],
        instance: str,
        replace: Mapping[Any, int],
        inline: Mapping[Any, int],
        substitute: Mapping[Any, int],
    ) -> dict[int, int]: ...

def cbor_dumps(value: object) -> bytes: ...
def cbor_loads(data: bytes) -> object: ...
def encode_data(
    model_fingerprint: str,
    sets: Mapping[str, Sequence[Any]],
    params: Mapping[str, Mapping[Any, float]],
) -> bytes: ...
def data_json(
    model_fingerprint: str,
    sets: Mapping[str, Sequence[Any]],
    params: Mapping[str, Mapping[Any, float]],
) -> str: ...

#: ``(name, coefficients, lo, hi, family, key)``.
RowTuple: TypeAlias = tuple[str, list[tuple[int, float]], float, float, str, Elem]
#: ``(columns, rows, sense, objective, offset, indicators, secondary)``; a column is
#: ``(name, var, key, lb, ub, vtype)``, an indicator ``(column, active, row)`` and a lower
#: objective level ``(priority, sense, objective, offset)``.
FlatTuple: TypeAlias = tuple[
    list[tuple[str, str, Elem, float, float, str]],
    list[RowTuple],
    str,
    list[tuple[int, float]],
    float,
    list[tuple[int, bool, RowTuple]],
    list[tuple[int, str, list[tuple[int, float]], float]],
]

class Bound(TypedDict):
    """A bound model as plain values; node references are positions in the model file."""

    flat: FlatTuple
    picks: list[tuple[str, str, str, int, bool]]
    lazies: list[tuple[str, str]]
    references: list[tuple[str, int]]
    pricers: list[tuple[str, str, str]]
    defaulted: list[tuple[str, int]]
    sets: list[tuple[str, list[Elem]]]
    params: list[tuple[str, list[tuple[Elem, float]]]]
    inputs: dict[str, dict[str, object]]
    holds: list[tuple[int, bool]]

class SolutionDict(TypedDict):
    """A solve's answer as plain values; a pick's node is its position in the model file."""

    status: str
    objective: float | None
    values: list[tuple[str, float]]
    picks: list[tuple[str, str, str, int, bool]]
    realization: list[tuple[str, str]]
    cuts: int
    objectives: list[float]
    notes: list[str]
    ran: list[tuple[str, str, str, bool]]

#: A sample as :meth:`Model.verify` takes it: ``(names, sets, params, violations)``.
ReadSample: TypeAlias = tuple[
    Sequence[str],
    Mapping[str, Sequence[Elem] | None],
    Mapping[str, tuple[Sequence[tuple[Elem, float]], Sequence[Elem]]],
    Sequence[tuple[str, Elem | None, str, str]],
]

def algorithms() -> list[tuple[str, str, str]]:
    """``(id, version, kind)`` of every algorithm a solve can name, sorted by id."""

def library_structures() -> list[tuple[str, list[str]]]:
    """Every structure of the core's library: ``(name, reference attribute names)``."""

def library_template(name: str, producer: str) -> bytes:
    """The library structure ``name``'s own file, its header naming ``producer``."""

def library_sample(name: str, seed: int, options: dict[str, object]) -> dict[str, object]:
    """A sampled instance of the library structure ``name``, drawn from ``seed``."""

def check_requirement(requirement: str) -> None:
    """Raise ``ValueError`` when a version requirement does not parse."""

def load_plugin(path: str) -> tuple[str, str]:
    """Load the plugin library at ``path`` once: its ``(name, version)``. ``ValueError`` when it
    cannot be loaded or its plugin is refused."""

def loaded_plugins() -> list[tuple[str, str, str]]:
    """``(path, name, version)`` of every plugin library loaded so far, in load order."""

def solve_flat_model(
    *,
    columns: Sequence[tuple[str, str, Elem, float, float, str]],
    rows: Sequence[RowTuple],
    sense: str,
    objective: Sequence[tuple[int, float]],
    offset: float,
    indicators: Sequence[tuple[int, bool, RowTuple]],
    relax: bool,
    time_limit: float | None,
) -> tuple[str, float | None, list[float], list[float]]:
    """A flat model solved by einheit as it stands, or its linear relaxation with ``relax``:
    ``(status, objective, x, duals)``."""

class MembershipViolation:
    """An element found outside the set the model obliges it to belong to."""

    @property
    def kind(self) -> str:
        """``element_ref``, ``subset``, ``index_domain`` or ``param_key``."""
    @property
    def set(self) -> str:
        """The set the element was checked against."""
    @property
    def element(self) -> Elem: ...
    @property
    def source(self) -> str:
        """The declaration the element came from."""
    def to_dict(self) -> dict[str, object]: ...

class DtypeViolation:
    """A supplied value outside the data vocabulary."""

    @property
    def leaf(self) -> str: ...
    @property
    def key(self) -> Elem | None: ...
    @property
    def value(self) -> str:
        """``repr`` of the offending value."""
    @property
    def expected(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...

class DataGapReport:
    """Everything bind found wrong with a data set, in one pass."""

    def _repr_html_(self) -> str: ...
    @property
    def mode(self) -> str: ...
    @property
    def missing_sets(self) -> tuple[str, ...]: ...
    @property
    def missing_params(self) -> tuple[tuple[str, tuple[Elem, ...]], ...]: ...
    @property
    def membership_errors(self) -> tuple[MembershipViolation, ...]: ...
    @property
    def dtype_errors(self) -> tuple[DtypeViolation, ...]: ...
    @property
    def unused(self) -> tuple[str, ...]: ...
    @property
    def unrealizable(self) -> tuple[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...]: ...
    @property
    def ok(self) -> bool:
        """Whether the data binds: no gap of any kind (``unused`` does not count)."""
    def missing(self, param: str) -> tuple[Elem, ...]:
        """The uncovered keys of ``param``; empty when it has none."""
    def summary(self) -> str:
        """A one-paragraph summary for a person."""
    def to_dict(self) -> dict[str, object]:
        """The JSON shape of the report — what an agent consumes."""
    def to_json(self, *, indent: int | None = None) -> str: ...

class SetDemand:
    """A set whose elements must be supplied."""

    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def axes(self) -> tuple[str, ...]: ...
    @property
    def parent(self) -> str | None: ...
    @property
    def realizations(self) -> tuple[str, ...]: ...
    def to_dict(self) -> dict[str, object]: ...

class ParamDemand:
    """A parameter whose values must be supplied."""

    @property
    def name(self) -> str: ...
    @property
    def index(self) -> str: ...
    @property
    def axes(self) -> tuple[str, ...]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def has_default(self) -> bool: ...
    @property
    def coverage(self) -> str: ...
    @property
    def realizations(self) -> tuple[str, ...]: ...
    @property
    def optional(self) -> bool: ...
    def to_dict(self) -> dict[str, object]: ...

class Obligation:
    """A membership bind will check."""

    @property
    def kind(self) -> str: ...
    @property
    def set(self) -> str: ...
    @property
    def element(self) -> Elem | None: ...
    @property
    def subset(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class DataDemand:
    """The whole demand of a model: what to fetch before binding."""

    def _repr_html_(self) -> str: ...
    @property
    def sets(self) -> tuple[SetDemand, ...]: ...
    @property
    def params(self) -> tuple[ParamDemand, ...]: ...
    @property
    def obligations(self) -> tuple[Obligation, ...]: ...
    def to_dict(self) -> dict[str, object]: ...
    def to_json(self, *, indent: int | None = None) -> str: ...

class Problem:
    """A model bound to its data for one solver."""

    @property
    def solver(self) -> tuple[str, str | None, bool]:
        """``(id, version requirement, required)``."""
    @property
    def indicators(self) -> bool: ...
    def bound(self) -> Bound: ...
    def solve(self, *, time_limit: float | None, relax: bool) -> SolutionDict:
        """Solve as ``einheit::solve`` does; nothing raises."""

class Model:
    """A model file, decoded and validated by the core."""

    def __init__(self, file: bytes) -> None: ...
    @property
    def fingerprint(self) -> str: ...
    def leaves(self) -> list[tuple[str, str, tuple[str, ...] | None, str, bool, bool]]:
        """Every data leaf: ``(name, kind, axes, dtype, scalar, local)``."""
    def specs(self) -> list[str]:
        """The spec of every algorithm reference, each once."""
    def demand(self) -> DataDemand: ...
    def bind(
        self,
        *,
        names: Sequence[str],
        sets: Mapping[str, Sequence[Elem] | None],
        params: Mapping[str, tuple[Sequence[tuple[Elem, float]], Sequence[Elem]]],
        violations: Sequence[tuple[str, Elem | None, str, str]],
        local: Mapping[str, Sequence[Elem] | None],
        mode: str,
        select: Mapping[str, str],
        runs: set[str],
        indicators: bool,
    ) -> tuple[DataGapReport, Bound | None]:
        """Bind read data: the report, and the bound model when the report has no gap."""
    def problem(
        self,
        *,
        names: Sequence[str],
        sets: Mapping[str, Sequence[Elem] | None],
        params: Mapping[str, tuple[Sequence[tuple[Elem, float]], Sequence[Elem]]],
        violations: Sequence[tuple[str, Elem | None, str, str]],
        mode: str,
        select: Mapping[str, str],
        solver: str,
        version: str | None,
        required: bool,
        settings: Sequence[tuple[str, bool | int | float | str]],
    ) -> Problem:
        """Bind read data for the solver ``solver`` names: the problem ``einheit.solve``
        solves."""
    def solve_structure(
        self,
        *,
        names: Sequence[str],
        sets: Mapping[str, Sequence[Elem] | None],
        params: Mapping[str, tuple[Sequence[tuple[Elem, float]], Sequence[Elem]]],
        violations: Sequence[tuple[str, Elem | None, str, str]],
        default: str,
        ports: Mapping[str, Sequence[tuple[Elem, tuple[float, float]]]] | None,
        select: str | None,
        algorithms: bool,
        cuts: bool,
        time_limit: float | None,
    ) -> SolutionDict:
        """Solve the one-structure model this file holds, oracles first."""
    def verify(
        self,
        *,
        samples: Sequence[ReadSample],
        formulations: Sequence[str],
        relaxing: set[str],
        ports: set[str],
        costs: Mapping[str, str],
        directions: int,
        slices: int,
        seed: int,
        time_limit: float | None,
    ) -> tuple[int, int, int, int, int, list[tuple[int, list[tuple[str, int]], str]]]:
        """Cross-check every realization on every sample."""
