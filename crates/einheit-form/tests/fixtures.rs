//! The cross-language fixtures: files written by the modeling frontend, read here with no
//! frontend at all.
//!
//! Each folder under `tests/fixtures/` holds a model file, the data file of a clean bind, and
//! `expected.cbor` — the flat model the frontend itself produced, plus the model's optimum (derived
//! by hand or by exhaustive enumeration, never by einheit). The reader must reproduce the flat
//! model **exactly** — every name, bound and coefficient bit for bit — and einheit must solve it to
//! that optimum.

use std::path::{Path, PathBuf};
use std::process::Command;

use einheit_form::cbor::{self, Value};
use einheit_form::{
    ArtifactError, Data, Elem, Entry, FlatModel, FlattenError, Model, Selection, ToLpError,
    flatten, flatten_enforcing, flatten_with,
};
use einheit_lp::{Sense, VarType};
use einheit_mip::{MipOptions, MipStatus, solve_model};

fn fixture_dirs() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("the fixture folder exists")
        .map(|e| e.expect("readable").path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    assert!(dirs.len() >= 4, "expected the four cross-language fixtures");
    dirs
}

fn read(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).expect("fixture file")
}

fn float(v: &Value) -> f64 {
    match v {
        Value::Float(f) => *f,
        other => panic!("expected a float, got {other:?}"),
    }
}

fn index(v: &Value) -> u32 {
    match v {
        Value::Int(i) => u32::try_from(*i).expect("a column index"),
        other => panic!("expected an index, got {other:?}"),
    }
}

fn text(v: &Value) -> String {
    v.as_text().expect("text").to_owned()
}

fn pairs(v: &Value) -> Vec<(u32, f64)> {
    v.as_array()
        .expect("pairs")
        .iter()
        .map(|p| {
            let [col, coef] = p.as_array().expect("a pair") else {
                panic!("a pair has two items")
            };
            (index(col), float(coef))
        })
        .collect()
}

/// What the frontend recorded for one fixture.
struct Expected {
    flat: FlatModel,
    optimum: f64,
    select: Selection,
    picks: Vec<(String, String)>,
    /// What the consumer the frontend flattened for enforces natively.
    enforces: Vec<String>,
}

impl Expected {
    fn enforces(&self) -> Vec<&str> {
        self.enforces.iter().map(String::as_str).collect()
    }
}

fn row(r: &Value) -> einheit_form::Row {
    let [name, coeffs, lo, hi] = r.as_array().expect("a row") else {
        panic!("four fields")
    };
    einheit_form::Row {
        name: text(name),
        coeffs: pairs(coeffs),
        lo: float(lo),
        hi: float(hi),
    }
}

/// Bitwise row equality: name, terms, and both sides.
fn assert_same_row(got: &einheit_form::Row, want: &einheit_form::Row, fixture: &str) {
    assert_eq!(got.name, want.name, "{fixture}");
    assert_eq!(
        got.coeffs.len(),
        want.coeffs.len(),
        "{fixture}: {}",
        got.name
    );
    for (&(gc, gv), &(wc, wv)) in got.coeffs.iter().zip(&want.coeffs) {
        assert!(
            gc == wc && same_bits(gv, wv),
            "{fixture}: {} coefficient",
            got.name
        );
    }
    assert!(
        same_bits(got.lo, want.lo) && same_bits(got.hi, want.hi),
        "{fixture}: {}",
        got.name
    );
}

/// The frontend's flat model, optimum, selection and picks from `expected.cbor`.
fn expected(dir: &Path) -> Expected {
    let Value::Tag(55799, body) = cbor::decode(&read(dir, "expected.cbor")).expect("canonical")
    else {
        panic!("expected.cbor opens with the self-describe tag")
    };
    let [_, _, flat] = body.as_array().expect("[tag, version, body]") else {
        panic!("three items")
    };
    let columns = flat
        .get("columns")
        .and_then(Value::as_array)
        .expect("columns")
        .iter()
        .map(|c| {
            let [name, var, lb, ub, vtype] = c.as_array().expect("a column") else {
                panic!("five fields")
            };
            einheit_form::Column {
                name: text(name),
                var: text(var),
                lb: float(lb),
                ub: float(ub),
                vtype: match vtype.as_text() {
                    Some("int") => VarType::Integer,
                    Some("bin") => VarType::Binary,
                    _ => VarType::Continuous,
                },
            }
        })
        .collect();
    let rows = flat
        .get("rows")
        .and_then(Value::as_array)
        .expect("rows")
        .iter()
        .map(row)
        .collect();
    let indicators = flat
        .get("indicators")
        .and_then(Value::as_array)
        .expect("indicators")
        .iter()
        .map(|i| {
            let [name, column, active, coeffs, lo, hi] = i.as_array().expect("an indicator") else {
                panic!("six fields")
            };
            einheit_form::Indicator {
                column: index(column),
                active: *active == Value::Bool(true),
                row: row(&Value::Array(vec![
                    name.clone(),
                    coeffs.clone(),
                    lo.clone(),
                    hi.clone(),
                ])),
            }
        })
        .collect();
    let model = FlatModel {
        columns,
        rows,
        sense: if flat.get("sense").and_then(Value::as_text) == Some("max") {
            Sense::Maximize
        } else {
            Sense::Minimize
        },
        objective: pairs(flat.get("objective").expect("objective")),
        offset: float(flat.get("offset").expect("offset")),
        indicators,
    };
    let enforces = flat
        .get("enforces")
        .and_then(Value::as_array)
        .expect("enforces")
        .iter()
        .map(text)
        .collect();
    let select = flat
        .get("select")
        .and_then(Value::as_map)
        .expect("select")
        .iter()
        .map(|(k, v)| (text(k), text(v)))
        .collect();
    let picks = flat
        .get("picks")
        .and_then(Value::as_array)
        .expect("picks")
        .iter()
        .map(|p| {
            let [instance, form] = p.as_array().expect("a pick") else {
                panic!("two items")
            };
            (text(instance), text(form))
        })
        .collect();
    Expected {
        flat: model,
        optimum: float(flat.get("optimum").expect("optimum")),
        select,
        picks,
        enforces,
    }
}

fn dir_named(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn load(dir: &Path) -> (Model, Data) {
    let model = Model::decode(&read(dir, "model.efm")).expect("the model file decodes");
    let data = Data::decode(&read(dir, "data.efd")).expect("the data file decodes");
    (model, data)
}

/// Bitwise equality for floats, so `0.0` and `-0.0` or two nearby values never pass as equal.
fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

#[test]
fn every_fixture_flattens_exactly_as_the_frontend_did() {
    for dir in fixture_dirs() {
        let (model, data) = load(&dir);
        let expect = expected(&dir);
        let flattened =
            flatten_enforcing(&model, &data, &expect.select, &expect.enforces()).expect("flattens");
        let (flat, want) = (flattened.flat, expect.flat);
        let name = dir.display();
        assert_eq!(flattened.picks, expect.picks, "{name}: the picks");
        assert_eq!(
            flat.columns.len(),
            want.columns.len(),
            "{name}: column count"
        );
        for (got, want) in flat.columns.iter().zip(&want.columns) {
            assert_eq!(got.name, want.name, "{name}");
            assert_eq!(got.var, want.var, "{name}");
            assert_eq!(got.vtype, want.vtype, "{name}: {}", got.name);
            assert!(
                same_bits(got.lb, want.lb) && same_bits(got.ub, want.ub),
                "{name}"
            );
        }
        let fixture = name.to_string();
        assert_eq!(flat.rows.len(), want.rows.len(), "{name}: row count");
        for (got, want) in flat.rows.iter().zip(&want.rows) {
            assert_same_row(got, want, &fixture);
        }
        assert_eq!(
            flat.indicators.len(),
            want.indicators.len(),
            "{name}: indicator count"
        );
        for (got, want) in flat.indicators.iter().zip(&want.indicators) {
            assert_eq!(
                (got.column, got.active),
                (want.column, want.active),
                "{name}"
            );
            assert_same_row(&got.row, &want.row, &fixture);
        }
        assert_eq!(flat.sense, want.sense, "{name}");
        assert_eq!(flat.objective.len(), want.objective.len(), "{name}");
        for (&(gc, gv), &(wc, wv)) in flat.objective.iter().zip(&want.objective) {
            assert!(gc == wc && same_bits(gv, wv), "{name}: objective");
        }
        assert!(same_bits(flat.offset, want.offset), "{name}: offset");
    }
}

#[test]
fn every_fixture_solves_to_its_independent_optimum() {
    for dir in fixture_dirs() {
        let (model, data) = load(&dir);
        let expect = expected(&dir);
        let flat = flatten_enforcing(&model, &data, &expect.select, &expect.enforces())
            .expect("flattens")
            .flat;
        let optimum = expect.optimum;
        let model = flat.to_model("fixture").expect("builds");
        let solution = solve_model(&model, &MipOptions::default());
        let name = dir.display();
        assert_eq!(solution.status, MipStatus::Optimal, "{name}");
        assert!(
            (solution.objective - optimum).abs() <= 1e-6 * optimum.abs().max(1.0),
            "{name}: einheit {} vs the independent optimum {optimum}",
            solution.objective
        );
        assert!(
            (flat.objective_value(&solution.x) - solution.objective).abs() <= 1e-6,
            "{name}: the flat objective scores einheit's point as einheit does"
        );
    }
}

#[test]
fn the_header_carries_the_fingerprint_of_the_body() {
    for dir in fixture_dirs() {
        let (model, _) = load(&dir);
        assert_eq!(model.fingerprint().len(), 64);
        assert!(model.producer().starts_with("einheit_form "));
    }
}

#[test]
fn an_altered_body_is_refused() {
    let dir = &fixture_dirs()[0];
    let mut bytes = read(dir, "model.efm");
    // Flip one bit inside the body's bytes (the body opens the header map after its key).
    let target = bytes.len() / 2;
    bytes[target] ^= 0x01;
    let refused = Model::decode(&bytes);
    assert!(refused.is_err(), "a flipped bit must not decode");
}

#[test]
fn a_data_file_for_another_model_is_refused() {
    let (model, _) = load(&dir_named("flow"));
    let (_, foreign) = load(&dir_named("knapsack"));
    assert!(matches!(
        flatten(&model, &foreign),
        Err(FlattenError::ForeignData { .. })
    ));
}

#[test]
fn a_future_format_version_is_refused() {
    // Re-wrap a fixture's body with the version bumped, and a fingerprint that matches it — the
    // file is intact, only newer than this reader.
    let dir = &fixture_dirs()[0];
    let Value::Tag(tag, header) = cbor::decode(&read(dir, "model.efm")).expect("decodes") else {
        panic!("tagged")
    };
    let Some(Value::Bytes(body)) = header.get("body") else {
        panic!("a body")
    };
    let Value::Array(mut items) = cbor::decode(body).expect("decodes") else {
        panic!("an array")
    };
    items[1] = Value::Int(einheit_form::FORMAT_VERSION + 1);
    let mut newer = Vec::new();
    cbor::encode(&Value::Array(items), &mut newer);
    use sha2::{Digest, Sha256};
    let digest = einheit_form::ir::hex(&Sha256::digest(&newer));
    let mut file = Vec::new();
    cbor::encode(
        &Value::Tag(
            tag,
            Box::new(Value::Map(vec![
                (Value::Text("body".into()), Value::Bytes(newer)),
                (Value::Text("producer".into()), Value::Text("test".into())),
                (Value::Text("fingerprint".into()), Value::Text(digest)),
            ])),
        ),
        &mut file,
    );
    let Err(ArtifactError(message)) = Model::decode(&file) else {
        panic!("a newer format must be refused")
    };
    assert!(message.contains("format version"), "{message}");
}

#[test]
fn the_command_line_solves_a_fixture() {
    let dir = fixture_dirs()
        .into_iter()
        .find(|d| d.ends_with("knapsack"))
        .expect("the knapsack fixture");
    let output = Command::new(env!("CARGO_BIN_EXE_einheit-form"))
        .arg("solve")
        .arg(dir.join("model.efm"))
        .arg(dir.join("data.efd"))
        .output()
        .expect("runs");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    assert!(stdout.contains("\"status\": \"optimal\""), "{stdout}");
    assert!(stdout.contains("\"objective\": 29.5"), "{stdout}");
}

#[test]
fn a_declaration_over_an_enclosing_binder_is_refused() {
    // Hygienic — every occurrence has a binder above it — but `x` is declared over a set that
    // reads the enclosing family's binder, so it would mean a different set at every use.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/invalid/open-declaration");
    let (model, data) = load(&dir);
    let Err(FlattenError::Model(message)) = flatten(&model, &data) else {
        panic!("an open declaration must be refused")
    };
    assert!(message.contains("enclosing binder"), "{message}");
}

#[test]
fn an_unpicked_formulation_demands_no_data() {
    // The hull reads no big-M bound and the data file has none: flattening the hull works, and
    // an explicit pick of big-M, which skips the eligibility test, reports exactly that gap.
    // (Unasked, big-M is not eligible and the hull is taken: the implication-available fixture.)
    let (model, data) = load(&dir_named("implication-hull"));
    let hull = Selection::from([("imp".to_owned(), "hull".to_owned())]);
    assert!(flatten_with(&model, &data, &hull).is_ok());
    let big_m = Selection::from([("imp".to_owned(), "big_m".to_owned())]);
    let Err(FlattenError::Gap(message)) = flatten_with(&model, &data, &big_m) else {
        panic!("the big-M formulation needs the bound")
    };
    assert!(message.contains("imp.bound"), "{message}");
}

#[test]
fn a_cost_port_pushed_the_wrong_way_is_refused_by_element() {
    // A negative discount on p3 pushes only that period's epigraph up: a check that read one
    // column of the port would pass it.
    let (model, mut data) = load(&dir_named("vector-cost"));
    let Some(Entry::Param(discount)) = data.entries.get_mut("discount") else {
        panic!("the fixture weighs the periods")
    };
    for (key, value) in discount.iter_mut() {
        if *key == Elem::Text("p3".into()) {
            *value = -0.5;
        }
    }
    let Err(FlattenError::CostPortSign(column)) = flatten(&model, &data) else {
        panic!("a period pushed the wrong way must be refused")
    };
    assert_eq!(column, "lots.cost[p3]");
}

#[test]
fn a_formulation_that_generates_its_columns_is_refused_by_name() {
    // NetworkFlow's path formulation owns its paths and prices them in; this reader runs no
    // column loop, so asked for it by name it refuses, and saying why.
    let (model, data) = load(&dir_named("flow-given"));
    let paths = Selection::from([("net".to_owned(), "path_based".to_owned())]);
    let Err(FlattenError::Selection(message)) = flatten_with(&model, &data, &paths) else {
        panic!("the path formulation needs a column loop")
    };
    assert!(
        message.contains("the pricing of einheit.flow_paths"),
        "{message}"
    );
    assert!(
        flatten(&model, &data).is_ok(),
        "unasked, the arc formulation is flattened"
    );
}

#[test]
fn every_flat_file_decodes_to_the_frontends_flat_model() {
    // The flat file is how the frontend hands einheit each model it builds; decoded, it must be
    // exactly the flat model the frontend recorded.
    for dir in fixture_dirs() {
        let decoded = FlatModel::decode(&read(&dir, "flat.efl")).expect("a flat file");
        assert_eq!(decoded, expected(&dir).flat, "{}", dir.display());
    }
}

#[test]
fn the_command_line_solves_a_flat_file() {
    let dir = dir_named("knapsack");
    let output = Command::new(env!("CARGO_BIN_EXE_einheit-form"))
        .arg("solve-flat")
        .arg(dir.join("flat.efl"))
        .output()
        .expect("runs");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    assert!(stdout.contains("\"status\": \"optimal\""), "{stdout}");
    let optimum = expected(&dir).optimum;
    assert!(
        stdout.contains(&format!("\"objective\": {optimum:?}")),
        "{stdout}"
    );
}

#[test]
fn a_consumer_that_enforces_no_indicator_refuses_the_native_formulation() {
    // The implications' rows have no bound: big-M is not eligible, and the native formulation
    // is only for a consumer that enforces indicators.
    let (model, data) = load(&dir_named("implication-native"));
    let Err(FlattenError::Selection(message)) = flatten_with(&model, &data, &Selection::new())
    else {
        panic!("a consumer enforcing nothing has no formulation of imp")
    };
    assert!(
        message.contains("native needs indicator constraints"),
        "{message}"
    );
    let native = Selection::from([("imp".to_owned(), "native".to_owned())]);
    let Err(FlattenError::Selection(message)) = flatten_with(&model, &data, &native) else {
        panic!("picking the native formulation by name is refused too")
    };
    assert!(message.contains("cannot enforce"), "{message}");
    let flat = flatten_enforcing(&model, &data, &Selection::new(), &["indicator"])
        .expect("a consumer enforcing indicators realizes both")
        .flat;
    assert_eq!(
        flat.indicators
            .iter()
            .map(|i| (flat.columns[i.column as usize].name.as_str(), i.active))
            .collect::<Vec<_>>(),
        [("b", true), ("c", true)]
    );
}

#[test]
fn the_command_line_solves_a_flat_file_with_indicators() {
    let output = Command::new(env!("CARGO_BIN_EXE_einheit-form"))
        .arg("solve-flat")
        .arg(dir_named("implication-native").join("flat.efl"))
        .output()
        .expect("runs");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    assert!(stdout.contains("\"status\": \"optimal\""), "{stdout}");
    assert!(stdout.contains("\"objective\": 6.0"), "{stdout}");
}

#[test]
fn the_command_line_couples_an_indicator_whose_rows_bound_it() {
    // `cardinality-native` bounds each `v[i]` by rows of one column, not by its bounds: its eight
    // sides (two per `v[i] = 0`) are coupled from the bounds the rows imply. `implication-native`'s
    // rows grow without limit, so nothing is coupled.
    for (fixture, couplings, optimum) in [
        ("cardinality-native", 8, 9.0),
        ("implication-native", 0, 6.0),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_einheit-form"))
            .arg("solve-flat")
            .arg(dir_named(fixture).join("flat.efl"))
            .output()
            .expect("runs");
        assert!(output.status.success(), "{output:?}");
        let stdout = String::from_utf8(output.stdout).expect("utf-8");
        assert!(
            stdout.contains("\"status\": \"optimal\""),
            "{fixture}: {stdout}"
        );
        assert!(
            stdout.contains(&format!("\"objective\": {optimum:?}")),
            "{fixture}: {stdout}"
        );
        assert!(
            stdout.contains(&format!("\"indicator_couplings\": {couplings}}}")),
            "{fixture}: {stdout}"
        );
    }
}

#[test]
fn an_lp_holds_no_indicator() {
    // An `Lp` (and MPS written from one) has nowhere to put an indicator: it is refused, never
    // dropped.
    let (model, data) = load(&dir_named("implication-native"));
    let flat = flatten_enforcing(&model, &data, &Selection::new(), &["indicator"])
        .expect("flattens")
        .flat;
    assert!(matches!(
        flat.to_lp("fixture"),
        Err(ToLpError::Indicators(2))
    ));
}

#[test]
fn a_file_that_is_not_a_flat_file_is_refused() {
    let dir = dir_named("knapsack");
    assert!(FlatModel::decode(&read(&dir, "model.efm")).is_err());
    assert!(FlatModel::decode(&read(&dir, "expected.cbor")).is_err());
}

#[test]
fn a_flat_file_with_a_key_it_does_not_define_is_refused() {
    // A flat file holds exactly the flat model: a body carrying more under the flat file's own tag
    // is some other record, and decoding it as a model would drop what it says.
    let Value::Tag(tag, mut body) =
        cbor::decode(&read(&dir_named("knapsack"), "flat.efl")).expect("canonical")
    else {
        panic!("a flat file is tagged");
    };
    let Value::Array(items) = body.as_mut() else {
        panic!("[tag, version, body]");
    };
    let Some(Value::Map(entries)) = items.last_mut() else {
        panic!("the body is a map");
    };
    entries.push((Value::Text("optimum".to_owned()), Value::Float(1.0)));
    let mut bytes = Vec::new();
    cbor::encode(&Value::Tag(tag, body), &mut bytes);
    assert!(FlatModel::decode(&bytes).is_err());
}

#[test]
fn a_selection_must_name_what_exists() {
    let (model, data) = load(&dir_named("curve"));
    let wrong = Selection::from([("curve".to_owned(), "lp".to_owned())]);
    assert!(matches!(
        flatten_with(&model, &data, &wrong),
        Err(FlattenError::Selection(_))
    ));
    let absent = Selection::from([("nope".to_owned(), "hull".to_owned())]);
    assert!(matches!(
        flatten_with(&model, &data, &absent),
        Err(FlattenError::Selection(_))
    ));
}

#[test]
fn a_selected_relaxation_is_reported_as_a_bound() {
    // Unasked, the reader never flattens the declared relaxation; asked for it, the optimum it
    // reports is a bound on the structure, and the status says so.
    let dir = dir_named("relaxation");
    let run = |select: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_einheit-form"))
            .arg("solve")
            .arg(dir.join("model.efm"))
            .arg(dir.join("data.efd"))
            .args(select)
            .output()
            .expect("runs");
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout).expect("utf-8")
    };
    let unasked = run(&[]);
    assert!(unasked.contains("\"status\": \"optimal\""), "{unasked}");
    assert!(unasked.contains("\"h\": \"doubled\""), "{unasked}");
    let relaxed = run(&["--select", "h=loose"]);
    assert!(relaxed.contains("\"status\": \"bound\""), "{relaxed}");
    assert!(relaxed.contains("\"objective\": 10.0"), "{relaxed}");
}

#[test]
fn the_command_line_takes_a_selection_and_reports_its_picks() {
    let dir = dir_named("distance-split");
    let output = Command::new(env!("CARGO_BIN_EXE_einheit-form"))
        .arg("solve")
        .arg(dir.join("model.efm"))
        .arg(dir.join("data.efd"))
        .args(["--select", "d.via_abs.abs=split"])
        .output()
        .expect("runs");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    assert!(stdout.contains("\"d.via_abs.abs\": \"split\""), "{stdout}");
    assert!(stdout.contains("\"objective\": 5.0"), "{stdout}");
}

#[test]
fn a_formulation_needing_lazy_cuts_is_refused_by_a_reader_without_a_cut_loop() {
    // DFJ's rows alone are a relaxation; flattening them without its lazy cuts would solve a
    // different model. Unasked, the reader keeps the default (the fixture's picks say so);
    // asked, it refuses.
    let (model, data) = load(&dir_named("circuit-lazy"));
    let dfj = Selection::from([("tour".to_owned(), "dfj".to_owned())]);
    let Err(FlattenError::Selection(message)) = flatten_with(&model, &data, &dfj) else {
        panic!("a lazy formulation must be refused")
    };
    assert!(message.contains("lazy cuts"), "{message}");
}
