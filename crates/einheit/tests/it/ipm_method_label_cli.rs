//! The pretty display's method label under the interior-point method names the path that
//! produced the answer: presolve when it decided the model alone, the simplex when presolve left
//! no rows for the IPM, and the IPM otherwise.

use std::path::PathBuf;
use std::process::Command;

/// Writes `mps` to a file of its own under the system temp directory and returns its path.
fn model(name: &str, mps: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("einheit-ipm-label-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join(name);
    std::fs::write(&path, mps).expect("write the model");
    path
}

/// The pretty display's `Solve` line for `path` under the IPM.
fn solve_line(path: &PathBuf) -> String {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let out = Command::new(bin)
        .arg("lp")
        .arg(path)
        .args(["--display", "pretty", "--set", "lp.ipm.enabled=true"])
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    stdout
        .lines()
        .find(|l| l.trim_start().starts_with("Solve"))
        .unwrap_or_else(|| {
            panic!(
                "no Solve line:\n{stdout}\n{}",
                String::from_utf8_lossy(&out.stderr)
            )
        })
        .to_owned()
}

/// Two rows that each bound one column: presolve turns both into bounds and leaves no rows, so the
/// IPM never iterates and the simplex settles the columns.
const NO_ROWS_LEFT: &str = "\
NAME          NOROWS
ROWS
 N  cost
 L  r1
 L  r2
COLUMNS
    x1        cost        -1.0   r1           1.0
    x2        cost        -2.0   r2           1.0
RHS
    rhs       r1           4.0   r2           3.0
ENDATA
";

/// A row no nonnegative column can meet: presolve proves the model infeasible on its own.
const PRESOLVE_INFEASIBLE: &str = "\
NAME          PREINF
ROWS
 N  cost
 L  r1
COLUMNS
    x1        cost         1.0   r1           1.0
RHS
    rhs       r1          -1.0
ENDATA
";

#[test]
fn a_model_presolve_empties_is_labelled_by_the_simplex() {
    let line = solve_line(&model("no-rows-left.mps", NO_ROWS_LEFT));
    assert!(
        line.contains("dual simplex (presolve left no rows for the interior-point method)"),
        "{line}"
    );
}

#[test]
fn a_model_presolve_decides_is_labelled_by_presolve() {
    let line = solve_line(&model("presolve-infeasible.mps", PRESOLVE_INFEASIBLE));
    assert!(line.contains("presolve (no solver ran after it)"), "{line}");
}

#[test]
fn a_model_the_ipm_solves_keeps_its_label() {
    let afiro = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/afiro.mps");
    let line = solve_line(&afiro);
    assert!(line.contains("interior point with crossover"), "{line}");
}
