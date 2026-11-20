//! **A constraint matrix entry above `1e15` is refused before any solve.** In double precision an
//! entry that large holds no digit below its units, so a row that mixes it with entries near one
//! cannot be solved to the reported tolerances: a model of that kind read `Unbounded` with presolve
//! on and `Infeasible` with it off. The command refuses such a model with an error and a failing
//! exit, through every path that reads a model file; an entry at the limit still solves.

use std::path::PathBuf;
use std::process::Command;

fn model(name: &str, c2_y: &str, integer_y: bool) -> PathBuf {
    let (open, close) = if integer_y {
        (
            "    m1        'MARKER'                 'INTORG'\n",
            "    m2        'MARKER'                 'INTEND'\n",
        )
    } else {
        ("", "")
    };
    let text = format!(
        "NAME          {name}\nOBJSENSE\n    MAXIMIZE\nROWS\n N  profit\n L  c1\n L  c2\nCOLUMNS\n\
         \x20   x         profit         3.0   c1             1.0\n\
         \x20   x         c2             1.0\n\
         {open}\
         \x20   y         profit         2.0   c1             1.0\n\
         \x20   y         c2             {c2_y}\n\
         {close}\
         RHS\n    rhs       c1             4.0   c2             6.0\nBOUNDS\n UP BND       y              5\nENDATA\n"
    );
    let path = std::env::temp_dir().join(format!("einheit-{name}-{}.mps", std::process::id()));
    std::fs::write(&path, text).unwrap();
    path
}

fn run(args: &[&str], path: &PathBuf) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_einheit"))
        .args(args)
        .arg(path)
        .output()
        .expect("the einheit binary runs");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn an_lp_with_an_entry_above_1e15_is_refused_and_one_at_it_solves() {
    let huge = model("huge-lp", "2e16", false);
    for args in [&["lp"][..], &[][..]] {
        let (ok, stdout, stderr) = run(args, &huge);
        assert!(!ok, "{args:?} solved a refused model:\n{stdout}");
        assert!(
            stderr.contains("above the limit 1e15"),
            "{args:?} stderr:\n{stderr}"
        );
        assert!(!stdout.contains("Model status"), "{args:?}:\n{stdout}");
    }
    let at_limit = model("limit-lp", "1e15", false);
    let (ok, stdout, stderr) = run(&["lp"], &at_limit);
    assert!(ok, "{stderr}");
    assert!(stdout.contains("Model status: Optimal"), "{stdout}");
    let _ = std::fs::remove_file(huge);
    let _ = std::fs::remove_file(at_limit);
}

#[cfg(feature = "mip")]
#[test]
fn a_mip_with_an_entry_above_1e15_is_refused() {
    let huge = model("huge-mip", "2e16", true);
    for args in [&["mip"][..], &[][..]] {
        let (ok, stdout, stderr) = run(args, &huge);
        assert!(!ok, "{args:?} solved a refused model:\n{stdout}");
        assert!(
            stderr.contains("above the limit 1e15"),
            "{args:?} stderr:\n{stderr}"
        );
    }
    let _ = std::fs::remove_file(huge);
}
