//! The command line.

use std::process::Command;

fn servesim(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_servesim"))
        .args(args)
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

#[test]
fn run_prints_a_summary() {
    let (ok, out, err) = servesim(&[
        "run",
        "--rate",
        "2",
        "--requests",
        "40",
        "--slo-ttft",
        "0.5",
        "--slo-tpot",
        "0.05",
    ]);
    assert!(ok, "{err}");
    for needle in ["throughput", "TTFT", "TPOT", "goodput", "KV cache"] {
        assert!(out.contains(needle), "missing {needle:?} in\n{out}");
    }
}

#[test]
fn run_writes_json() {
    let (ok, out, err) = servesim(&["run", "--rate", "2", "--requests", "40", "--json"]);
    assert!(ok, "{err}");
    assert!(
        out.trim_start().starts_with('{')
            && out.contains("\"ttft\"")
            && out.contains("\"kv_tokens\"")
    );
}

#[test]
fn sweep_prints_one_row_per_rate() {
    let (ok, out, err) = servesim(&["sweep", "--rates", "1,2,4", "--requests", "30"]);
    assert!(ok, "{err}");
    assert_eq!(out.lines().count(), 4);
    assert!(out.starts_with("rate,"));
}

#[test]
fn cycle_reports_the_prediction() {
    let (ok, out, err) = servesim(&[
        "cycle",
        "--prompt",
        "fixed:100",
        "--output",
        "fixed:400",
        "--memory",
        "50000",
        "--iterations",
        "20000",
    ]);
    assert!(ok, "{err}");
    assert!(out.contains("eviction cycle predicts     0.60100"), "{out}");
}

#[test]
fn bad_input_fails_with_a_message() {
    for args in [
        vec!["run", "--policy", "lifo"],
        vec!["run", "--prompt", "zipf:2"],
        vec!["run", "--bogus", "1"],
        vec!["frobnicate"],
    ] {
        let (ok, _, err) = servesim(&args);
        assert!(!ok && !err.is_empty(), "{args:?}");
    }
}

#[test]
fn presets_list_gpus_and_models() {
    let (ok, out, _) = servesim(&["presets"]);
    assert!(ok && out.contains("h100-sxm") && out.contains("llama-3.1-70b"));
}
