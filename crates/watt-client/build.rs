//! Stamps `watt-rl --version` with the git sha and build date (`unknown` outside git).
use std::process::Command;

fn out(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || "unknown".into(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_string(),
        )
}

fn main() {
    println!(
        "cargo:rustc-env=WATT_RL_SHA={}",
        out("git", &["rev-parse", "--short", "HEAD"])
    );
    println!(
        "cargo:rustc-env=WATT_RL_DATE={}",
        out("date", &["-u", "+%Y-%m-%dT%H:%MZ"])
    );
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-changed=../../.git/refs/heads");
}
