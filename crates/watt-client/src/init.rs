//! `watt-rl init`: scaffold a new Watt project (crate, one event type, one bool outcome, a
//! JSON loader, a synthetic sample and a test that every head labels). `watt-rl cartridge new`:
//! scaffold a simulator cartridge (a `cdylib` exporting the `ppo-cabi` ABI) the same way.

use std::fmt::Write as _;
use std::path::Path;

const CARGO_TOML: &str = include_str!("../templates/init/Cargo.toml.tmpl");
const LIB_RS: &str = include_str!("../templates/init/lib.rs.tmpl");
const MAIN_RS: &str = include_str!("../templates/init/main.rs.tmpl");
const LOCAL_RS: &str = include_str!("../templates/init/local.rs.tmpl");
const README_MD: &str = include_str!("../templates/init/README.md.tmpl");
const GITIGNORE: &str = "/target\n/tape\n";
const CART_CARGO_TOML: &str = include_str!("../templates/cartridge/Cargo.toml.tmpl");
const CART_LIB_RS: &str = include_str!("../templates/cartridge/lib.rs.tmpl");
const CART_README_MD: &str = include_str!("../templates/cartridge/README.md.tmpl");

/// Names a new project may not take: they collide with its own dependencies or std crates.
const RESERVED: &[&str] = &[
    "watt",
    "serde",
    "serde-json",
    "std",
    "core",
    "alloc",
    "test",
];

/// Where the generated crate gets `watt` from.
#[derive(Clone, Debug)]
pub enum SdkSource {
    /// A local checkout's `crates/watt`.
    Path(String),
    /// A git rev (commit, branch or tag name) of the SDK repo.
    Rev(String),
    /// A release tag of the SDK repo.
    Tag(String),
}

/// The SDK repo the generated crate depends on.
pub const SDK_GIT: &str = "https://github.com/a21ai/watt-rl-sdk.git";

impl SdkSource {
    /// The release tag of this SDK version (`watt-rl-sdk-v<version>`, the repo's tag convention).
    #[must_use]
    pub fn release() -> Self {
        Self::Tag(format!("watt-rl-sdk-v{}", env!("CARGO_PKG_VERSION")))
    }

    /// The inside of the `watt = { .. }` dependency table.
    #[must_use]
    pub fn dep(&self) -> String {
        match self {
            Self::Path(p) => format!("path = {}", toml_str(p)),
            Self::Rev(r) => format!("git = {}, rev = {}", toml_str(SDK_GIT), toml_str(r)),
            Self::Tag(t) => format!("git = {}, tag = {}", toml_str(SDK_GIT), toml_str(t)),
        }
    }
}

fn toml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        if matches!(c, '"' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('"');
    out
}

/// A project name is a crate name: `[a-z][a-z0-9-]*`, no trailing or doubled `-`, not reserved.
///
/// # Errors
/// The name breaks one of those rules.
pub fn validate_name(name: &str) -> Result<(), String> {
    let bad = |why: &str| Err(format!("project name `{name}`: {why}"));
    if !name.starts_with(|c: char| c.is_ascii_lowercase()) {
        return bad("must start with a lowercase letter");
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return bad("only lowercase letters, digits and `-`");
    }
    if name.ends_with('-') || name.contains("--") {
        return bad("no trailing or doubled `-`");
    }
    if name.len() > 64 {
        return bad("at most 64 characters");
    }
    if RESERVED.contains(&name) {
        return bad("reserved (collides with a dependency or a std crate)");
    }
    Ok(())
}

/// Refuse to write into a non-empty directory (or over a file).
///
/// # Errors
/// `dir` is a file, or a directory with entries.
pub fn check_dir(dir: &Path) -> Result<(), String> {
    if dir.is_file() {
        return Err(format!("{} is a file", dir.display()));
    }
    let non_empty = std::fs::read_dir(dir).is_ok_and(|mut d| d.next().is_some());
    if non_empty {
        return Err(format!("{} is not empty; pick a new --dir", dir.display()));
    }
    Ok(())
}

/// Write the project into `dir`; returns the files written, relative to `dir`.
///
/// # Errors
/// An invalid name, a non-empty `dir`, or a write failed.
pub fn scaffold(name: &str, dir: &Path, sdk: &SdkSource) -> Result<Vec<&'static str>, String> {
    write_crate(
        name,
        dir,
        sdk,
        &[
            ("Cargo.toml", CARGO_TOML),
            ("src/lib.rs", LIB_RS),
            ("src/main.rs", MAIN_RS),
            ("tests/local.rs", LOCAL_RS),
            ("data/events.json", ""),
            ("README.md", README_MD),
            (".gitignore", GITIGNORE),
        ],
    )
}

/// Write a simulator cartridge crate into `dir` (`crate-type = ["cdylib"]`, one
/// `CartridgeMultiEnv` exported with `export_cabi_env!`, unit tests, a README); returns the
/// files written, relative to `dir`.
///
/// # Errors
/// An invalid name, a non-empty `dir`, or a write failed.
pub fn scaffold_cartridge(
    name: &str,
    dir: &Path,
    sdk: &SdkSource,
) -> Result<Vec<&'static str>, String> {
    write_crate(
        name,
        dir,
        sdk,
        &[
            ("Cargo.toml", CART_CARGO_TOML),
            ("src/lib.rs", CART_LIB_RS),
            ("README.md", CART_README_MD),
            (".gitignore", GITIGNORE),
        ],
    )
}

/// The built cartridge's path relative to its crate: `target/release/lib<krate>.dylib` (this
/// platform's `cdylib` name).
#[must_use]
pub fn cartridge_lib(name: &str) -> String {
    format!(
        "target/release/{}{}{}",
        std::env::consts::DLL_PREFIX,
        name.replace('-', "_"),
        std::env::consts::DLL_SUFFIX
    )
}

/// Fill each template (`{{name}}`, `{{krate}}`, `{{watt}}`, `{{lib}}`; `data/events.json` is
/// [`sample_events`]) and write it under `dir`.
fn write_crate(
    name: &str,
    dir: &Path,
    sdk: &SdkSource,
    templates: &[(&'static str, &str)],
) -> Result<Vec<&'static str>, String> {
    validate_name(name)?;
    check_dir(dir)?;
    let krate = name.replace('-', "_");
    let lib = cartridge_lib(name);
    for (rel, t) in templates {
        let body = if *rel == "data/events.json" {
            sample_events()
        } else {
            t.replace("{{name}}", name)
                .replace("{{krate}}", &krate)
                .replace("{{watt}}", &sdk.dep())
                .replace("{{lib}}", &lib)
        };
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(&path, body).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(templates.iter().map(|(rel, _)| *rel).collect())
}

/// A synthetic sample: 20 users over 10 days, a visit about once a day; Pro and returning
/// users buy more often, 30 minutes to 5 hours after the visit. Deterministic.
#[must_use]
pub fn sample_events() -> String {
    const START_MS: i64 = 1_767_225_600_000; // 2026-01-01T00:00:00Z
    const HOUR_MS: i64 = 3_600_000;
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut rand = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut events: Vec<(i64, u64, &str, u64, bool, &str)> = Vec::with_capacity(320);
    for user in 1..=20_u64 {
        let plan = if rand(10) < 3 { "Pro" } else { "Free" };
        let mut bought = false;
        let mut ts = START_MS + i64::try_from(rand(24)).unwrap_or(0) * HOUR_MS;
        while ts < START_MS + 10 * 24 * HOUR_MS {
            let cart = 5 + rand(96);
            events.push((ts, user, "Visit", cart, bought, plan));
            let odds = 15 + if plan == "Pro" { 35 } else { 0 } + if bought { 20 } else { 0 };
            if rand(100) < odds {
                let delay = i64::try_from(30 + rand(270)).unwrap_or(30) * 60_000;
                events.push((ts + delay, user, "Purchase", cart, bought, plan));
                bought = true;
            }
            ts += i64::try_from(18 + rand(12)).unwrap_or(24) * HOUR_MS;
        }
    }
    events.sort_unstable_by_key(|e| (e.0, e.1));
    let mut out = String::with_capacity(events.len() * 100);
    out.push_str("[\n");
    for (i, (ts, user, kind, amount, returning, plan)) in events.iter().enumerate() {
        let sep = if i + 1 == events.len() { "" } else { "," };
        let _ = writeln!(
            out,
            "  {{\"user\": {user}, \"ts_ms\": {ts}, \"kind\": \"{kind}\", \"amount\": {amount}.0, \"returning\": {returning}, \"plan\": \"{plan}\"}}{sep}"
        );
    }
    out.push_str("]\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_lowercase_crate_names() {
        for ok in ["demo", "acme-alerts", "a1", "x-2-y"] {
            assert!(validate_name(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "Demo",
            "1demo",
            "-demo",
            "demo-",
            "de--mo",
            "de_mo",
            "de mo",
            "démo",
            "watt",
            "serde-json",
        ] {
            assert!(validate_name(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn refuses_a_non_empty_dir_and_writes_nothing() {
        let d = std::env::temp_dir().join(format!("watt_init_nonempty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("keep.txt"), "mine").unwrap();
        let err = scaffold("demo", &d, &SdkSource::release()).unwrap_err();
        assert!(err.contains("not empty"), "{err}");
        assert!(!d.join("Cargo.toml").exists());
        assert_eq!(std::fs::read_to_string(d.join("keep.txt")).unwrap(), "mine");

        let empty = d.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let files = scaffold("my-proj", &empty, &SdkSource::Path("/x/\"y".into())).unwrap();
        assert!(files.contains(&"tests/local.rs"));
        let local = std::fs::read_to_string(empty.join("tests/local.rs")).unwrap();
        assert!(
            local.contains("label_summary") && local.contains("warning.is_none()"),
            "{local}"
        );
        let toml = std::fs::read_to_string(empty.join("Cargo.toml")).unwrap();
        assert!(toml.contains("name = \"my-proj\""), "{toml}");
        assert!(toml.contains(r#"watt = { path = "/x/\"y" }"#), "{toml}");
        let main = std::fs::read_to_string(empty.join("src/main.rs")).unwrap();
        assert!(main.contains("watt::main(my_proj::project"), "{main}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn cartridge_scaffold_is_a_cdylib_exporting_one_env() {
        let d = std::env::temp_dir().join(format!("watt_cart_new_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let files = scaffold_cartridge("my-sim", &d, &SdkSource::Rev("wip/next".into())).unwrap();
        assert_eq!(
            files,
            ["Cargo.toml", "src/lib.rs", "README.md", ".gitignore"]
        );
        let toml = std::fs::read_to_string(d.join("Cargo.toml")).unwrap();
        assert!(toml.contains("crate-type = [\"cdylib\"]"), "{toml}");
        assert!(toml.contains("name = \"my-sim\"") && toml.contains("rev = \"wip/next\""));
        let lib = std::fs::read_to_string(d.join("src/lib.rs")).unwrap();
        assert!(lib.contains("export_cabi_env!(multi World)"), "{lib}");
        assert!(!lib.contains("{{"), "unfilled placeholder: {lib}");
        let readme = std::fs::read_to_string(d.join("README.md")).unwrap();
        assert!(readme.contains(&cartridge_lib("my-sim")), "{readme}");
        assert!(cartridge_lib("my-sim").contains("my_sim"));
        let err = scaffold_cartridge("my-sim", &d, &SdkSource::release()).unwrap_err();
        assert!(err.contains("not empty"), "{err}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn sdk_sources_render_as_cargo_deps() {
        let tag = format!("tag = \"watt-rl-sdk-v{}\"", env!("CARGO_PKG_VERSION"));
        assert!(SdkSource::release().dep().contains(&tag));
        assert_eq!(
            SdkSource::Rev("wip/next".into()).dep(),
            format!("git = \"{SDK_GIT}\", rev = \"wip/next\"")
        );
    }

    #[test]
    fn sample_is_a_couple_hundred_events_over_about_ten_days() {
        let s = sample_events();
        let n = s.matches("\"user\"").count();
        assert!((200..=400).contains(&n), "{n} events");
        assert!(s.contains("\"Purchase\"") && s.contains("\"Pro\"") && s.contains("true"));
        assert_eq!(sample_events(), s, "deterministic");
    }
}
