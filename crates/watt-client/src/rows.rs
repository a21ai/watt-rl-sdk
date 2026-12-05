//! Spec-driven JSONL row loading and zero-code tape sync ([`sync_rows_with_stored_spec`]).

use std::path::{Path, PathBuf};

use watt_rl_sdk::event::DynEvent;
use watt_rl_sdk::schema::spec::{ProjectSpec, RowFormat};

use crate::{BuiltTape, Project, Synced, WattConfig, WattControlClient};

/// `paths` with each directory replaced by its `*.jsonl` files sorted by name.
///
/// # Errors
/// An unreadable directory, or no files at all.
pub fn row_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for p in paths {
        if !p.is_dir() {
            out.push(p.clone());
            continue;
        }
        let err = |e: std::io::Error| format!("{}: {e}", p.display());
        let mut dir = Vec::new();
        for entry in std::fs::read_dir(p).map_err(err)? {
            let path = entry.map_err(err)?.path();
            if path.is_file() && path.extension().is_some_and(|x| x == "jsonl") {
                dir.push(path);
            }
        }
        dir.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        out.extend(dir);
    }
    if out.is_empty() {
        let shown: Vec<_> = paths.iter().map(|p| p.display().to_string()).collect();
        return Err(format!("no *.jsonl rows in {}", shown.join(" ")));
    }
    Ok(out)
}

/// Every row of `paths` ([`row_files`]) as `(entity events, global events)`, each in file
/// order, encoded by `spec`. Blank lines are skipped; unknown keys are ignored.
///
/// # Errors
/// A spec without [`ProjectSpec::rows`], an unreadable path, or `file:line: why` for a bad row.
pub fn load_rows(
    spec: &ProjectSpec,
    paths: &[PathBuf],
) -> Result<(Vec<DynEvent>, Vec<DynEvent>), String> {
    let fmt = row_format(spec)?;
    let (mut events, mut global) = (Vec::new(), Vec::new());
    for file in row_files(paths)? {
        let text =
            std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let ev = parse_row(spec, fmt, line)
                .map_err(|e| format!("{}:{}: {e}", file.display(), i + 1))?;
            if ev.global {
                global.push(ev);
            } else {
                events.push(ev);
            }
        }
    }
    Ok((events, global))
}

fn row_format(spec: &ProjectSpec) -> Result<&RowFormat, String> {
    spec.rows.as_ref().ok_or_else(|| {
        format!(
            "spec {} ({}/{}) declares no row format: add `.rows(&[..entity keys])` to the \
             project file, then `watt-rl spec push`",
            spec.version_id(),
            spec.project,
            spec.model
        )
    })
}

/// One row encoded by `spec`.
///
/// # Errors
/// Not a JSON object, a missing or unknown `kind`, a missing or non-integer `ts_ms`, several
/// entity keys, a bad id, or a field value of the wrong type or variant.
pub fn parse_row(spec: &ProjectSpec, fmt: &RowFormat, line: &str) -> Result<DynEvent, String> {
    watt_rl_sdk::event::parse_row(&spec.events, fmt, line)
}

/// Build `spec`'s tape from `rows` under `dir`, offline.
///
/// # Errors
/// See [`load_rows`] and [`Project::build_local`].
pub fn build_rows_local(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    dir: &Path,
) -> Result<(ProjectSpec, BuiltTape), String> {
    let (events, global) = load_rows(spec, rows)?;
    Project::from_spec(spec.clone())
        .events(&events)
        .global(&global)
        .build_local(dir)
}

/// Build `spec`'s tape from `rows` and sync it ([`Project::sync`]'s configuration).
///
/// # Errors
/// See [`load_rows`] and [`Project::sync`].
pub fn sync_rows(spec: &ProjectSpec, rows: &[PathBuf]) -> Result<Synced, String> {
    let (events, global) = load_rows(spec, rows)?;
    Project::from_spec(spec.clone())
        .events(&events)
        .global(&global)
        .sync()
}

/// [`sync_rows`] with the latest spec Watt stores for `model` of `project`
/// (`GET /v1/projects/{p}/spec?model=M`).
///
/// # Errors
/// Missing configuration, no stored spec, a spec without a row format, or [`sync_rows`].
pub fn sync_rows_with_stored_spec(
    project: &str,
    model: &str,
    rows: &[PathBuf],
) -> Result<Synced, String> {
    let cfg = WattConfig::from_env(Some("watt-rl"))?;
    let spec = WattControlClient::new(&cfg)
        .fetch_spec(project, model)?
        .ok_or_else(|| {
            format!("Watt stores no spec for {project}/{model}: `watt-rl spec push` one")
        })?;
    if spec.project != project || spec.model != model {
        return Err(format!(
            "stored spec is {}/{}, asked for {project}/{model}",
            spec.project, spec.model
        ));
    }
    sync_rows(&spec, rows)
}
