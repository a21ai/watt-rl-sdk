//! Spec-driven JSONL row loading and zero-code tape sync ([`sync_rows_with_stored_spec`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use watt_rl_sdk::event::DynEvent;
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::schema::spec::{ProjectSpec, RowFormat};

use crate::{BuiltTape, Project, Synced, WattConfig, WattControlClient};

/// Key identifying a row for additive overlay merges: `(entity hash or None for global, ts_ms)`.
type RowKey = (Option<u64>, i64);

/// One additive overlay record parsed from an overlay JSONL file.
struct OverlayRow {
    kind: Option<String>,
    fields: Map<String, Value>,
    raw: String,
    loc: String,
    matched: bool,
}

/// Summary of overlay resolution returned alongside loaded events.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverlayStats {
    /// Overlay rows merged onto at least one base row by `(entity, ts_ms)`.
    pub merged: usize,
    /// Overlay rows with `kind` that matched no base row and were added as standalone events.
    pub added: usize,
    /// Overlay rows without `kind` that matched no base row and were skipped.
    pub unmatched: usize,
}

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
    let (events, global, _) = load_rows_with_overlays(spec, paths, &[])?;
    Ok((events, global))
}

/// [`load_rows`] plus additive JSONL `overlays` merged onto base rows by `(entity, ts_ms)`.
///
/// Overlay rows without `kind` patch every base row matching `(entity, ts_ms)`; non-null overlay
/// fields overwrite or extend base fields (later overlay wins). Overlay rows with `kind` patch
/// matching `(entity, ts_ms, kind)` base rows, or are appended as standalone events when none
/// match. A `kind`-less row in a positional base file also patches matching base rows (erroring
/// if it matches none).
///
/// # Errors
/// Same as [`load_rows`], plus malformed overlay lines or an unmatched inline `kind`-less row.
pub fn load_rows_with_overlays(
    spec: &ProjectSpec,
    paths: &[PathBuf],
    overlays: &[PathBuf],
) -> Result<(Vec<DynEvent>, Vec<DynEvent>, OverlayStats), String> {
    let fmt = row_format(spec)?;
    let base_files = row_files(paths)?;
    let mut map: HashMap<RowKey, Vec<OverlayRow>> = HashMap::new();
    let mut order: Vec<(RowKey, usize)> = Vec::new();
    if !overlays.is_empty() {
        for file in row_files(overlays)? {
            collect_overlays(&file, fmt, &mut map, &mut order)?;
        }
    }
    // Fast single pass when no overlays exist; if a positional file contains `kind`-less patch
    // rows, collect them and re-run with them in the overlay map.
    let mut inline_patches: Vec<(RowKey, OverlayRow)> = Vec::new();
    if map.is_empty() {
        let (mut events, mut global) = (Vec::new(), Vec::new());
        for file in &base_files {
            let text =
                std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
            for (i, line) in text.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let loc = format!("{}:{}", file.display(), i + 1);
                match parse_row(spec, fmt, line) {
                    Ok(ev) if inline_patches.is_empty() => push_ev(&mut events, &mut global, ev),
                    Ok(_) => {}
                    Err(e) if e == "missing `kind`" => {
                        let (key, ov) = parse_overlay_line(line, &loc, fmt)?;
                        inline_patches.push((key, ov));
                    }
                    Err(e) => return Err(format!("{loc}: {e}")),
                }
            }
        }
        if inline_patches.is_empty() {
            return Ok((events, global, OverlayStats::default()));
        }
        for (key, ov) in inline_patches {
            let bucket = map.entry(key).or_default();
            order.push((key, bucket.len()));
            bucket.push(ov);
        }
        let (events, global, stats) =
            load_with_overlay_map(spec, fmt, &base_files, &mut map, &order, true)?;
        return Ok((events, global, stats));
    }
    load_with_overlay_map(spec, fmt, &base_files, &mut map, &order, false)
}

fn load_with_overlay_map(
    spec: &ProjectSpec,
    fmt: &RowFormat,
    base_files: &[PathBuf],
    map: &mut HashMap<RowKey, Vec<OverlayRow>>,
    order: &[(RowKey, usize)],
    strict_unmatched: bool,
) -> Result<(Vec<DynEvent>, Vec<DynEvent>, OverlayStats), String> {
    let (mut events, mut global) = (Vec::new(), Vec::new());
    for file in base_files {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let loc = format!("{}:{}", file.display(), i + 1);
            let mut obj = parse_json_obj(line).map_err(|e| format!("{loc}: {e}"))?;
            // Skip `kind`-less inline patch rows already collected into `map`.
            if strict_unmatched && !obj.contains_key("kind") {
                continue;
            }
            let key = extract_row_key(&obj, fmt).map_err(|e| format!("{loc}: {e}"))?;
            let merged = if let Some(bucket) = map.get_mut(&key) {
                let row_kind = obj.get("kind").and_then(Value::as_str).map(str::to_owned);
                let mut touched = false;
                for ov in bucket.iter_mut() {
                    if ov.kind.is_none() || ov.kind == row_kind {
                        for (k, v) in &ov.fields {
                            if !v.is_null() {
                                obj.insert(k.clone(), v.clone());
                            }
                        }
                        ov.matched = true;
                        touched = true;
                    }
                }
                touched
            } else {
                false
            };
            let ev = if merged {
                let serialized = serde_json::to_string(&Value::Object(obj))
                    .map_err(|e| format!("{loc}: {e}"))?;
                parse_row(spec, fmt, &serialized)
            } else {
                parse_row(spec, fmt, line)
            }
            .map_err(|e| format!("{loc}: {e}"))?;
            push_ev(&mut events, &mut global, ev);
        }
    }
    let mut stats = OverlayStats::default();
    for &(key, idx) in order {
        let ov = &map[&key][idx];
        if ov.matched {
            stats.merged += 1;
        } else if ov.kind.is_some() {
            let ev = parse_row(spec, fmt, &ov.raw).map_err(|e| format!("{}: {e}", ov.loc))?;
            push_ev(&mut events, &mut global, ev);
            stats.added += 1;
        } else if strict_unmatched {
            return Err(format!("{}: missing `kind`", ov.loc));
        } else {
            stats.unmatched += 1;
        }
    }
    Ok((events, global, stats))
}

fn push_ev(events: &mut Vec<DynEvent>, global: &mut Vec<DynEvent>, ev: DynEvent) {
    if ev.global {
        global.push(ev);
    } else {
        events.push(ev);
    }
}

fn collect_overlays(
    file: &Path,
    fmt: &RowFormat,
    map: &mut HashMap<RowKey, Vec<OverlayRow>>,
    order: &mut Vec<(RowKey, usize)>,
) -> Result<(), String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let loc = format!("{}:{}", file.display(), i + 1);
        let (key, ov) = parse_overlay_line(line, &loc, fmt)?;
        let bucket = map.entry(key).or_default();
        order.push((key, bucket.len()));
        bucket.push(ov);
    }
    Ok(())
}

fn parse_overlay_line(
    line: &str,
    loc: &str,
    fmt: &RowFormat,
) -> Result<(RowKey, OverlayRow), String> {
    let mut obj = parse_json_obj(line).map_err(|e| format!("{loc}: {e}"))?;
    let key = extract_row_key(&obj, fmt).map_err(|e| format!("{loc}: {e}"))?;
    let kind = match obj.remove("kind") {
        None | Some(Value::Null) => None,
        Some(Value::String(k)) => Some(k),
        Some(v) => return Err(format!("{loc}: `kind` must be a kind name, got {v}")),
    };
    obj.remove("ts_ms");
    for k in &fmt.entities {
        obj.remove(k);
    }
    Ok((
        key,
        OverlayRow {
            kind,
            fields: obj,
            raw: line.to_owned(),
            loc: loc.to_owned(),
            matched: false,
        },
    ))
}

fn parse_json_obj(line: &str) -> Result<Map<String, Value>, String> {
    match serde_json::from_str::<Value>(line).map_err(|e| e.to_string())? {
        Value::Object(m) => Ok(m),
        _ => Err("not a JSON object".into()),
    }
}

fn extract_row_key(obj: &Map<String, Value>, fmt: &RowFormat) -> Result<RowKey, String> {
    let ts_ms = match obj.get("ts_ms") {
        Some(Value::Number(n)) => n
            .as_i64()
            .ok_or_else(|| format!("`ts_ms` must be integer milliseconds, got {n}"))?,
        Some(v) => return Err(format!("`ts_ms` must be a number, got {v}")),
        None => return Err("missing `ts_ms`".into()),
    };
    let mut entity = None;
    for key in &fmt.entities {
        let id = match obj.get(key) {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
            Some(Value::Number(n)) => Some(n.to_string()),
            Some(v) => return Err(format!("`{key}` must be a non-empty string id, got {v}")),
        };
        if let Some(id) = id {
            if entity.is_some() {
                let keys: Vec<_> = fmt.entities.iter().map(|k| format!("`{k}`")).collect();
                return Err(format!("give one of {}, not several", keys.join(", ")));
            }
            entity = Some(fnv1a_64(format!("{key}:{id}").as_bytes()));
        }
    }
    Ok((entity, ts_ms))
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
    build_rows_local_with_overlays(spec, rows, &[], dir).map(|(s, t, _)| (s, t))
}

/// [`build_rows_local`] with additive JSONL `overlays` merged by `(entity, ts_ms)`.
///
/// # Errors
/// See [`load_rows_with_overlays`] and [`Project::build_local`].
pub fn build_rows_local_with_overlays(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    dir: &Path,
) -> Result<(ProjectSpec, BuiltTape, OverlayStats), String> {
    let (events, global, stats) = load_rows_with_overlays(spec, rows, overlays)?;
    let (spec, tape) = Project::from_spec(spec.clone())
        .events(&events)
        .global(&global)
        .build_local(dir)?;
    Ok((spec, tape, stats))
}

/// Build `spec`'s tape from `rows` and sync it ([`Project::sync`]'s configuration).
///
/// # Errors
/// See [`load_rows`] and [`Project::sync`].
pub fn sync_rows(spec: &ProjectSpec, rows: &[PathBuf]) -> Result<Synced, String> {
    sync_rows_with_overlays(spec, rows, &[]).map(|(s, _)| s)
}

/// [`sync_rows`] with additive JSONL `overlays` merged by `(entity, ts_ms)`.
///
/// # Errors
/// See [`load_rows_with_overlays`] and [`Project::sync`].
pub fn sync_rows_with_overlays(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
) -> Result<(Synced, OverlayStats), String> {
    let (events, global, stats) = load_rows_with_overlays(spec, rows, overlays)?;
    let synced = Project::from_spec(spec.clone())
        .events(&events)
        .global(&global)
        .sync()?;
    Ok((synced, stats))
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
    sync_rows_with_stored_spec_overlays(project, model, rows, &[]).map(|(s, _)| s)
}

/// [`sync_rows_with_stored_spec`] with additive JSONL `overlays` merged by `(entity, ts_ms)`.
///
/// # Errors
/// Same as [`sync_rows_with_stored_spec`] plus overlay errors.
pub fn sync_rows_with_stored_spec_overlays(
    project: &str,
    model: &str,
    rows: &[PathBuf],
    overlays: &[PathBuf],
) -> Result<(Synced, OverlayStats), String> {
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
    sync_rows_with_overlays(&spec, rows, overlays)
}
