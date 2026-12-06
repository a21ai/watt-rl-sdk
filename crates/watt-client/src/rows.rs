//! Spec-driven JSONL row loading (with additive overlays) and zero-code tape sync.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use watt_rl_sdk::event::DynEvent;
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::schema::spec::{ProjectSpec, RowFormat};

use crate::{BuiltTape, Project, Synced, WattConfig, WattControlClient};

type RowKey = (Option<u64>, i64);

struct OverlayRow {
    kind: Option<String>,
    fields: Map<String, Value>,
    raw: String,
    loc: String,
    matched: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverlayStats {
    pub merged: usize,
    pub added: usize,
    pub unmatched: usize,
}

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

fn each_line(
    files: &[PathBuf],
    mut f: impl FnMut(&str, &str) -> Result<(), String>,
) -> Result<(), String> {
    for file in files {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
        for (i, line) in text.lines().enumerate() {
            if !line.trim().is_empty() {
                f(&format!("{}:{}", file.display(), i + 1), line)?;
            }
        }
    }
    Ok(())
}

fn push_ev(events: &mut Vec<DynEvent>, global: &mut Vec<DynEvent>, ev: DynEvent) {
    if ev.global {
        global.push(ev);
    } else {
        events.push(ev);
    }
}

fn push_overlay(
    map: &mut HashMap<RowKey, Vec<OverlayRow>>,
    order: &mut Vec<(RowKey, usize)>,
    key: RowKey,
    ov: OverlayRow,
) {
    let bucket = map.entry(key).or_default();
    order.push((key, bucket.len()));
    bucket.push(ov);
}

pub fn load_rows(
    spec: &ProjectSpec,
    paths: &[PathBuf],
) -> Result<(Vec<DynEvent>, Vec<DynEvent>), String> {
    load_rows_with_overlays(spec, paths, &[]).map(|(e, g, _)| (e, g))
}

pub fn load_rows_with_overlays(
    spec: &ProjectSpec,
    paths: &[PathBuf],
    overlays: &[PathBuf],
) -> Result<(Vec<DynEvent>, Vec<DynEvent>, OverlayStats), String> {
    let fmt = spec.rows.as_ref().ok_or_else(|| {
        format!("spec {} ({}/{}) declares no row format: add `.rows(&[..entity keys])` to the project file, then `watt-rl spec push`", spec.version_id(), spec.project, spec.model)
    })?;
    let base_files = row_files(paths)?;
    let (mut map, mut order) = (HashMap::new(), Vec::new());
    if !overlays.is_empty() {
        each_line(&row_files(overlays)?, |loc, line| {
            let (k, ov) = parse_overlay_line(line, loc, fmt)?;
            push_overlay(&mut map, &mut order, k, ov);
            Ok(())
        })?;
    }
    let mut strict = false;
    if map.is_empty() {
        let (mut events, mut global, mut inline) = (Vec::new(), Vec::new(), Vec::new());
        each_line(&base_files, |loc, line| match parse_row(spec, fmt, line) {
            Ok(ev) if inline.is_empty() => {
                push_ev(&mut events, &mut global, ev);
                Ok(())
            }
            Ok(_) => Ok(()),
            Err(e) if e == "missing `kind`" => {
                inline.push(parse_overlay_line(line, loc, fmt)?);
                Ok(())
            }
            Err(e) => Err(format!("{loc}: {e}")),
        })?;
        if inline.is_empty() {
            return Ok((events, global, OverlayStats::default()));
        }
        for (k, ov) in inline {
            push_overlay(&mut map, &mut order, k, ov);
        }
        strict = true;
    }
    let (mut events, mut global) = (Vec::new(), Vec::new());
    each_line(&base_files, |loc, line| {
        let mut obj = parse_json_obj(line).map_err(|e| format!("{loc}: {e}"))?;
        if strict && !obj.contains_key("kind") {
            return Ok(());
        }
        let key = extract_row_key(&obj, fmt).map_err(|e| format!("{loc}: {e}"))?;
        let mut keys = vec![key];
        if let Some(t) = key.0.map(|e| u64::from(watt_rl_sdk::mind::tenant_id(e))) {
            keys.push((Some(t), key.1));
            keys.push((Some(fnv1a_64(format!("entity:{t}").as_bytes())), key.1));
        }
        let mut merged = false;
        let row_kind = obj.get("kind").and_then(Value::as_str).map(str::to_owned);
        for k in keys {
            if let Some(bucket) = map.get_mut(&k) {
                for ov in bucket.iter_mut() {
                    if ov.kind.is_none() || ov.kind == row_kind {
                        for (f, v) in &ov.fields {
                            if !v.is_null() {
                                obj.insert(f.clone(), v.clone());
                            }
                        }
                        (ov.matched, merged) = (true, true);
                    }
                }
            }
        }
        let ev = if merged {
            let s =
                serde_json::to_string(&Value::Object(obj)).map_err(|e| format!("{loc}: {e}"))?;
            parse_row(spec, fmt, &s)
        } else {
            parse_row(spec, fmt, line)
        }
        .map_err(|e| format!("{loc}: {e}"))?;
        push_ev(&mut events, &mut global, ev);
        Ok(())
    })?;
    let mut stats = OverlayStats::default();
    for &(key, idx) in &order {
        let ov = &map[&key][idx];
        if ov.matched {
            stats.merged += 1;
        } else if ov.kind.is_some() {
            push_ev(
                &mut events,
                &mut global,
                parse_row(spec, fmt, &ov.raw).map_err(|e| format!("{}: {e}", ov.loc))?,
            );
            stats.added += 1;
        } else if strict {
            return Err(format!("{}: missing `kind`", ov.loc));
        } else {
            stats.unmatched += 1;
        }
    }
    Ok((events, global, stats))
}

fn parse_overlay_line(
    line: &str,
    loc: &str,
    fmt: &RowFormat,
) -> Result<(RowKey, OverlayRow), String> {
    let mut obj = parse_json_obj(line).map_err(|e| format!("{loc}: {e}"))?;
    let mut key = extract_row_key(&obj, fmt).map_err(|e| format!("{loc}: {e}"))?;
    if let (None, Some(id)) = (key.0, obj.get("entity").and_then(Value::as_u64)) {
        obj.remove("entity");
        key.0 = Some(id);
    }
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
            raw: line.into(),
            loc: loc.into(),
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

pub fn parse_row(spec: &ProjectSpec, fmt: &RowFormat, line: &str) -> Result<DynEvent, String> {
    watt_rl_sdk::event::parse_row(&spec.events, fmt, line)
}

pub fn build_rows_local(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    dir: &Path,
) -> Result<(ProjectSpec, BuiltTape), String> {
    build_rows_local_with_overlays(spec, rows, &[], dir).map(|(s, t, _)| (s, t))
}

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

pub fn sync_rows(spec: &ProjectSpec, rows: &[PathBuf]) -> Result<Synced, String> {
    sync_rows_with_overlays(spec, rows, &[]).map(|(s, _)| s)
}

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

pub fn sync_rows_with_stored_spec(
    project: &str,
    model: &str,
    rows: &[PathBuf],
) -> Result<Synced, String> {
    sync_rows_with_stored_spec_overlays(project, model, rows, &[]).map(|(s, _)| s)
}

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
