//! Mission Control's raw rows (JSON Lines) into [`FleetEvent`]s: the row format is in the crate
//! docs. The fleet never links this SDK; it writes rows, a sync binary reads them.

use crate::{job, node, pair, FleetEvent, Kind};
use serde_json::{Map, Value};
use std::path::PathBuf;

/// Every row of `paths` (files, or directories: their `*.jsonl` files sorted by name) as
/// `(entity events, global FleetTick events)`, each in file order. Blank lines are skipped;
/// unknown fields are ignored.
///
/// # Errors
/// An unreadable path, or `file:line: why` for a bad row.
pub fn load_jsonl(paths: &[PathBuf]) -> Result<(Vec<FleetEvent>, Vec<FleetEvent>), String> {
    let (mut events, mut ticks) = (Vec::new(), Vec::new());
    for file in files(paths)? {
        let text =
            std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let ev = parse_row(line).map_err(|e| format!("{}:{}: {e}", file.display(), i + 1))?;
            if ev.kind == Kind::FleetTick {
                ticks.push(ev);
            } else {
                events.push(ev);
            }
        }
    }
    Ok((events, ticks))
}

/// `paths` with each directory replaced by its `*.jsonl` files, sorted by name.
fn files(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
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

/// One row: the entity from `node` | `job` | `pair` (`<job>@<node>`), the group from `want`,
/// every other field by its [`FleetEvent`] name.
///
/// # Errors
/// Not a JSON object, a bad entity or `want`, a missing `kind`/`ts_ms`, or a mistyped field.
pub fn parse_row(line: &str) -> Result<FleetEvent, String> {
    let Value::Object(mut row) = serde_json::from_str(line).map_err(|e| e.to_string())? else {
        return Err("not a JSON object".into());
    };
    let (n, j, p) = (
        id(&mut row, "node")?,
        id(&mut row, "job")?,
        id(&mut row, "pair")?,
    );
    let entity = match (n, j, p) {
        (Some(n), None, None) => node(&n),
        (None, Some(j), None) => job(&j),
        (None, None, Some(p)) => {
            let (j, n) = p.split_once('@').ok_or("`pair` must be \"<job>@<node>\"")?;
            pair(j, n)
        }
        (None, None, None) => 0,
        _ => return Err("give one of `node`, `job`, `pair`, not several".into()),
    };
    let group = id(&mut row, "want")?;
    row.insert("id".into(), entity.into());
    row.insert("want".into(), group.into());
    let ev: FleetEvent = serde_json::from_value(Value::Object(row)).map_err(|e| e.to_string())?;
    if (ev.kind == Kind::FleetTick) != (entity == 0) {
        return Err(if entity == 0 {
            format!("a {:?} row needs `node`, `job` or `pair`", ev.kind)
        } else {
            "a FleetTick row is global: no `node`, `job` or `pair`".into()
        });
    }
    Ok(ev)
}

/// Remove `key` from `row`: a string id (a number is taken as its decimal text), or absent.
fn id(row: &mut Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match row.remove(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if !s.is_empty() => Ok(Some(s)),
        Some(Value::Number(n)) => Ok(Some(n.to_string())),
        Some(v) => Err(format!("`{key}` must be a non-empty string id, got {v}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_group_and_errors() {
        let ev = parse_row(
            r#"{"kind":"JobOffer","ts_ms":5,"pair":"j1@n1","want":"w1","chosen":true,"x":1}"#,
        )
        .unwrap();
        assert_eq!(
            (ev.id, ev.want, ev.chosen),
            (pair("j1", "n1"), Some("w1".to_string()), Some(true))
        );
        let ev =
            parse_row(r#"{"kind":"NodeSample","ts_ms":1,"node":"n1","gpu":"Cuda","usd_hr":2}"#)
                .unwrap();
        assert_eq!((ev.id, ev.usd_hr), (node("n1"), Some(2.0)));
        for (bad, why) in [
            (r#"{"kind":"NodeSample","ts_ms":1}"#, "needs `node`"),
            (r#"{"kind":"FleetTick","ts_ms":1,"node":"n"}"#, "global"),
            (
                r#"{"kind":"NodeSample","ts_ms":1,"node":"n","job":"j"}"#,
                "not several",
            ),
            (
                r#"{"kind":"JobOffer","ts_ms":1,"pair":"j"}"#,
                "<job>@<node>",
            ),
            (r#"{"kind":"Nope","ts_ms":1,"node":"n"}"#, "Nope"),
            (r#"{"ts_ms":1,"node":"n"}"#, "kind"),
            (r#"{"kind":"NodeSample","node":"n"}"#, "ts_ms"),
            (
                r#"{"kind":"NodeSample","ts_ms":1,"node":"n","usd_hr":"x"}"#,
                "invalid type",
            ),
            ("[1]", "not a JSON object"),
        ] {
            let e = parse_row(bad).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    #[test]
    fn directory_is_sorted_jsonl_only() {
        let dir = std::env::temp_dir().join(format!("watt_fleet_jsonl_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tick = r#"{"kind":"FleetTick","ts_ms":3,"net_usd":1.5}"#;
        std::fs::write(dir.join("b.jsonl"), format!("\n{tick}\n")).unwrap();
        std::fs::write(
            dir.join("a.jsonl"),
            r#"{"kind":"NodeOnline","ts_ms":2,"node":"n"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("c.txt"), "junk").unwrap();
        let (ev, ticks) = load_jsonl(std::slice::from_ref(&dir)).unwrap();
        assert_eq!((ev.len(), ticks.len(), ticks[0].net_usd), (1, 1, Some(1.5)));
        std::fs::write(dir.join("b.jsonl"), format!("{tick}\n\n{{\"kind\":1}}\n")).unwrap();
        let e = load_jsonl(std::slice::from_ref(&dir)).unwrap_err();
        assert!(e.contains("b.jsonl:3: "), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
