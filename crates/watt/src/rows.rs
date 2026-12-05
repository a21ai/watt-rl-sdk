//! Spec-driven rows sync: raw JSON Lines rows into the tape with nothing but a [`ProjectSpec`]
//! (its event schema and [`RowFormat`]), no compiled event type. A host (Mission Control) that
//! syncs a project this way picks up an edited project file as data: the agent pushes the new
//! spec (`watt-rl spec push`), the next [`sync_rows_with_stored_spec`] builds with it.
//!
//! The row format is [`RowFormat`]'s: `kind`, `ts_ms`, the entity as `"<key>":"<id>"` (hashed
//! as `"<key>:<id>"`; none = a global record), the group as `"<group>":"<id>"`, every schema
//! field by name. Each row encodes exactly as the project's `#[derive(watt::Event)]` type
//! encodes it ([`DynEvent::new`]): numbers are read as `f32` (the tape's precision) before
//! `symlog`, so a tape built here is bit-identical to the compiled loader's over the same rows,
//! under the same spec version.

use std::path::{Path, PathBuf};

use watt_rl_sdk::event::{DynEvent, Value};
use watt_rl_sdk::schema::json::{self, Value as Json};
use watt_rl_sdk::schema::spec::{FieldType, ProjectSpec, RowFormat};

use crate::{BuiltTape, Project, Synced};

/// `paths` with each directory replaced by its `*.jsonl` files sorted by name (name files by
/// time: `2026-12-04T10.jsonl`).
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

/// One row encoded by `spec` (see the module docs).
///
/// # Errors
/// Not a JSON object, a missing or unknown `kind`, a missing or non-integer `ts_ms`, several
/// entity keys, a bad id, or a field value of the wrong type or variant.
pub fn parse_row(spec: &ProjectSpec, fmt: &RowFormat, line: &str) -> Result<DynEvent, String> {
    let Json::Obj(row) = json::parse(line).map_err(|e| e.to_string())? else {
        return Err("not a JSON object".into());
    };
    let get = |k: &str| row.iter().find(|(n, _)| n == k).map(|(_, v)| v);
    let kind = match get("kind") {
        Some(Json::Str(k)) => k.as_str(),
        Some(v) => return Err(format!("`kind` must be a kind name, got {}", v.kind())),
        None => return Err("missing `kind`".into()),
    };
    let ts_ms = match get("ts_ms") {
        Some(Json::Num(n)) => n
            .parse::<i64>()
            .map_err(|_| format!("`ts_ms` must be integer milliseconds, got {n}"))?,
        Some(v) => return Err(format!("`ts_ms` must be a number, got {}", v.kind())),
        None => return Err("missing `ts_ms`".into()),
    };
    let mut entity = None;
    for key in &fmt.entities {
        if let Some(id) = id(get(key), key)? {
            if entity.is_some() {
                let keys: Vec<_> = fmt.entities.iter().map(|k| format!("`{k}`")).collect();
                return Err(format!("give one of {}, not several", keys.join(", ")));
            }
            entity = Some(watt_rl_sdk::fnv1a_64(format!("{key}:{id}").as_bytes()));
        }
    }
    let mut values: Vec<(&str, Value<'_>)> = Vec::with_capacity(spec.events.fields.len());
    let mut text = None;
    for f in &spec.events.fields {
        let Some(v) = get(&f.name) else { continue };
        let bad = || format!("field `{}` is {}, got {}", f.name, f.ty.as_str(), v.kind());
        let value = match (f.ty, v) {
            (_, Json::Null) => continue,
            // Read as f32 like the derive's `f32` field (serde's f64-then-cast).
            (FieldType::Number, Json::Num(n)) => {
                let x: f64 = n.parse().map_err(|_| bad())?;
                Value::Number(f64::from(x as f32))
            }
            (FieldType::Bool, Json::Bool(b)) => Value::Bool(*b),
            (FieldType::Category, Json::Str(s)) => Value::Category(s),
            (FieldType::Text, Json::Arr(q)) => {
                let q: Result<Vec<i8>, _> = q
                    .iter()
                    .map(|x| match x {
                        Json::Num(n) => n.parse::<i8>().map_err(|_| bad()),
                        _ => Err(bad()),
                    })
                    .collect();
                let q = q?;
                if q.len() != f.width as usize {
                    return Err(format!(
                        "field `{}` is {} i8 values wide (spec {}), got {}",
                        f.name,
                        f.width,
                        spec.version_id(),
                        q.len()
                    ));
                }
                text = Some(q);
                continue;
            }
            _ => return Err(bad()),
        };
        values.push((&f.name, value));
    }
    let mut ev = DynEvent::new(&spec.events, entity.unwrap_or(0), ts_ms, kind, &values)?;
    ev.global = entity.is_none();
    ev.group = match &fmt.group {
        Some(g) => id(get(g), g)?.map(|id| watt_rl_sdk::fnv1a_64(id.as_bytes())),
        None => None,
    };
    if let Some(q) = text {
        ev = ev.with_text(1.0 / 127.0, &q);
    }
    Ok(ev)
}

/// A string id (a number is its decimal text), or absent.
fn id<'a>(v: Option<&'a Json>, key: &str) -> Result<Option<&'a str>, String> {
    match v {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Str(s)) if !s.is_empty() => Ok(Some(s)),
        Some(Json::Num(n)) => Ok(Some(n)),
        Some(v) => Err(format!(
            "`{key}` must be a non-empty string id, got {}",
            v.kind()
        )),
    }
}

/// Build `spec`'s tape from `rows` under `dir`, offline (the `--local` of a spec as data).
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
/// (`GET /v1/projects/{p}/spec?model=M`: the last `watt-rl spec push` or sync). A host calls
/// this instead of linking the project's crate, so a project file edit needs no host build.
///
/// # Errors
/// Missing configuration, no stored spec, a spec without a row format, or [`sync_rows`].
pub fn sync_rows_with_stored_spec(
    project: &str,
    model: &str,
    rows: &[PathBuf],
) -> Result<Synced, String> {
    let cfg = watt_client::WattConfig::from_env(Some("watt-rl"))?;
    let spec = watt_client::WattControlClient::new(&cfg)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Event as _;

    #[derive(Clone, Copy, crate::Category)]
    enum K {
        A,
        B,
    }

    #[derive(crate::Event)]
    struct Ev {
        #[watt(entity)]
        id: u64,
        #[watt(ts)]
        ts_ms: i64,
        #[watt(kind)]
        kind: K,
        #[watt(group)]
        g: Option<String>,
        x: Option<f32>,
        on: Option<bool>,
        c: Option<K>,
    }

    fn spec() -> ProjectSpec {
        Project::new("p", "m")
            .outcome("o", crate::occurs(K::B).within(1000).at(K::A))
            .rows(&["user", "pair"])
            .spec::<Ev>(0)
            .unwrap()
    }

    #[test]
    fn a_row_encodes_like_the_derive() {
        let s = spec();
        let fmt = s.rows.as_ref().unwrap();
        assert_eq!(
            (fmt.entities.clone(), fmt.group.as_deref()),
            (vec!["user".to_string(), "pair".to_string()], Some("g"))
        );
        let row =
            r#"{"kind":"A","ts_ms":5,"user":"u1","g":"w","x":0.42,"on":true,"c":"B","junk":[1]}"#;
        let got = parse_row(&s, fmt, row).unwrap();
        let want = Ev {
            id: watt_rl_sdk::fnv1a_64(b"user:u1"),
            ts_ms: 5,
            kind: K::A,
            g: Some("w".into()),
            x: Some(0.42),
            on: Some(true),
            c: Some(K::B),
        };
        let (mut a, mut b) = ([9.0f32; 4], [9.0f32; 4]);
        want.encode(&mut a);
        crate::Event::encode(&got, &mut b);
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        assert_eq!(
            (got.entity, got.ts_ms, got.kind, got.group, got.global),
            (want.entity(), 5, 0, want.group(), false)
        );
        // No entity key: a global record; a number id is its decimal text; null = missing.
        let g = parse_row(&s, fmt, r#"{"kind":"B","ts_ms":6,"x":null}"#).unwrap();
        assert_eq!((g.entity, g.global, g.group), (0, true, None));
        let n = parse_row(&s, fmt, r#"{"kind":"B","ts_ms":6,"user":7}"#).unwrap();
        assert_eq!(n.entity, watt_rl_sdk::fnv1a_64(b"user:7"));
        for (bad, why) in [
            (
                r#"{"kind":"A","ts_ms":1,"user":"u","pair":"p"}"#,
                "not several",
            ),
            (r#"{"ts_ms":1}"#, "missing `kind`"),
            (r#"{"kind":"Z","ts_ms":1}"#, "`Z` is not in the schema"),
            (r#"{"kind":"A"}"#, "missing `ts_ms`"),
            (r#"{"kind":"A","ts_ms":1.5}"#, "integer"),
            (r#"{"kind":"A","ts_ms":1,"x":"s"}"#, "field `x` is number"),
            (r#"{"kind":"A","ts_ms":1,"on":1}"#, "field `on` is bool"),
            (r#"{"kind":"A","ts_ms":1,"c":"Z"}"#, "`Z` is not a variant"),
            (r#"{"kind":"A","ts_ms":1,"user":""}"#, "non-empty string id"),
            ("[1]", "not a JSON object"),
        ] {
            let e = parse_row(&s, fmt, bad).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// An event type with a `#[watt(text)]` embedding (`text`, the rows' key).
    #[derive(crate::Event)]
    struct Tx {
        #[watt(entity)]
        id: u64,
        #[watt(ts)]
        ts_ms: i64,
        #[watt(kind)]
        kind: K,
        x: Option<f32>,
        #[watt(text)]
        text: Option<Vec<i8>>,
    }

    fn text_spec(model: &str) -> Project {
        Project::new("p", "m")
            .outcome("o", crate::occurs(K::B).within(1000).at(K::A))
            .rows(&["user"])
            .text(128, model)
    }

    fn emb(n: usize, seed: usize) -> Vec<i8> {
        (0..n).map(|i| ((i * 37 + seed) % 255) as i8).collect()
    }

    #[test]
    fn a_declared_text_width_and_model_are_the_specs() {
        let s = text_spec("emb-a").spec::<Tx>(0).unwrap();
        assert_eq!(
            (s.events.emb_dim, s.events.emb_model.as_deref()),
            (128, Some("emb-a"))
        );
        let text = s.events.fields.iter().find(|f| f.name == "text").unwrap();
        assert_eq!((text.ty, text.width), (FieldType::Text, 128));
        // The rows' width does not move the spec; another width is refused.
        assert_eq!(text_spec("emb-a").spec::<Tx>(128).unwrap(), s);
        let e = text_spec("emb-a").spec::<Tx>(64).unwrap_err();
        assert!(e.contains("64-wide") && e.contains(".text(128"), "{e}");
        // The model is part of the spec version.
        let v = |m: &str| text_spec(m).spec::<Tx>(0).unwrap().version_id();
        assert_eq!(v("emb-a"), v("emb-a"));
        assert_ne!(v("emb-a"), v("emb-b"));
        // Undeclared: the rows' width, no model, no key in the JSON.
        let bare = Project::new("p", "m")
            .outcome("o", crate::occurs(K::B).within(1000).at(K::A))
            .spec::<Tx>(0)
            .unwrap();
        assert_eq!(
            (bare.events.emb_dim, bare.events.emb_model.as_deref()),
            (0, None)
        );
        assert!(!bare.to_json().contains("emb_model"));
        assert_eq!(ProjectSpec::from_json(&s.to_json()).unwrap(), s);
    }

    #[test]
    fn a_text_row_parses_at_the_declared_width_only() {
        let s = text_spec("emb-a").spec::<Tx>(0).unwrap();
        let fmt = s.rows.as_ref().unwrap();
        let q = emb(128, 3);
        let row = format!(r#"{{"kind":"A","ts_ms":5,"user":"u1","x":1.5,"text":{q:?}}}"#);
        let got = parse_row(&s, fmt, &row).unwrap();
        let want = Tx {
            id: watt_rl_sdk::fnv1a_64(b"user:u1"),
            ts_ms: 5,
            kind: K::A,
            x: Some(1.5),
            text: Some(q),
        };
        assert_eq!(crate::Event::text(&got), want.text());
        let plain = parse_row(&s, fmt, r#"{"kind":"A","ts_ms":5,"user":"u1"}"#).unwrap();
        assert_eq!(crate::Event::text(&plain), None);
        let narrow = format!(
            r#"{{"kind":"A","ts_ms":5,"user":"u1","text":{:?}}}"#,
            emb(64, 0)
        );
        let e = parse_row(&s, fmt, &narrow).unwrap_err();
        assert!(
            e.contains("128 i8 values wide") && e.contains("got 64"),
            "{e}"
        );
    }

    #[test]
    fn text_rows_build_the_same_tape_compiled_and_as_data() {
        let day = 86_400_000;
        let mut evs = Vec::new();
        let mut lines = String::new();
        for d in 0..6i64 {
            for u in 0..4i64 {
                let ts = d * day + u * 1000;
                let (kind, kn) = if u % 2 == 0 { (K::A, "A") } else { (K::B, "B") };
                let text = (u < 2).then(|| emb(128, (d * 4 + u) as usize));
                let mut line = format!(r#"{{"kind":"{kn}","ts_ms":{ts},"user":"u{u}","x":{u}"#);
                if let Some(q) = &text {
                    line += &format!(r#","text":{q:?}"#);
                }
                lines += &(line + "}\n");
                evs.push(Tx {
                    id: watt_rl_sdk::fnv1a_64(format!("user:u{u}").as_bytes()),
                    ts_ms: ts,
                    kind,
                    x: Some(u as f32),
                    text,
                });
            }
        }
        let dir = std::env::temp_dir().join(format!("watt_rows_text_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rows = dir.join("rows.jsonl");
        std::fs::write(&rows, &lines).unwrap();
        let (spec_c, tape_c) = text_spec("emb-a")
            .events(&evs)
            .build_local(&dir.join("compiled"))
            .unwrap();
        let (spec_g, tape_g) =
            build_rows_local(&spec_c, std::slice::from_ref(&rows), &dir.join("generic")).unwrap();
        assert_eq!(spec_g, spec_c);
        assert_eq!((tape_c.emb_dim, tape_g.emb_dim), (128, 128));
        let files = |sub: &str| {
            let mut v: Vec<_> = std::fs::read_dir(dir.join(sub))
                .unwrap()
                .map(|e| e.unwrap().path())
                .map(|p| {
                    (
                        p.file_name().unwrap().to_owned(),
                        std::fs::read(&p).unwrap(),
                    )
                })
                .collect();
            v.sort();
            v
        };
        let (fc, fg) = (files("compiled"), files("generic"));
        assert!(fc.len() >= 3);
        assert!(fc == fg, "tapes differ");
        // A 64-wide embedding among 128-wide ones is refused on the compiled path too.
        evs[1].text = Some(emb(64, 0));
        let e = text_spec("emb-a")
            .events(&evs)
            .build_local(&dir.join("bad"))
            .unwrap_err();
        assert!(e.contains("64-wide"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_spec_without_a_row_format_says_how_to_add_one() {
        let mut s = spec();
        s.rows = None;
        let e = load_rows(&s, &[PathBuf::from("/nonexistent.jsonl")]).unwrap_err();
        assert!(e.contains(".rows(") && e.contains("spec push"), "{e}");
    }
}
