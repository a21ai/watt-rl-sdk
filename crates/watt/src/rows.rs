//! Spec-driven rows sync: raw JSON Lines rows into the tape with nothing but a `ProjectSpec`.
//! Implementation lives in `watt_client::rows` so `watt-rl sync` shares the exact same path.

pub use watt_client::rows::{
    build_rows_local, load_rows, parse_row, row_files, sync_rows, sync_rows_with_stored_spec,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Event as _, Project, ProjectSpec};
    use std::path::PathBuf;
    use watt_rl_sdk::schema::spec::FieldType;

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
        Project::<Ev>::new("p", "m")
            .outcome("o", crate::occurs(K::B).within(1000).at(K::A))
            .rows(&["user", "pair"])
            .spec(0)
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

    fn text_spec<'a>(model: &str) -> Project<'a, Tx> {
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
        let s = text_spec("emb-a").spec(0).unwrap();
        assert_eq!(
            (s.events.emb_dim, s.events.emb_model.as_deref()),
            (128, Some("emb-a"))
        );
        let text = s.events.fields.iter().find(|f| f.name == "text").unwrap();
        assert_eq!((text.ty, text.width), (FieldType::Text, 128));
        // The rows' width does not move the spec; another width is refused.
        assert_eq!(text_spec("emb-a").spec(128).unwrap(), s);
        let e = text_spec("emb-a").spec(64).unwrap_err();
        assert!(e.contains("64-wide") && e.contains(".text(128"), "{e}");
        // The model is part of the spec version.
        let v = |m: &str| text_spec(m).spec(0).unwrap().version_id();
        assert_eq!(v("emb-a"), v("emb-a"));
        assert_ne!(v("emb-a"), v("emb-b"));
        // Undeclared: the rows' width, no model, no key in the JSON.
        let bare = Project::<Tx>::new("p", "m")
            .outcome("o", crate::occurs(K::B).within(1000).at(K::A))
            .spec(0)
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
        let s = text_spec("emb-a").spec(0).unwrap();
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
