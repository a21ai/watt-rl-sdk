//! Simulator cartridges: content-addressed shared libraries published per target triple
//! under `cartridges/<library>/manifest.json` and resolved/verified locally.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::wire::{blob_key, is_sha256_hex, ArtifactKind, ArtifactRef};

use crate::auth::{now_ms, sha256_hex, watt_home};
use crate::{ContentStore, WattConfig, WattTransport};

pub const DEFAULT_PREFIX: &str = "watt_env";
pub const MANIFEST_SCHEMA: u32 = 1;

#[must_use]
pub fn manifest_key(library: &str) -> String {
    format!("cartridges/{library}/manifest.json")
}

#[must_use]
pub fn host_triple() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

#[must_use]
pub fn cache_dir() -> PathBuf {
    std::env::var_os("WATT_CARTRIDGE_CACHE")
        .filter(|v| !v.is_empty())
        .map_or_else(|| watt_home().join("cartridges"), PathBuf::from)
}

pub fn validate_library(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b));
    ok.then_some(()).ok_or_else(|| {
        format!("cartridge library name `{name}`: use letters, digits, `_`, `-`, `.`")
    })
}

pub fn parse_simulator(name: &str) -> Result<(String, String), String> {
    let (lib, prefix) = name.split_once(':').unwrap_or((name, DEFAULT_PREFIX));
    let (lib, prefix) = (lib.trim(), prefix.trim());
    validate_library(lib).map_err(|e| format!("simulator `{name}`: {e}"))?;
    let ident = !prefix.is_empty()
        && !prefix.starts_with(|c: char| c.is_ascii_digit())
        && prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if !ident {
        return Err(format!(
            "simulator `{name}`: the C-ABI prefix after `:` must be an identifier"
        ));
    }
    Ok((lib.into(), prefix.into()))
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CartridgeManifest {
    pub name: String,
    pub version: String,
    pub published_ms: i64,
    pub artifacts: BTreeMap<String, ArtifactRef>,
    pub obs_dims: BTreeMap<String, u32>,
}

#[derive(Serialize, Deserialize)]
struct WireArtifact {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bucket: Option<String>,
    key: String,
    sha256: String,
    bytes: u64,
    kind: String,
}

#[derive(Serialize, Deserialize)]
struct WireManifest {
    schema: u32,
    name: String,
    version: String,
    #[serde(default)]
    published_ms: i64,
    artifacts: BTreeMap<String, WireArtifact>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    obs_dims: BTreeMap<String, u32>,
}

impl CartridgeManifest {
    #[must_use]
    pub fn to_json(&self) -> String {
        let artifacts = self
            .artifacts
            .iter()
            .map(|(t, a)| {
                let wa = WireArtifact {
                    bucket: a.bucket.clone(),
                    key: a.key.clone(),
                    sha256: a.sha256.clone(),
                    bytes: a.bytes,
                    kind: a.kind.as_str().into(),
                };
                (t.clone(), wa)
            })
            .collect();
        let w = WireManifest {
            schema: MANIFEST_SCHEMA,
            name: self.name.clone(),
            version: self.version.clone(),
            published_ms: self.published_ms,
            artifacts,
            obs_dims: self.obs_dims.clone(),
        };
        serde_json::to_string(&w).expect("cartridge manifest json")
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let bad = |w: &str| format!("cartridge manifest: {w}");
        let w: WireManifest = serde_json::from_str(text).map_err(|e| bad(&e.to_string()))?;
        if w.schema != MANIFEST_SCHEMA {
            return Err(bad(&format!(
                "unknown schema (this client reads {MANIFEST_SCHEMA})"
            )));
        }
        validate_library(&w.name).map_err(|e| bad(&e))?;
        let mut artifacts = BTreeMap::new();
        for (t, a) in w.artifacts {
            let kind = ArtifactKind::parse(&a.kind)
                .ok_or_else(|| bad(&format!("{t}: unknown artifact kind `{}`", a.kind)))?;
            if !is_sha256_hex(&a.sha256) || a.key != blob_key(&a.sha256) {
                return Err(bad(&format!("{t}: not a sha256 blob ref")));
            }
            artifacts.insert(
                t,
                ArtifactRef {
                    bucket: a.bucket,
                    key: a.key,
                    sha256: a.sha256,
                    bytes: a.bytes,
                    kind,
                },
            );
        }
        Ok(Self {
            name: w.name,
            version: w.version,
            published_ms: w.published_ms,
            artifacts,
            obs_dims: w.obs_dims,
        })
    }
}

pub trait CartridgeSource {
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String>;
    fn put_object(&self, key: &str, _bytes: &[u8]) -> Result<(), String> {
        Err(format!("cannot write `{key}`: publishing needs R2 credentials (WATT_R2_* or ~/.config/watt/r2.env) or presigned uploads"))
    }
    fn put_objects(&self, files: &[(&str, &[u8])]) -> Result<(), String> {
        files.iter().try_for_each(|(k, b)| self.put_object(k, b))
    }
}

impl CartridgeSource for ContentStore {
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        self.get_object(key)
    }
    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<(), String> {
        self.put_object(key, bytes)
    }
}

impl CartridgeSource for WattTransport {
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        self.get_object("", key, true)
    }
    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<(), String> {
        match self {
            Self::Direct(store) => store.put_object(key, bytes),
            Self::Presigned(_) => Err(format!(
                "cannot write `{key}` directly via presigned reads; use PresignedUploads"
            )),
        }
    }
}

pub struct WattSource(WattTransport);
impl WattSource {
    #[must_use]
    pub fn new(cfg: &WattConfig) -> Self {
        Self(WattTransport::Presigned(cfg.clone()))
    }
}
impl CartridgeSource for WattSource {
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        self.0.get_object("", key, true)
    }
}

fn uploadable_key(name: &str, key: &str) -> bool {
    key == manifest_key(name) || key.strip_prefix("blobs/sha256/").is_some_and(is_sha256_hex)
}

pub struct PresignedUploads {
    cfg: WattConfig,
    agent: ureq::Agent,
    name: String,
}

impl PresignedUploads {
    #[must_use]
    pub fn new(cfg: &WattConfig, name: &str) -> Self {
        Self {
            cfg: cfg.clone(),
            agent: cfg.agent(),
            name: name.into(),
        }
    }
}

impl CartridgeSource for PresignedUploads {
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        crate::r2_store::presigned_get(&self.cfg, "", key, true)
    }
    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<(), String> {
        self.put_objects(&[(key, bytes)])
    }
    fn put_objects(&self, files: &[(&str, &[u8])]) -> Result<(), String> {
        let mut url = format!("{}/v1/cartridges/", self.cfg.base_url.trim_end_matches('/'));
        crate::dataset::push_pct_encoded(&mut url, &self.name);
        url.push_str("/uploads");
        let req: Vec<_> = files
            .iter()
            .map(|(p, b)| serde_json::json!({ "path": p, "sha256": sha256_hex(b), "bytes": b.len() as u64 }))
            .collect();
        let body = serde_json::json!({ "files": req }).to_string();
        let (auth, ctx) = (
            format!("Bearer {}", self.cfg.api_key),
            format!("POST {url}"),
        );
        let resp: serde_json::Value = crate::dataset::with_retry(&ctx, &[200, 600, 1500], || {
            Ok(self
                .agent
                .post(&url)
                .set("Authorization", &auth)
                .set("Content-Type", "application/json")
                .send_string(&body))
        })?
        .into_json()
        .map_err(|e| format!("{ctx}: reply: {e}"))?;
        let slots = resp
            .get("uploads")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| format!("{ctx}: missing uploads"))?;
        for u in slots {
            let p = u
                .get("path")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if !uploadable_key(&self.name, p) {
                return Err(format!(
                    "{ctx}: refusing upload path `{p}` (only blobs/sha256/<sha256> or {})",
                    manifest_key(&self.name)
                ));
            }
        }
        for (key, bytes) in files {
            let slot = slots
                .iter()
                .find(|u| u.get("path").and_then(serde_json::Value::as_str) == Some(*key))
                .ok_or_else(|| format!("{ctx}: no upload slot for `{key}`"))?;
            let put_url = match (
                slot.get("url").and_then(serde_json::Value::as_str),
                slot.get("exists")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false),
            ) {
                (Some(u), _) => u,
                (None, true) => continue,
                (None, false) => return Err(format!("{ctx}: no upload URL for `{key}`")),
            };
            let hdrs: Vec<(&str, &str)> = slot
                .get("headers")
                .and_then(serde_json::Value::as_object)
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| Some((k.as_str(), v.as_str()?)))
                .collect();
            let ct = if key.ends_with(".json") {
                "application/json"
            } else {
                "application/octet-stream"
            };
            crate::dataset::put_bytes_with_retry(
                &self.agent,
                put_url,
                &format!("presigned PUT {key}"),
                ct,
                &hdrs,
                bytes,
            )?;
        }
        Ok(())
    }
}

fn parse_manifest(key: &str, raw: &[u8]) -> Result<CartridgeManifest, String> {
    CartridgeManifest::from_json(
        std::str::from_utf8(raw).map_err(|_| format!("{key} is not UTF-8"))?,
    )
}

pub fn sim_spec() -> Result<ProjectSpec, String> {
    static SPEC: std::sync::OnceLock<Result<ProjectSpec, String>> = std::sync::OnceLock::new();
    SPEC.get_or_init(|| {
        let path = std::env::var_os("WATT_SIM_SPEC")
            .filter(|v| !v.is_empty())
            .ok_or("WATT_SIM_SPEC is not set (watt-rl cartridge check / sim set it to the resolved spec)")?;
        load_sim_spec(Path::new(&path))
    })
    .clone()
}

fn load_sim_spec(path: &Path) -> Result<ProjectSpec, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("WATT_SIM_SPEC {}: {e}", path.display()))?;
    ProjectSpec::from_json(&text).map_err(|e| format!("WATT_SIM_SPEC {}: {e}", path.display()))
}

pub fn fetch_manifest(
    src: &dyn CartridgeSource,
    library: &str,
) -> Result<CartridgeManifest, String> {
    validate_library(library)?;
    let key = manifest_key(library);
    let raw = src.get_object(&key)?.ok_or_else(|| {
        format!("simulator library `{library}` is not published (no {key}); its CI publishes each build with `watt-rl cartridge publish <lib> --name {library}`")
    })?;
    let m = parse_manifest(&key, &raw)?;
    if m.name != library {
        return Err(format!("{key} lists library `{}`", m.name));
    }
    Ok(m)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub path: PathBuf,
    pub prefix: String,
    pub library: String,
    pub version: String,
    pub triple: String,
    pub sha256: String,
    pub downloaded: bool,
}

pub fn resolve(spec: &ProjectSpec, store: &ContentStore) -> Result<(PathBuf, String), String> {
    resolve_with(spec, store, &cache_dir()).map(|r| (r.path, r.prefix))
}

pub fn resolve_with(
    spec: &ProjectSpec,
    src: &dyn CartridgeSource,
    cache_root: &Path,
) -> Result<Resolved, String> {
    let sim = spec
        .simulator
        .as_ref()
        .ok_or("the spec declares no simulator (.simulator(\"<library>:<prefix>\"))")?;
    let (library, prefix) = parse_simulator(&sim.name)?;
    resolve_library(src, &library, &prefix, &host_triple(), cache_root)
}

pub fn resolve_library(
    src: &dyn CartridgeSource,
    library: &str,
    prefix: &str,
    triple: &str,
    cache_root: &Path,
) -> Result<Resolved, String> {
    let m = fetch_manifest(src, library)?;
    let art = m.artifacts.get(triple).ok_or_else(|| {
        let have: Vec<&str> = m.artifacts.keys().map(String::as_str).collect();
        let pub_s = if have.is_empty() {
            "none".into()
        } else {
            have.join(", ")
        };
        format!(
            "simulator library `{library}` {} has no build for {triple} (published: {pub_s})",
            m.version
        )
    })?;
    let fname = format!(
        "{}{library}{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let path = cache_root.join(&art.sha256).join(fname);
    let ok_bytes = |b: &[u8]| b.len() as u64 == art.bytes && sha256_hex(b) == art.sha256;
    let cached = fs::read(&path).is_ok_and(|b| ok_bytes(&b));
    if !cached {
        let bytes = src
            .get_object(&art.key)?
            .ok_or_else(|| format!("`{library}` {triple}: object {} is missing", art.key))?;
        if !ok_bytes(&bytes) {
            return Err(format!(
                "`{library}` {triple}: {} does not match the manifest (size or sha256)",
                art.key
            ));
        }
        crate::auth::atomic_write_bytes(&path, &bytes)
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(Resolved {
        path,
        prefix: prefix.into(),
        library: library.into(),
        version: m.version,
        triple: triple.into(),
        sha256: art.sha256.clone(),
        downloaded: !cached,
    })
}

#[must_use]
pub fn library_os(bytes: &[u8]) -> Option<&'static str> {
    match bytes.get(..4)? {
        [0x7f, b'E', b'L', b'F'] => Some("linux"),
        [0xcf, 0xfa, 0xed, 0xfe] | [0xce, 0xfa, 0xed, 0xfe] | [0xca, 0xfe, 0xba, 0xbe] => {
            Some("macos")
        }
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Published {
    pub manifest: CartridgeManifest,
    pub artifact: ArtifactRef,
    pub triple: String,
    pub dropped: Vec<String>,
}

pub fn publish(
    src: &dyn CartridgeSource,
    bytes: &[u8],
    name: &str,
    version: Option<&str>,
    triple: &str,
    obs_dims: &BTreeMap<String, u32>,
) -> Result<Published, String> {
    validate_library(name)?;
    let os = triple.split('-').next().unwrap_or_default();
    match library_os(bytes) {
        Some(lib_os) if lib_os != os => {
            return Err(format!(
                "this is a {lib_os} library, not one for {triple} (--triple)"
            ))
        }
        None if matches!(os, "linux" | "macos") => {
            return Err("not a shared library (no ELF or Mach-O header)".into())
        }
        _ => {}
    }
    let sha256 = sha256_hex(bytes);
    let artifact = ArtifactRef {
        bucket: None,
        key: blob_key(&sha256),
        sha256,
        bytes: bytes.len() as u64,
        kind: ArtifactKind::Other,
    };
    let key = manifest_key(name);
    for attempt in 0..5u64 {
        let existing = src
            .get_object(&key)?
            .map(|raw| parse_manifest(&key, &raw))
            .transpose()?;
        let mut dropped = Vec::new();
        let mut m = match existing {
            Some(m) if version.is_none_or(|v| v == m.version) => m,
            Some(m) => {
                dropped = m.artifacts.into_keys().filter(|t| t != triple).collect();
                CartridgeManifest {
                    name: m.name,
                    version: version.unwrap_or_default().into(),
                    ..Default::default()
                }
            }
            None => CartridgeManifest {
                name: name.into(),
                version: version.unwrap_or("0").into(),
                ..Default::default()
            },
        };
        m.published_ms = now_ms();
        m.artifacts.insert(triple.into(), artifact.clone());
        m.obs_dims
            .extend(obs_dims.iter().map(|(p, n)| (p.clone(), *n)));
        let json = m.to_json();
        let manifest = (key.as_str(), json.as_bytes());
        let batch: &[_] = if attempt == 0 {
            &[(artifact.key.as_str(), bytes), manifest]
        } else {
            &[manifest]
        };
        src.put_objects(batch)?;
        let back = fetch_manifest(src, name)?;
        let dims_kept = obs_dims
            .iter()
            .all(|(p, n)| back.obs_dims.get(p) == Some(n));
        if back.version == m.version && back.artifacts.get(triple) == Some(&artifact) && dims_kept {
            verify_object(src, &artifact)?;
            return Ok(Published {
                manifest: back,
                artifact,
                triple: triple.into(),
                dropped,
            });
        }
        std::thread::sleep(std::time::Duration::from_millis(200 * (attempt + 1)));
    }
    Err(format!(
        "{key} kept changing under concurrent publishes; run the publish again"
    ))
}

/// Read `art` back and verify its size and sha256.
fn verify_object(src: &dyn CartridgeSource, art: &ArtifactRef) -> Result<(), String> {
    let back = src
        .get_object(&art.key)?
        .ok_or_else(|| format!("read-back: {} is missing after upload", art.key))?;
    let sha = sha256_hex(&back);
    if back.len() as u64 != art.bytes || sha != art.sha256 {
        return Err(format!(
            "read-back: {} has sha256 {sha} ({} bytes), uploaded {} ({} bytes)",
            art.key,
            back.len(),
            art.sha256,
            art.bytes
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Default)]
    struct Mem(RefCell<BTreeMap<String, Vec<u8>>>);

    impl CartridgeSource for Mem {
        fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
            Ok(self.0.borrow().get(key).cloned())
        }
        fn put_object(&self, key: &str, bytes: &[u8]) -> Result<(), String> {
            self.0.borrow_mut().insert(key.to_string(), bytes.to_vec());
            Ok(())
        }
    }

    fn elf(tag: u8) -> Vec<u8> {
        vec![0x7f, b'E', b'L', b'F', tag, 1, 2, 3]
    }
    fn macho(tag: u8) -> Vec<u8> {
        vec![0xcf, 0xfa, 0xed, 0xfe, tag, 1, 2, 3]
    }

    fn spec(sim: &str) -> ProjectSpec {
        ProjectSpec {
            schema: watt_rl_sdk::wire::WIRE_SCHEMA_VERSION,
            project: "p".into(),
            model: "m".into(),
            events: watt_rl_sdk::schema::spec::EventSchema {
                kinds: Vec::new(),
                fields: Vec::new(),
                obs_dim: 0,
                emb_dim: 0,
                emb_model: None,
                schema_hash: String::new(),
            },
            outcomes: Vec::new(),
            acts: Vec::new(),
            ranks: Vec::new(),
            simulator: Some(watt_rl_sdk::schema::spec::SimulatorDef {
                name: sim.into(),
                reward_terms: Vec::new(),
                curriculum: Vec::new(),
            }),
            latency_us: None,
            rows: None,
            explore_eps: None,
        }
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("watt-cart-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn simulator_names() {
        assert_eq!(
            parse_simulator("fleet_sim:agent_cabi").unwrap(),
            ("fleet_sim".into(), "agent_cabi".into())
        );
        assert_eq!(
            parse_simulator("acme-amm").unwrap(),
            ("acme-amm".into(), DEFAULT_PREFIX.into())
        );
        assert!(parse_simulator("../x:p").is_err());
        assert!(parse_simulator("x:").is_err());
        assert!(parse_simulator("x:9p").is_err());
        assert!(parse_simulator("a/b:p").is_err());
    }

    #[test]
    fn publish_then_resolve_per_triple() {
        let src = Mem::default();
        let dims = BTreeMap::from([("agent_cabi".to_string(), 7), ("node_cabi".to_string(), 3)]);
        let p = publish(&src, &elf(1), "sim_lib", Some("1.0"), "linux-x86_64", &dims).unwrap();
        assert!(p.dropped.is_empty());
        // Another triple of the same version (not measurable here) keeps the widths.
        publish(
            &src,
            &macho(1),
            "sim_lib",
            Some("1.0"),
            "macos-aarch64",
            &BTreeMap::new(),
        )
        .unwrap();
        let m = fetch_manifest(&src, "sim_lib").unwrap();
        assert_eq!(m.version, "1.0");
        assert_eq!(m.artifacts.len(), 2);
        assert_eq!(m.obs_dims, dims);
        assert!(m
            .to_json()
            .contains(r#""obs_dims":{"agent_cabi":7,"node_cabi":3}"#));
        assert_eq!(CartridgeManifest::from_json(&m.to_json()).unwrap(), m);

        let cache = tmp("resolve");
        let r = resolve_library(&src, "sim_lib", "agent_cabi", "linux-x86_64", &cache).unwrap();
        assert!(r.downloaded);
        assert_eq!(fs::read(&r.path).unwrap(), elf(1));
        assert!(r.path.starts_with(cache.join(&r.sha256)));
        let again = resolve_library(&src, "sim_lib", "agent_cabi", "linux-x86_64", &cache).unwrap();
        assert!(!again.downloaded);
        // A tampered cache copy is re-fetched.
        fs::write(&r.path, b"junk").unwrap();
        let fixed = resolve_library(&src, "sim_lib", "agent_cabi", "linux-x86_64", &cache).unwrap();
        assert!(fixed.downloaded);
        assert_eq!(fs::read(&fixed.path).unwrap(), elf(1));

        // A new version starts afresh.
        let p2 = publish(
            &src,
            &elf(2),
            "sim_lib",
            Some("1.1"),
            "linux-x86_64",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(p2.dropped, vec!["macos-aarch64".to_string()]);
        assert!(
            p2.manifest.obs_dims.is_empty(),
            "a new version starts unmeasured"
        );
        assert!(!p2.manifest.to_json().contains("obs_dims"));
        let err = resolve_library(&src, "sim_lib", "p", "macos-aarch64", &cache).unwrap_err();
        assert!(err.contains("no build for macos-aarch64"), "{err}");
        assert!(err.contains("published: linux-x86_64"), "{err}");
        let _ = fs::remove_dir_all(&cache);
    }

    #[test]
    fn clear_errors() {
        let src = Mem::default();
        let err = resolve_with(&spec("nope:p"), &src, &tmp("e")).unwrap_err();
        assert!(err.contains("`nope` is not published"), "{err}");
        assert!(err.contains("cartridge publish"), "{err}");

        // Corrupt blob bytes are refused.
        let p = publish(&src, &elf(3), "lib", None, "linux-x86_64", &BTreeMap::new()).unwrap();
        assert_eq!(p.manifest.version, "0");
        src.put_object(&p.artifact.key, b"tampered").unwrap();
        let err = resolve_library(&src, "lib", "p", "linux-x86_64", &tmp("c")).unwrap_err();
        assert!(err.contains("does not match"), "{err}");

        // Wrong OS for the triple, or not a library.
        let err = publish(
            &src,
            &macho(1),
            "lib",
            None,
            "linux-x86_64",
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert!(err.contains("macos library"), "{err}");
        assert!(publish(
            &src,
            b"hello!!!",
            "lib",
            None,
            "linux-x86_64",
            &BTreeMap::new()
        )
        .is_err());
        assert!(publish(
            &src,
            &elf(1),
            "../x",
            None,
            "linux-x86_64",
            &BTreeMap::new()
        )
        .is_err());
    }

    #[test]
    fn only_blob_and_manifest_keys_are_uploadable() {
        let blob = format!("blobs/sha256/{}", "ab".repeat(32));
        assert!(uploadable_key("lib", &blob));
        assert!(uploadable_key("lib", "cartridges/lib/manifest.json"));
        for bad in [
            "cartridges/other/manifest.json",
            "cartridges/lib/../../etc/manifest.json",
            "blobs/sha256/../../x",
            "blobs/sha256/ABAB",
            &format!("/{blob}"),
            &format!("{blob}/x"),
        ] {
            assert!(!uploadable_key("lib", bad), "{bad}");
        }
    }

    #[test]
    fn sim_spec_reads_watt_sim_spec_once() {
        let d = tmp("simspec");
        fs::create_dir_all(&d).unwrap();
        let path = d.join("spec.json");
        fs::write(&path, spec("lib:p").to_json()).unwrap();
        assert!(load_sim_spec(&d.join("missing.json"))
            .unwrap_err()
            .contains("WATT_SIM_SPEC"));
        // The only test touching WATT_SIM_SPEC / the cache.
        std::env::set_var("WATT_SIM_SPEC", &path);
        assert_eq!(sim_spec().unwrap(), spec("lib:p"));
        fs::remove_file(&path).unwrap();
        assert_eq!(
            sim_spec().unwrap().project,
            "p",
            "cached after the first read"
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn manifest_rejects_non_blob_refs() {
        let m = format!(
            "{{\"schema\":1,\"name\":\"l\",\"version\":\"1\",\"artifacts\":{{\"linux-x86_64\":{{\"bucket\":null,\"key\":\"../etc\",\"sha256\":\"{}\",\"bytes\":1,\"kind\":\"other\"}}}}}}",
            "a".repeat(64)
        );
        assert!(CartridgeManifest::from_json(&m).is_err());
        assert!(CartridgeManifest::from_json("{\"schema\":2}").is_err());
        let bad_dims =
            r#"{"schema":1,"name":"l","version":"1","artifacts":{},"obs_dims":{"p":"x"}}"#;
        assert!(CartridgeManifest::from_json(bad_dims).is_err());
    }

    #[test]
    fn manifest_without_obs_dims_parses() {
        // A manifest published before `obs_dims` existed.
        let old = format!(
            "{{\"schema\":1,\"name\":\"l\",\"version\":\"1\",\"published_ms\":5,\"artifacts\":{{\"linux-x86_64\":{{\"key\":\"{}\",\"sha256\":\"{}\",\"bytes\":1,\"kind\":\"other\"}}}}}}",
            blob_key(&"a".repeat(64)),
            "a".repeat(64)
        );
        let m = CartridgeManifest::from_json(&old).unwrap();
        assert!(m.obs_dims.is_empty());
        assert_eq!(m.artifacts.len(), 1);
        assert_eq!(m.to_json(), old, "round-trips without the field");
    }

    #[test]
    fn manifest_with_two_builds_and_obs_dims_writes_exactly() {
        let sha = "a".repeat(64);
        let text = format!(
            "{{\"schema\":1,\"name\":\"l\",\"version\":\"1\",\"published_ms\":5,\"artifacts\":{{\
             \"linux-x86_64\":{{\"key\":\"{k}\",\"sha256\":\"{sha}\",\"bytes\":1,\"kind\":\"other\"}},\
             \"macos-aarch64\":{{\"key\":\"{k}\",\"sha256\":\"{sha}\",\"bytes\":1,\"kind\":\"other\"}}}},\
             \"obs_dims\":{{\"a\":3,\"b\":40}}}}",
            k = blob_key(&sha)
        );
        let m = CartridgeManifest::from_json(&text).unwrap();
        assert_eq!((m.artifacts.len(), m.obs_dims.get("b")), (2, Some(&40)));
        assert_eq!(m.to_json(), text);
    }
}
