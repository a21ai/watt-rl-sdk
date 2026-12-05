//! Simulator cartridges by name: a spec's `.simulator("<library>:<prefix>")` resolves to a
//! published shared library, fetched from R2 as data (no local build).
//!
//! Publishing convention ([`publish`], `watt-rl cartridge publish`): each build of a library is
//! uploaded content-addressed (`blobs/sha256/<sha256>`) and recorded per target triple
//! ([`host_triple`]: `<os>-<arch>`, e.g. `macos-aarch64`, `linux-x86_64`) in
//! `cartridges/<library>/manifest.json` ([`manifest_key`]):
//!
//! ```json
//! {"schema":1,"name":"<library>","version":"<v>","published_ms":0,
//!  "artifacts":{"linux-x86_64":{"bucket":null,"key":"blobs/sha256/..","sha256":"..","bytes":0,"kind":"other"}},
//!  "obs_dims":{"<prefix>":0}}
//! ```
//!
//! `obs_dims` (absent when published without `--spec`) is the observation width each C-ABI prefix
//! writes for this version, measured at publish (`--spec`, one per prefix) by loading the host
//! build the way `watt-rl cartridge check` does. It is measured on the host triple only and
//! assumed not to vary by triple; other triples' publishes of the same version keep it. A
//! reader compares `obs_dims[prefix]` with its spec's `events.obs_dim`.
//!
//! Resolution ([`resolve`]): parse the spec's simulator name, read the manifest, pick the host
//! triple's build, download it into [`cache_dir`]`/<sha256>/` and verify its size and SHA-256
//! (a cached copy is re-hashed before reuse). The caller `dlopen`s the path with the prefix.
//!
//! Writes go to R2 directly when `WATT_R2_*` is set ([`ContentStore`]), else through Mission
//! Control's presigned uploads with the API key ([`PresignedUploads`]); both upload the build,
//! then the manifest last, then read both back and check every sha256 ([`publish`]).
//!
//! A cartridge reads the resolved spec with [`sim_spec`] (`WATT_SIM_SPEC`, set by
//! `watt-rl cartridge check` / `sim` before `_create`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use watt_rl_sdk::schema::field::WireObject as _;
use watt_rl_sdk::schema::json::{self as wjson, Value};
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::wire::{blob_key, ArtifactKind, ArtifactRef};

use crate::auth::{now_ms, sha256_hex};
use crate::{ContentStore, WattConfig};

/// The C-ABI prefix when a simulator name carries none (`watt-rl cartridge new`'s default).
pub const DEFAULT_PREFIX: &str = "watt_env";

/// Manifest format version.
pub const MANIFEST_SCHEMA: u32 = 1;

/// Where a library's builds are listed: `cartridges/<library>/manifest.json`.
#[must_use]
pub fn manifest_key(library: &str) -> String {
    format!("cartridges/{library}/manifest.json")
}

/// This host's target triple as cartridges are keyed: `<os>-<arch>` (`std::env::consts`).
#[must_use]
pub fn host_triple() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// The download cache: `$WATT_CARTRIDGE_CACHE`, else `$XDG_CACHE_HOME/watt/cartridges`, else
/// `~/.cache/watt/cartridges`. Entries are keyed by sha256 and always re-fetchable.
#[must_use]
pub fn cache_dir() -> PathBuf {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    if let Some(d) = env("WATT_CARTRIDGE_CACHE") {
        return PathBuf::from(d);
    }
    env("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("watt")
        .join("cartridges")
}

/// A library name: ASCII letters, digits, `_`, `-`, `.` (it is an R2 key segment and a file
/// name), not starting with `.`.
///
/// # Errors
/// An empty or unsafe name.
pub fn validate_library(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "cartridge library name `{name}`: use letters, digits, `_`, `-`, `.`"
        ))
    }
}

/// `<library>:<prefix>` (a spec's `simulator.name`) as `(library, prefix)`; no `:` means the
/// default prefix ([`DEFAULT_PREFIX`]).
///
/// # Errors
/// An invalid library name or an empty / non-identifier prefix.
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
    Ok((lib.to_string(), prefix.to_string()))
}

/// A library's published builds (`cartridges/<library>/manifest.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct CartridgeManifest {
    pub name: String,
    pub version: String,
    pub published_ms: i64,
    /// One build per target triple ([`host_triple`]).
    pub artifacts: BTreeMap<String, ArtifactRef>,
    /// The observation width each C-ABI prefix writes (measured on the host triple at publish,
    /// assumed the same on every triple); empty when never measured (omitted from the JSON).
    pub obs_dims: BTreeMap<String, u32>,
}

impl CartridgeManifest {
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = format!("{{\"schema\":{MANIFEST_SCHEMA},\"name\":");
        wjson::push_str(&mut out, &self.name);
        out.push_str(",\"version\":");
        wjson::push_str(&mut out, &self.version);
        out.push_str(&format!(
            ",\"published_ms\":{},\"artifacts\":{{",
            self.published_ms
        ));
        for (i, (triple, art)) in self.artifacts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            wjson::push_str(&mut out, triple);
            out.push(':');
            out.push_str(&art.to_json());
        }
        out.push('}');
        if !self.obs_dims.is_empty() {
            out.push_str(",\"obs_dims\":{");
            for (i, (prefix, n)) in self.obs_dims.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                wjson::push_str(&mut out, prefix);
                out.push_str(&format!(":{n}"));
            }
            out.push('}');
        }
        out.push('}');
        out
    }

    /// Parse and check a manifest: known schema, a valid name, a sha256 key per build.
    ///
    /// # Errors
    /// Malformed JSON or fields.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let bad = |w: &str| format!("cartridge manifest: {w}");
        let v = wjson::parse(text).map_err(|e| bad(&e.to_string()))?;
        let Value::Obj(fields) = &v else {
            return Err(bad("not an object"));
        };
        let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        let s = |k: &str| match get(k) {
            Some(Value::Str(s)) => Ok(s.clone()),
            _ => Err(bad(&format!("`{k}` must be a string"))),
        };
        match get("schema") {
            Some(Value::Num(n)) if n.parse::<u32>() == Ok(MANIFEST_SCHEMA) => {}
            _ => {
                return Err(bad(&format!(
                    "unknown schema (this client reads {MANIFEST_SCHEMA})"
                )))
            }
        }
        let name = s("name")?;
        validate_library(&name).map_err(|e| bad(&e))?;
        let published_ms = match get("published_ms") {
            Some(Value::Num(n)) => n.parse().unwrap_or(0),
            _ => 0,
        };
        let Some(Value::Obj(arts)) = get("artifacts") else {
            return Err(bad("`artifacts` must be an object"));
        };
        let mut artifacts = BTreeMap::new();
        for (triple, art) in arts {
            let art =
                ArtifactRef::from_json_value(art).map_err(|e| bad(&format!("{triple}: {e}")))?;
            let hex = art.sha256.len() == 64
                && art
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            if !hex || art.key != blob_key(&art.sha256) {
                return Err(bad(&format!("{triple}: not a sha256 blob ref")));
            }
            artifacts.insert(triple.clone(), art);
        }
        let mut obs_dims = BTreeMap::new();
        match get("obs_dims") {
            None | Some(Value::Null) => {}
            Some(Value::Obj(dims)) => {
                for (prefix, n) in dims {
                    let n = match n {
                        Value::Num(n) => n.parse().ok(),
                        _ => None,
                    }
                    .ok_or_else(|| bad(&format!("obs_dims.{prefix} must be a whole number")))?;
                    obs_dims.insert(prefix.clone(), n);
                }
            }
            Some(_) => return Err(bad("`obs_dims` must be an object")),
        }
        Ok(Self {
            name,
            version: s("version")?,
            published_ms,
            artifacts,
            obs_dims,
        })
    }
}

/// Where cartridges are read from (and, for [`publish`], written to): absolute bucket keys.
pub trait CartridgeSource {
    /// The object at `key`, `None` when there is none.
    ///
    /// # Errors
    /// Transport errors.
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String>;

    /// Write `bytes` at `key`.
    ///
    /// # Errors
    /// Upload failures, or a read-only source.
    fn put_object(&self, key: &str, _bytes: &[u8]) -> Result<(), String> {
        Err(format!(
            "cannot write `{key}`: publishing needs R2 credentials (WATT_R2_* or ~/.config/watt/r2.env) or presigned uploads"
        ))
    }

    /// Write `files` (`(key, bytes)`) in order, so the last one becomes visible last.
    ///
    /// # Errors
    /// The first upload failure.
    fn put_objects(&self, files: &[(&str, &[u8])]) -> Result<(), String> {
        files.iter().try_for_each(|(k, b)| self.put_object(k, b))
    }
}

impl CartridgeSource for ContentStore {
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        ContentStore::get_object(self, key)
    }

    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<(), String> {
        ContentStore::put_object(self, key, bytes)
    }
}

/// Read-only source through Watt's presigned reads with the API key (no R2 credentials):
/// absolute keys with no project, which Mission Control serves for a cartridge manifest and
/// the blobs a published manifest lists.
pub struct WattSource {
    agent: ureq::Agent,
    presign_url: String,
    auth_header: String,
}

impl WattSource {
    /// Presigned cartridge reads with the API key.
    #[must_use]
    pub fn new(cfg: &WattConfig) -> Self {
        Self {
            agent: cfg.agent(),
            presign_url: format!("{}/v1/datasets/presign", cfg.base_url.trim_end_matches('/')),
            auth_header: format!("Bearer {}", cfg.api_key),
        }
    }
}

impl CartridgeSource for WattSource {
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        crate::champion_sync::keyless_get(
            &self.agent,
            "",
            &self.presign_url,
            &self.auth_header,
            key,
            true,
        )
    }
}

// Mission Control's presigned cartridge uploads; the wire shape lives only here:
//   POST {base}/v1/cartridges/{name}/uploads   Authorization: Bearer <api key>
//   {"files":[{"path":"<key>","sha256":"<hex>","bytes":N}, ..]}
//   -> {"ok":true,"uploads":[{"path":"<key>","exists":bool,"url":"<presigned PUT>"?,
//        "headers":{..}?}, ..],"expires_in_secs":600}
// `path` is the full bucket key: `blobs/sha256/<sha256>` or `cartridges/<name>/manifest.json`.
// `exists: true` with no `url`: the blob is already in R2, no PUT. `headers` (signed headers,
// e.g. `x-amz-checksum-sha256`) are sent verbatim; with none, the PUT adds no x-amz header.

#[derive(serde::Serialize)]
struct UploadsReq<'a> {
    files: Vec<UploadFile<'a>>,
}

#[derive(serde::Serialize)]
struct UploadFile<'a> {
    path: &'a str,
    sha256: String,
    bytes: u64,
}

#[derive(serde::Deserialize)]
struct UploadsResp {
    uploads: Vec<UploadSlot>,
}

#[derive(serde::Deserialize)]
struct UploadSlot {
    path: String,
    #[serde(default)]
    exists: bool,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
}

/// Whether `key` is one Mission Control may presign for library `name`: a sha256 blob key or
/// the library's manifest key.
fn uploadable_key(name: &str, key: &str) -> bool {
    key == manifest_key(name)
        || key.strip_prefix("blobs/sha256/").is_some_and(|h| {
            h.len() == 64
                && h.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
}

/// Publishing without R2 credentials: writes through Mission Control's presigned uploads for
/// one library, reads through Watt's presigned reads ([`WattSource`]).
pub struct PresignedUploads {
    agent: ureq::Agent,
    uploads_url: String,
    auth_header: String,
    name: String,
    reads: WattSource,
}

impl PresignedUploads {
    /// Uploads for library `name` with the API key.
    #[must_use]
    pub fn new(cfg: &WattConfig, name: &str) -> Self {
        let mut uploads_url = format!("{}/v1/cartridges/", cfg.base_url.trim_end_matches('/'));
        crate::dataset::push_pct_encoded(&mut uploads_url, name);
        uploads_url.push_str("/uploads");
        Self {
            agent: cfg.agent(),
            uploads_url,
            auth_header: format!("Bearer {}", cfg.api_key),
            name: name.to_string(),
            reads: WattSource::new(cfg),
        }
    }
}

impl CartridgeSource for PresignedUploads {
    fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        self.reads.get_object(key)
    }

    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<(), String> {
        self.put_objects(&[(key, bytes)])
    }

    fn put_objects(&self, files: &[(&str, &[u8])]) -> Result<(), String> {
        let req = UploadsReq {
            files: files
                .iter()
                .map(|(path, b)| UploadFile {
                    path,
                    sha256: sha256_hex(b),
                    bytes: b.len() as u64,
                })
                .collect(),
        };
        let body = serde_json::to_string(&req).map_err(|e| format!("uploads request: {e}"))?;
        let ctx = format!("POST {}", self.uploads_url);
        let resp: UploadsResp = crate::dataset::with_retry(&ctx, &[200, 600, 1500], || {
            Ok(self
                .agent
                .post(&self.uploads_url)
                .set("Authorization", &self.auth_header)
                .set("Content-Type", "application/json")
                .send_string(&body))
        })?
        .into_json()
        .map_err(|e| format!("{ctx}: reply: {e}"))?;
        if let Some(bad) = resp
            .uploads
            .iter()
            .find(|u| !uploadable_key(&self.name, &u.path))
        {
            return Err(format!(
                "{ctx}: refusing upload path `{}` (only blobs/sha256/<sha256> or {})",
                bad.path,
                manifest_key(&self.name)
            ));
        }
        for (key, bytes) in files {
            let slot = resp
                .uploads
                .iter()
                .find(|u| u.path == *key)
                .ok_or_else(|| format!("{ctx}: no upload slot for `{key}`"))?;
            let url = match (&slot.url, slot.exists) {
                (Some(url), _) => url,
                (None, true) => continue,
                (None, false) => return Err(format!("{ctx}: no upload URL for `{key}`")),
            };
            let headers: Vec<(&str, &str)> = slot
                .headers
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let ct = if key.ends_with(".json") {
                "application/json"
            } else {
                "application/octet-stream"
            };
            crate::dataset::put_bytes_with_retry(
                &self.agent,
                url,
                &format!("presigned PUT {key}"),
                ct,
                &headers,
                bytes,
            )?;
        }
        Ok(())
    }
}

/// The resolved spec of the simulator run this process hosts: `WATT_SIM_SPEC` (a spec JSON
/// path `watt-rl cartridge check` / `sim` set before `_create`), read once and cached.
///
/// # Errors
/// `WATT_SIM_SPEC` unset, unreadable, or not a spec (the same error on every call).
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

/// A library's manifest.
///
/// # Errors
/// An unpublished library (with how to publish it), transport errors, a malformed manifest or
/// one naming another library.
pub fn fetch_manifest(
    src: &dyn CartridgeSource,
    library: &str,
) -> Result<CartridgeManifest, String> {
    validate_library(library)?;
    let key = manifest_key(library);
    let raw = src.get_object(&key)?.ok_or_else(|| {
        format!(
            "simulator library `{library}` is not published (no {key}); its CI publishes each \
             build with `watt-rl cartridge publish <lib> --name {library}`"
        )
    })?;
    let text = String::from_utf8(raw).map_err(|_| format!("{key} is not UTF-8"))?;
    let m = CartridgeManifest::from_json(&text)?;
    if m.name != library {
        return Err(format!("{key} lists library `{}`", m.name));
    }
    Ok(m)
}

/// A resolved cartridge: the verified local library and how to load it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub path: PathBuf,
    pub prefix: String,
    pub library: String,
    pub version: String,
    pub triple: String,
    pub sha256: String,
    /// Fetched from R2 now (`false`: a verified cached copy).
    pub downloaded: bool,
}

/// The spec's simulator library for this host, downloaded and verified: `(path, prefix)` to
/// `dlopen` with (the `{prefix}_create/_free/_reset/_step` symbols). For trainers running a
/// spec's simulator (e.g. `ppo-cabi` sim mode).
///
/// # Errors
/// See [`resolve_with`].
pub fn resolve(spec: &ProjectSpec, store: &ContentStore) -> Result<(PathBuf, String), String> {
    resolve_with(spec, store, &cache_dir()).map(|r| (r.path, r.prefix))
}

/// [`resolve`] from any source into `cache_root`, with the details.
///
/// # Errors
/// No simulator in the spec, a bad simulator name, an unpublished library, no build for this
/// triple (listing the published ones), transport errors, or a size/sha256 mismatch.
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

/// One library's build for `triple`, downloaded and verified into `cache_root`.
///
/// # Errors
/// See [`resolve_with`].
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
        format!(
            "simulator library `{library}` {} has no build for {triple} (published: {})",
            m.version,
            if have.is_empty() {
                "none".to_string()
            } else {
                have.join(", ")
            }
        )
    })?;
    let dir = cache_root.join(&art.sha256);
    let path = dir.join(format!(
        "{}{library}{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    ));
    let cached =
        fs::read(&path).is_ok_and(|b| b.len() as u64 == art.bytes && sha256_hex(&b) == art.sha256);
    if !cached {
        let bytes = src
            .get_object(&art.key)?
            .ok_or_else(|| format!("`{library}` {triple}: object {} is missing", art.key))?;
        if bytes.len() as u64 != art.bytes || sha256_hex(&bytes) != art.sha256 {
            return Err(format!(
                "`{library}` {triple}: {} does not match the manifest (size or sha256)",
                art.key
            ));
        }
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        crate::auth::atomic_write_bytes(&path, &bytes)
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(Resolved {
        path,
        prefix: prefix.to_string(),
        library: library.to_string(),
        version: m.version,
        triple: triple.to_string(),
        sha256: art.sha256.clone(),
        downloaded: !cached,
    })
}

/// Which OS a shared library's bytes are built for, from the magic: `linux` (ELF) or `macos`
/// (Mach-O, thin or fat).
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

/// What [`publish`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct Published {
    pub manifest: CartridgeManifest,
    pub artifact: ArtifactRef,
    pub triple: String,
    /// Builds of another version dropped from the manifest (a new `version` starts afresh).
    pub dropped: Vec<String>,
}

/// Publish one build of `name` for `triple`: upload `bytes` content-addressed, then record it in
/// `cartridges/<name>/manifest.json`. A `version` other than the manifest's starts a fresh
/// manifest (other triples' builds of the old version are dropped: publish every triple with the
/// same version); `None` keeps the manifest's version (`0` for a new one). The manifest is read
/// back after writing and the merge retried, so concurrent per-triple CI jobs do not lose builds.
/// `obs_dims` (prefix -> measured width) is merged into the version's widths; a new version
/// starts with only these.
///
/// # Errors
/// An invalid name, bytes that are not a shared library for `triple`'s OS, upload failures, or a
/// manifest that never settles.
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
        Some(lib_os) if lib_os == os => {}
        Some(lib_os) => {
            return Err(format!(
                "this is a {lib_os} library, not one for {triple} (--triple)"
            ))
        }
        None if matches!(os, "linux" | "macos") => {
            return Err("not a shared library (no ELF or Mach-O header)".into())
        }
        None => {}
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
        let existing = match src.get_object(&key)? {
            None => None,
            Some(raw) => Some(CartridgeManifest::from_json(
                &String::from_utf8(raw).map_err(|_| format!("{key} is not UTF-8"))?,
            )?),
        };
        let mut dropped = Vec::new();
        let mut m = match existing {
            Some(m) if version.is_none_or(|v| v == m.version) => m,
            Some(m) => {
                dropped = m.artifacts.into_keys().filter(|t| t != triple).collect();
                CartridgeManifest {
                    artifacts: BTreeMap::new(),
                    obs_dims: BTreeMap::new(),
                    version: version.unwrap_or_default().to_string(),
                    ..m
                }
            }
            None => CartridgeManifest {
                name: name.to_string(),
                version: version.unwrap_or("0").to_string(),
                published_ms: 0,
                artifacts: BTreeMap::new(),
                obs_dims: BTreeMap::new(),
            },
        };
        m.published_ms = now_ms();
        m.artifacts.insert(triple.to_string(), artifact.clone());
        m.obs_dims
            .extend(obs_dims.iter().map(|(p, n)| (p.clone(), *n)));
        let json = m.to_json();
        // The build first, the manifest last: readers never see a ref to a missing object.
        let manifest = (key.as_str(), json.as_bytes());
        if attempt == 0 {
            src.put_objects(&[(artifact.key.as_str(), bytes), manifest])?;
        } else {
            src.put_objects(&[manifest])?;
        }
        let back = fetch_manifest(src, name)?;
        let dims_kept = obs_dims
            .iter()
            .all(|(p, n)| back.obs_dims.get(p) == Some(n));
        if back.version == m.version && back.artifacts.get(triple) == Some(&artifact) && dims_kept {
            verify_object(src, &artifact)?;
            return Ok(Published {
                manifest: back,
                artifact,
                triple: triple.to_string(),
                dropped,
            });
        }
        std::thread::sleep(std::time::Duration::from_millis(200 * (attempt + 1)));
    }
    Err(format!(
        "{key} kept changing under concurrent publishes; run the publish again"
    ))
}

/// Read `art` back and check its size and sha256.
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
