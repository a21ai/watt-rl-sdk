//! Pure-Rust Ed25519 signing & verification for `watt-train ppo-cabi` `.so`/`.dylib`/`.dll`
//! cartridges (`v0.9.0`, `#![forbid(unsafe_code)]`, zero `openssl` subprocesses).
//!
//! Replaces duplicated signing shell-outs across `Quant`, `Clip RL`, and `ASG Glass`.

use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand_core::OsRng;
use watt_rl_sdk::train::PpoCabiTrainConfig;

/// Signed C-ABI cartridge metadata ready to attach directly to [`PpoCabiTrainConfig`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SignedCabiLib {
    /// Path to the signed `.so` / `.dylib` / `.dll` artifact.
    pub lib_path: PathBuf,
    /// 64-character lowercase hex Ed25519 public key (32 bytes).
    pub pubkey_hex: String,
    /// 128-character lowercase hex Ed25519 signature over the raw library bytes (64 bytes).
    pub sig_hex: String,
    /// Size of the signed library in bytes.
    pub size_bytes: u64,
}

impl SignedCabiLib {
    /// Attach `lib_pubkey` and `lib_sig` directly onto a [`PpoCabiTrainConfig`].
    #[inline]
    #[must_use]
    pub fn apply_to(&self, cfg: PpoCabiTrainConfig) -> PpoCabiTrainConfig {
        cfg.with_lib_signature(self.pubkey_hex.clone(), self.sig_hex.clone())
    }
}

/// Load an existing Ed25519 signing key from `key_path` (supporting either 32 raw bytes or
/// 64-character hex text), or generate and persist a fresh keypair (0600 on Unix) if absent.
pub fn load_or_generate_signing_key(key_path: &Path) -> Result<SigningKey, String> {
    if key_path.exists() {
        let raw = fs::read(key_path)
            .map_err(|e| format!("failed to read Ed25519 key {}: {e}", key_path.display()))?;
        let seed_bytes: [u8; 32] = if raw.len() == 32 {
            raw.try_into()
                .map_err(|_| "invalid 32-byte key".to_string())?
        } else {
            let trimmed = std::str::from_utf8(&raw)
                .map_err(|e| {
                    format!(
                        "Ed25519 key {} is neither 32 raw bytes nor UTF-8 hex: {e}",
                        key_path.display()
                    )
                })?
                .trim();
            let decoded = hex::decode(trimmed)
                .map_err(|e| format!("invalid hex in Ed25519 key {}: {e}", key_path.display()))?;
            decoded.try_into().map_err(|v: Vec<u8>| {
                format!(
                    "expected 32-byte Ed25519 seed in {}, got {} bytes",
                    key_path.display(),
                    v.len()
                )
            })?
        };
        return Ok(SigningKey::from_bytes(&seed_bytes));
    }

    if let Some(parent) = key_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create parent directory for {}: {e}",
                    key_path.display()
                )
            })?;
        }
    }
    let signing_key = SigningKey::generate(&mut OsRng);
    let hex_seed = hex::encode(signing_key.to_bytes());
    fs::write(key_path, hex_seed.as_bytes())
        .map_err(|e| format!("failed to write Ed25519 key {}: {e}", key_path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(key_path, fs::Permissions::from_mode(0o600));
    }

    Ok(signing_key)
}

/// Sign a compiled `ppo-cabi` `.so` / `.dylib` / `.dll` library with Ed25519.
///
/// Generates and persists a fresh Ed25519 key at `key_path` if it does not yet exist.
pub fn sign_cabi_library(
    lib_path: impl AsRef<Path>,
    key_path: impl AsRef<Path>,
) -> Result<SignedCabiLib, String> {
    let lib_path = lib_path.as_ref();
    let key_path = key_path.as_ref();
    let bytes = fs::read(lib_path)
        .map_err(|e| format!("failed to read C-ABI library {}: {e}", lib_path.display()))?;
    let signing_key = load_or_generate_signing_key(key_path)?;
    let sig: Signature = signing_key.sign(&bytes);
    let pubkey_hex = hex::encode(signing_key.verifying_key().to_bytes());
    let sig_hex = hex::encode(sig.to_bytes());
    Ok(SignedCabiLib {
        lib_path: lib_path.to_path_buf(),
        pubkey_hex,
        sig_hex,
        size_bytes: bytes.len() as u64,
    })
}

/// Verify an Ed25519 signature (`pubkey_hex`, `sig_hex`) against a C-ABI library on disk.
pub fn verify_cabi_library(
    lib_path: impl AsRef<Path>,
    pubkey_hex: &str,
    sig_hex: &str,
) -> Result<(), String> {
    let bytes =
        fs::read(lib_path.as_ref()).map_err(|e| format!("failed to read C-ABI library: {e}"))?;
    let pk_bytes: [u8; 32] = hex::decode(pubkey_hex.trim())
        .map_err(|e| format!("invalid pubkey_hex: {e}"))?
        .try_into()
        .map_err(|_| "pubkey_hex must decode to 32 bytes".to_string())?;
    let sig_bytes: [u8; 64] = hex::decode(sig_hex.trim())
        .map_err(|e| format!("invalid sig_hex: {e}"))?
        .try_into()
        .map_err(|_| "sig_hex must decode to 64 bytes".to_string())?;
    let vk = VerifyingKey::from_bytes(&pk_bytes)
        .map_err(|e| format!("invalid Ed25519 public key: {e}"))?;
    let sig = Signature::from_bytes(&sig_bytes);
    vk.verify(&bytes, &sig)
        .map_err(|e| format!("Ed25519 signature verification failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_and_verify_cabi_library_roundtrip_and_tamper_detection() {
        let dir = std::env::temp_dir().join(format!("watt_cabi_sign_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let lib = dir.join("libdummy.so");
        let key = dir.join("cabi.ed25519.key");
        fs::write(&lib, b"\x7fELF-dummy-cartridge-bytes-v090").unwrap();

        let signed1 = sign_cabi_library(&lib, &key).expect("sign 1");
        assert_eq!(signed1.pubkey_hex.len(), 64);
        assert_eq!(signed1.sig_hex.len(), 128);
        verify_cabi_library(&lib, &signed1.pubkey_hex, &signed1.sig_hex).expect("verify ok");

        // Re-signing reuses the persisted key deterministically.
        let signed2 = sign_cabi_library(&lib, &key).expect("sign 2");
        assert_eq!(signed1.pubkey_hex, signed2.pubkey_hex);
        assert_eq!(signed1.sig_hex, signed2.sig_hex);

        // Apply directly onto PpoCabiTrainConfig.
        let cfg = signed1.apply_to(PpoCabiTrainConfig {
            lib: "libdummy.so".to_string(),
            prefix: "dummy".to_string(),
            ..PpoCabiTrainConfig::default()
        });
        assert_eq!(cfg.lib_pubkey.as_deref(), Some(signed1.pubkey_hex.as_str()));
        assert_eq!(cfg.lib_sig.as_deref(), Some(signed1.sig_hex.as_str()));

        // Tampering fails verification.
        fs::write(&lib, b"\x7fELF-tampered").unwrap();
        assert!(verify_cabi_library(&lib, &signed1.pubkey_hex, &signed1.sig_hex).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
