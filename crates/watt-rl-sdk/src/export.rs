//! Universal Binary Episode Exporter (`CF_TAPE -> PufferLib 4.0 / Muon`).
//!
//! Streams any business's `CF_TAPE` records directly into flat, little-endian
//! memory-mappable binary tensors:
//! - `obs.bin`:  `[N, obs_dim]` `f32`
//! - `act.bin`:  `[N, num_heads]` `i32`
//! - `rew.bin`:  `[N]` `f32`
//! - `done.bin`: `[N]` `u8` (`0` or `1`)
//! - `meta.json`: compact metadata (`obs_dim`, `num_heads`, `num_steps`, `num_episodes`,
//!   `day_min`, `day_max`)
//!
//! Uses 64 KiB `BufWriter`s and zero-copy [`TapeRecordRef::decode`] so exporting
//! millions of steps performs **`0` per-record heap allocations**.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::tape::{RecordKind, TapeError, TapeKey, TapeRecordRef};

const IO_BUF_BYTES: usize = 64 * 1024;

/// Optional export capabilities for world-model SSL pretraining & delayed reward attribution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExportOptions {
    /// Also export unlabeled `RecordKind::Event` records (writing `ts_ms.bin` and
    /// `is_decision.bin`) so PufferLib 4.0 / Muon can pretrain a next-event SSL world model
    /// on historical business tape before live RL decisions exist.
    pub include_ssl_events: bool,
    /// Automatically join delayed `RecordKind::Reward` records (logged with
    /// `ShadowLogger::log_correlated_reward`) back onto the exact decision step in `rew.bin`.
    pub join_delayed_rewards: bool,
    /// Retroactively lift historical records whose `num_features()` differs from `obs_dim`
    /// by zero-padding shorter vectors or slicing longer ones (instead of returning
    /// `DimensionMismatch`). Eliminates custom per-vertical schema lifters when `obs_dim` grows.
    pub allow_obs_resize: bool,
}

/// Summary produced when [`EpisodeExporter::finish`] flushes all tensors and `meta.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportSummary {
    pub obs_dim: usize,
    pub num_heads: usize,
    pub num_steps: u64,
    pub num_episodes: u64,
    pub num_ssl_events: u64,
    pub delayed_rewards_joined: u64,
    pub day_min: u32,
    pub day_max: u32,
}

/// Errors returned while exporting episodes.
#[derive(Debug)]
pub enum ExportError {
    Io(io::Error),
    Tape(TapeError),
    DimensionMismatch { expected: usize, got: usize },
}

impl From<io::Error> for ExportError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<TapeError> for ExportError {
    fn from(e: TapeError) -> Self {
        Self::Tape(e)
    }
}

/// Streaming zero-alloc binary tensor exporter for PufferLib 4.0 / Muon.
pub struct EpisodeExporter {
    out_dir: std::path::PathBuf,
    obs_dim: usize,
    num_heads: usize,
    options: ExportOptions,
    obs_w: BufWriter<File>,
    act_w: BufWriter<File>,
    rew_w: BufWriter<File>,
    done_w: BufWriter<File>,
    ts_w: Option<BufWriter<File>>,
    is_dec_w: Option<BufWriter<File>>,
    /// Pre-sized scratch buffer so `push_step` issues a single `write_all` per tensor (`0` allocs).
    scratch: Vec<u8>,
    /// Zeroed action row for unlabeled `RecordKind::Event` ticks when `include_ssl_events` is true.
    zero_act_bytes: Vec<u8>,
    /// Used only when `options.join_delayed_rewards` is enabled.
    rewards_buf: Vec<f32>,
    seq_to_step: HashMap<u64, usize>,
    filter_stream_id: Option<u16>,
    filter_schema_hash: Option<u64>,
    skipped_filtered: u64,
    num_steps: u64,
    num_episodes: u64,
    num_ssl_events: u64,
    delayed_rewards_joined: u64,
    day_min: u32,
    day_max: u32,
}

impl EpisodeExporter {
    /// Create `out_dir` (if needed) and open buffered writers for
    /// `obs.bin`, `act.bin`, `rew.bin`, and `done.bin` (`0` per-record allocations).
    pub fn create(out_dir: impl AsRef<Path>, obs_dim: usize, num_heads: usize) -> io::Result<Self> {
        Self::create_with_options(out_dir, obs_dim, num_heads, ExportOptions::default())
    }

    /// Create an exporter with optional world-model SSL event export and/or delayed-reward joining.
    pub fn create_with_options(
        out_dir: impl AsRef<Path>,
        obs_dim: usize,
        num_heads: usize,
        options: ExportOptions,
    ) -> io::Result<Self> {
        let dir = out_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let scratch_cap = obs_dim.max(num_heads) * 4;
        let (ts_w, is_dec_w) = if options.include_ssl_events {
            (
                Some(BufWriter::with_capacity(
                    IO_BUF_BYTES,
                    File::create(dir.join("ts_ms.bin"))?,
                )),
                Some(BufWriter::with_capacity(
                    IO_BUF_BYTES,
                    File::create(dir.join("is_decision.bin"))?,
                )),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            obs_w: BufWriter::with_capacity(IO_BUF_BYTES, File::create(dir.join("obs.bin"))?),
            act_w: BufWriter::with_capacity(IO_BUF_BYTES, File::create(dir.join("act.bin"))?),
            rew_w: BufWriter::with_capacity(IO_BUF_BYTES, File::create(dir.join("rew.bin"))?),
            done_w: BufWriter::with_capacity(IO_BUF_BYTES, File::create(dir.join("done.bin"))?),
            ts_w,
            is_dec_w,
            scratch: Vec::with_capacity(scratch_cap),
            zero_act_bytes: vec![0u8; num_heads * 4],
            rewards_buf: Vec::new(),
            seq_to_step: HashMap::new(),
            filter_stream_id: None,
            filter_schema_hash: None,
            skipped_filtered: 0,
            out_dir: dir,
            obs_dim,
            num_heads,
            options,
            num_steps: 0,
            num_episodes: 0,
            num_ssl_events: 0,
            delayed_rewards_joined: 0,
            day_min: u32::MAX,
            day_max: 0,
        })
    }

    /// Filter exported records to a single `stream_id` (skipping unrelated streams).
    #[inline]
    #[must_use]
    pub const fn with_stream_filter(mut self, stream_id: u16) -> Self {
        self.filter_stream_id = Some(stream_id);
        self
    }

    /// Filter exported records to a single `FeatureCodec::schema_hash()` (preventing
    /// multi-schema collisions in a shared `CF_TAPE`).
    #[inline]
    #[must_use]
    pub const fn with_schema_filter(mut self, schema_hash: u64) -> Self {
        self.filter_schema_hash = Some(schema_hash);
        self
    }

    /// Filter exported records by both `(stream_id, schema_hash)`.
    #[inline]
    #[must_use]
    pub const fn with_stream_and_schema(mut self, stream_id: u16, schema_hash: u64) -> Self {
        self.filter_stream_id = Some(stream_id);
        self.filter_schema_hash = Some(schema_hash);
        self
    }

    /// Number of tape records skipped due to `(stream_id, schema_hash)` filters.
    #[inline]
    #[must_use]
    pub const fn skipped_filtered(&self) -> u64 {
        self.skipped_filtered
    }

    /// Stream one raw `(TapeKey, &[u8])` entry from RocksDB `CF_TAPE`.
    ///
    /// With default options (`EpisodeExporter::create`), performs **`0` heap allocations** per record.
    /// When `ExportOptions::include_ssl_events` is enabled, `RecordKind::Event` records are also
    /// exported (with zeroed actions and `is_decision = 0`) for next-event SSL world-model pretraining.
    /// When `ExportOptions::join_delayed_rewards` is enabled, correlated `RecordKind::Reward`
    /// records automatically add their realized reward onto the target decision step.
    #[inline]
    pub fn push_record_bytes(&mut self, key: TapeKey, value: &[u8]) -> Result<bool, ExportError> {
        let rec = TapeRecordRef::decode(value)?;
        if let Some(expected_stream) = self.filter_stream_id {
            if rec.stream_id != expected_stream {
                self.skipped_filtered += 1;
                return Ok(false);
            }
        }
        if let Some(expected_schema) = self.filter_schema_hash {
            if rec.kind != RecordKind::Reward && rec.schema_hash() != expected_schema {
                self.skipped_filtered += 1;
                return Ok(false);
            }
        }
        match rec.kind {
            RecordKind::Reward => {
                if self.options.join_delayed_rewards {
                    if let Some(target_seq) = rec.correlated_decision_seq() {
                        if let Some(&step_idx) = self.seq_to_step.get(&target_seq) {
                            self.rewards_buf[step_idx] += rec.reward;
                            self.delayed_rewards_joined += 1;
                            return Ok(true);
                        }
                    }
                }
                return Ok(false);
            }
            RecordKind::Event => {
                if !self.options.include_ssl_events {
                    return Ok(false);
                }
                self.write_obs_resized(rec.num_features(), rec.features_raw_le())?;
                self.act_w.write_all(&self.zero_act_bytes)?;
                if self.options.join_delayed_rewards {
                    self.rewards_buf.push(0.0);
                } else {
                    self.rew_w.write_all(&0.0f32.to_le_bytes())?;
                }
                self.done_w.write_all(&[u8::from(rec.is_done())])?;
                if let Some(w) = self.ts_w.as_mut() {
                    w.write_all(&rec.ts_ms.to_le_bytes())?;
                }
                if let Some(w) = self.is_dec_w.as_mut() {
                    w.write_all(&[0u8])?;
                }
                self.update_day(key.day_u32());
                self.num_steps += 1;
                self.num_ssl_events += 1;
                if rec.is_done() {
                    self.num_episodes += 1;
                }
                return Ok(true);
            }
            RecordKind::Decision => {}
            RecordKind::Checkpoint | RecordKind::AppliedAction => return Ok(false),
        }

        if rec.num_actions() != self.num_heads {
            return Err(ExportError::DimensionMismatch {
                expected: self.num_heads,
                got: rec.num_actions(),
            });
        }
        // Direct raw LE byte copy (or zero-pad/slice when `allow_obs_resize` is enabled).
        self.write_obs_resized(rec.num_features(), rec.features_raw_le())?;
        self.act_w.write_all(rec.actions_raw_le())?;
        if self.options.join_delayed_rewards {
            let idx = self.rewards_buf.len();
            self.rewards_buf.push(rec.reward);
            self.seq_to_step.insert(key.seq(), idx);
        } else {
            self.rew_w.write_all(&rec.reward.to_le_bytes())?;
        }
        let done_b: u8 = u8::from(rec.is_done());
        self.done_w.write_all(&[done_b])?;
        if let Some(w) = self.ts_w.as_mut() {
            w.write_all(&rec.ts_ms.to_le_bytes())?;
        }
        if let Some(w) = self.is_dec_w.as_mut() {
            w.write_all(&[1u8])?;
        }

        self.update_day(key.day_u32());
        self.num_steps += 1;
        if rec.is_done() {
            self.num_episodes += 1;
        }
        Ok(true)
    }

    #[inline]
    fn write_obs_resized(&mut self, got_features: usize, raw_le: &[u8]) -> Result<(), ExportError> {
        if got_features == self.obs_dim {
            self.obs_w.write_all(raw_le)?;
            return Ok(());
        }
        if !self.options.allow_obs_resize {
            return Err(ExportError::DimensionMismatch {
                expected: self.obs_dim,
                got: got_features,
            });
        }
        let target_bytes = self.obs_dim * 4;
        let copy_bytes = raw_le.len().min(target_bytes);
        self.obs_w.write_all(&raw_le[..copy_bytes])?;
        if copy_bytes < target_bytes {
            self.scratch.clear();
            self.scratch.resize(target_bytes - copy_bytes, 0u8);
            self.obs_w.write_all(&self.scratch)?;
        }
        Ok(())
    }

    fn update_day(&mut self, day: u32) {
        if day < self.day_min {
            self.day_min = day;
        }
        if day > self.day_max {
            self.day_max = day;
        }
    }

    /// Write one already-extracted `(obs, actions, reward, done)` transition directly (`0` allocs).
    #[inline]
    pub fn push_step(
        &mut self,
        day_u32: u32,
        obs: &[f32],
        actions: &[i32],
        reward: f32,
        done: bool,
    ) -> Result<(), ExportError> {
        if obs.len() != self.obs_dim {
            return Err(ExportError::DimensionMismatch {
                expected: self.obs_dim,
                got: obs.len(),
            });
        }
        if actions.len() != self.num_heads {
            return Err(ExportError::DimensionMismatch {
                expected: self.num_heads,
                got: actions.len(),
            });
        }
        let obs_bytes = obs.len() * 4;
        let act_bytes = actions.len() * 4;
        let need = obs_bytes.max(act_bytes);
        if self.scratch.len() < need {
            self.scratch.resize(need, 0);
        }
        for (chunk, &v) in self.scratch[..obs_bytes]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(obs.iter())
        {
            *chunk = v.to_le_bytes();
        }
        self.obs_w.write_all(&self.scratch[..obs_bytes])?;
        for (chunk, &a) in self.scratch[..act_bytes]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(actions.iter())
        {
            *chunk = a.to_le_bytes();
        }
        self.act_w.write_all(&self.scratch[..act_bytes])?;
        if self.options.join_delayed_rewards {
            self.rewards_buf.push(reward);
        } else {
            self.rew_w.write_all(&reward.to_le_bytes())?;
        }
        self.done_w.write_all(&[u8::from(done)])?;
        if let Some(w) = self.ts_w.as_mut() {
            w.write_all(&0i64.to_le_bytes())?;
        }
        if let Some(w) = self.is_dec_w.as_mut() {
            w.write_all(&[1u8])?;
        }
        self.update_day(day_u32);
        self.num_steps += 1;
        if done {
            self.num_episodes += 1;
        }
        Ok(())
    }

    /// Flush all binary tensor files and write `meta.json`.
    pub fn finish(mut self) -> io::Result<ExportSummary> {
        if self.options.join_delayed_rewards {
            for &r in &self.rewards_buf {
                self.rew_w.write_all(&r.to_le_bytes())?;
            }
        }
        self.obs_w.flush()?;
        self.act_w.flush()?;
        self.rew_w.flush()?;
        self.done_w.flush()?;
        if let Some(mut w) = self.ts_w {
            w.flush()?;
        }
        if let Some(mut w) = self.is_dec_w {
            w.flush()?;
        }
        let day_min = if self.num_steps == 0 { 0 } else { self.day_min };
        let summary = ExportSummary {
            obs_dim: self.obs_dim,
            num_heads: self.num_heads,
            num_steps: self.num_steps,
            num_episodes: self.num_episodes,
            num_ssl_events: self.num_ssl_events,
            delayed_rewards_joined: self.delayed_rewards_joined,
            day_min,
            day_max: self.day_max,
        };
        let meta = format!(
            "{{\"version\":2,\"obs_dim\":{},\"num_heads\":{},\"num_steps\":{},\"num_episodes\":{},\"num_ssl_events\":{},\"delayed_rewards_joined\":{},\"day_min\":{},\"day_max\":{},\"obs_dtype\":\"f32\",\"act_dtype\":\"i32\",\"rew_dtype\":\"f32\",\"done_dtype\":\"u8\"}}\n",
            summary.obs_dim,
            summary.num_heads,
            summary.num_steps,
            summary.num_episodes,
            summary.num_ssl_events,
            summary.delayed_rewards_joined,
            summary.day_min,
            summary.day_max,
        );
        fs::write(self.out_dir.join("meta.json"), meta)?;
        Ok(summary)
    }
}
