//! Opt-in dev-time `sm_61` cubin capture (`VF_CAPTURE_SM61=DIR`).
//!
//! When `VF_CAPTURE_SM61` is unset or empty, this module does nothing: zero `cuLink*` calls and
//! zero disk I/O. When set to a directory path, every lifted module (eager) and lifted lazy
//! kernel sub-module compiles its lifted PTX through NVIDIA's real `cuLinkCreate_v2` /
//! `cuLinkAddData_v2` / `cuLinkComplete` / `cuLinkDestroy` driver linker into a real `sm_61`
//! cubin ELF, writes deduplicated `(orig, lifted, sm61)` artifacts atomically, and appends an
//! event record to `DIR/events.jsonl`.
//!
//! Capture is strictly observational: any linker failure (for example, no current CUDA context
//! during an early `cuLibraryLoadData`, or a PTX rejection) is logged at `VF_LOG_LEVEL>=1` and
//! recorded in `events.jsonl` without breaking or altering normal driver execution.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use vf_fatbin as fatbin;

use crate::{REALS, config, idx, log};

type CUresult = c_int;
const CUDA_SUCCESS: CUresult = 0;
const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;

/// `CUjit_option` constants used for `cuLinkCreate_v2`.
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_JIT_TARGET: c_int = 9;
/// `CUjitInputType::CU_JIT_INPUT_PTX`.
const CU_JIT_INPUT_PTX: c_int = 1;
/// Size of the temporary error log buffer passed to `cuLinkCreate_v2`.
const LINK_ERROR_LOG_SIZE: usize = 64 * 1024;

type LinkCreate = unsafe extern "C" fn(c_uint, *mut c_int, *mut *mut c_void, *mut *mut c_void) -> CUresult;
type LinkAddData = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *mut c_void,
    usize,
    *const c_char,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CUresult;
type LinkComplete = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize) -> CUresult;
type LinkDestroy = unsafe extern "C" fn(*mut c_void) -> CUresult;

/// Metadata about a captured original guest image (cubin or fatbin) that went through the lift.
#[derive(Clone, Debug)]
pub struct CaptureSource {
    pub orig_key: String,
    pub orig_kind: &'static str,
    pub orig_size: usize,
    pub orig_path: String,
    pub orig_cubin_paths: Vec<String>,
    pub from_sm: u32,
}

/// Error returned when compiling lifted PTX to an `sm_61` cubin via the driver linker.
#[derive(Clone, Debug)]
pub struct LinkError {
    pub code: i32,
    pub message: String,
}

/// Parsed CUDA ELF metadata from a compiled cubin header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfInfo {
    pub sm: u32,
    pub e_flags: u32,
}

/// Parse `VF_CAPTURE_SM61` value: `None` when unset or empty/whitespace-only.
pub fn parse_capture_dir(value: Option<&str>) -> Option<PathBuf> {
    let trimmed = value?.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(PathBuf::from(trimmed))
    }
}

/// Validate a compiled cubin starts with `\x7fELF` and parse its SM architecture and `e_flags`.
pub fn parse_elf_info(bytes: &[u8]) -> Option<ElfInfo> {
    let sm = fatbin::cubin_sm(bytes)?;
    let e_flags = u32::from_le_bytes(bytes[0x30..0x34].try_into().ok()?);
    Some(ElfInfo { sm, e_flags })
}

/// Extract lifted PTX text (without trailing NUL bytes) from an adapted image (raw PTX or fatbin).
pub fn extract_lifted_ptx(adapted: &[u8], target_sm: u32) -> Option<Vec<u8>> {
    if adapted.is_empty() {
        return None;
    }
    if adapted.len() >= 4 && u32::from_le_bytes(adapted[..4].try_into().ok()?) == fatbin::MAGIC {
        let fat = fatbin::parse(adapted).ok()?;
        let entry = fat
            .entries
            .iter()
            .find(|e| e.kind() == fatbin::KIND_PTX && e.sm() == target_sm)
            .or_else(|| {
                fat.entries
                    .iter()
                    .find(|e| e.kind() == fatbin::KIND_PTX && e.sm() <= 70)
            })
            .or_else(|| fat.entries.iter().find(|e| e.kind() == fatbin::KIND_PTX))?;
        let payload = entry.payload().ok()?;
        return Some(strip_trailing_nuls(&payload).to_vec());
    }
    let clean = strip_trailing_nuls(adapted);
    if vf_ptx::header(clean).is_some() {
        Some(clean.to_vec())
    } else {
        None
    }
}

fn strip_trailing_nuls(mut bytes: &[u8]) -> &[u8] {
    while let Some(&0) = bytes.last() {
        bytes = &bytes[..bytes.len() - 1];
    }
    bytes
}

fn hash_hex(bytes: &[u8]) -> String {
    format!("{:016x}", crate::images::xxh64(bytes))
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Atomically write `bytes` to `path` if `path` does not already exist.
/// Returns `Ok(true)` if newly written, `Ok(false)` if already present.
fn write_if_missing_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<bool> {
    if path.exists() {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Relaxed);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "artifact".to_string());
    let tmp = path.with_file_name(format!(".{file_name}.tmp-{}-{seq}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        if path.exists() {
            return Ok(false);
        }
        return Err(e);
    }
    Ok(true)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => json_escape(v),
        None => "null".to_string(),
    }
}

fn json_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_i32(v: Option<i32>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn json_str_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(item));
    }
    out.push(']');
    out
}

struct EventRecord<'a> {
    mode: &'a str,
    who: &'a str,
    source: &'a CaptureSource,
    target_sm: u32,
    kernel: Option<&'a str>,
    kernel_hash: Option<&'a str>,
    lifted_path: Option<&'a str>,
    lifted_size: Option<usize>,
    sm61_path: Option<&'a str>,
    sm61_size: Option<usize>,
    sm61_elf_sm: Option<u32>,
    sm61_e_flags: Option<u32>,
    compile_ms: f64,
    dedup_hit: bool,
    link_status: &'a str,
    link_error_code: Option<i32>,
    link_error: Option<&'a str>,
}

/// Manages writing captured `(orig, lifted, sm61)` artifacts and `events.jsonl` under `dir`.
pub struct CaptureSink {
    dir: PathBuf,
    log_lock: Mutex<()>,
}

impl CaptureSink {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            log_lock: Mutex::new(()),
        }
    }

    /// Save the original guest bytes under `orig/<orig_key>.bin` (deduplicated) and, if it is a
    /// fat binary, also extract embedded `sm_<from_sm>` cubin entries under
    /// `orig/<orig_key>.sm<from_sm>.cubin`.
    pub fn register_original(&self, original: &[u8], orig_kind: &'static str, from_sm: u32) -> Option<CaptureSource> {
        let orig_key = hash_hex(original);
        let orig_rel = format!("orig/{orig_key}.bin");
        if let Err(e) = write_if_missing_atomic(&self.dir.join(&orig_rel), original) {
            log::warn(format_args!("capture: failed to write {orig_rel}: {e}"));
            return None;
        }

        let mut orig_cubin_paths = Vec::new();
        if orig_kind == "cubin" && fatbin::is_elf(original) {
            orig_cubin_paths.push(orig_rel.clone());
        } else if original.len() >= 4
            && original[..4] == fatbin::MAGIC.to_le_bytes()
            && let Ok(fat) = fatbin::parse(original)
        {
            let matching: Vec<_> = fat
                .entries
                .iter()
                .filter(|e| e.kind() == fatbin::KIND_ELF && e.sm() == from_sm)
                .collect();
            for (i, entry) in matching.iter().enumerate() {
                if let Ok(payload) = entry.payload()
                    && fatbin::is_elf(&payload)
                {
                    let rel = if matching.len() == 1 {
                        format!("orig/{orig_key}.sm{from_sm}.cubin")
                    } else {
                        format!("orig/{orig_key}.sm{from_sm}.{i}.cubin")
                    };
                    if let Err(e) = write_if_missing_atomic(&self.dir.join(&rel), &payload) {
                        log::warn(format_args!("capture: failed to write {rel}: {e}"));
                    } else {
                        orig_cubin_paths.push(rel);
                    }
                }
            }
        }

        Some(CaptureSource {
            orig_key,
            orig_kind,
            orig_size: original.len(),
            orig_path: orig_rel,
            orig_cubin_paths,
            from_sm,
        })
    }

    pub fn capture_eager_with<F>(
        &self,
        source: &CaptureSource,
        who: &str,
        ptx: &[u8],
        target_sm: u32,
        compile: F,
    ) -> Result<bool, LinkError>
    where
        F: FnOnce(&[u8], u32) -> Result<Vec<u8>, LinkError>,
    {
        self.capture_artifact_with("eager", source, who, None, &source.orig_key, ptx, target_sm, compile)
    }

    pub fn capture_materialized_with<F>(
        &self,
        source: &CaptureSource,
        who: &str,
        ptx: &[u8],
        target_sm: u32,
        compile: F,
    ) -> Result<bool, LinkError>
    where
        F: FnOnce(&[u8], u32) -> Result<Vec<u8>, LinkError>,
    {
        let key = format!("{}__materialized", source.orig_key);
        self.capture_artifact_with("lazy_materialize", source, who, None, &key, ptx, target_sm, compile)
    }

    pub fn capture_lazy_kernel_with<F>(
        &self,
        source: &CaptureSource,
        who: &str,
        kernel: &str,
        ptx: &[u8],
        target_sm: u32,
        compile: F,
    ) -> Result<bool, LinkError>
    where
        F: FnOnce(&[u8], u32) -> Result<Vec<u8>, LinkError>,
    {
        let khash = hash_hex(kernel.as_bytes());
        let artifact_key = format!("{}__{khash}", source.orig_key);
        self.capture_artifact_with(
            "lazy_kernel",
            source,
            who,
            Some((kernel, &khash)),
            &artifact_key,
            ptx,
            target_sm,
            compile,
        )
    }

    /// Record a lookup / dedup hit for a kernel whose sub-module or eager module was already loaded.
    pub fn record_kernel_event(&self, mode: &str, who: &str, source: &CaptureSource, kernel: &str, target_sm: u32) {
        let khash = hash_hex(kernel.as_bytes());
        let artifact_key = if mode == "lazy_kernel_hit" {
            format!("{}__{khash}", source.orig_key)
        } else {
            source.orig_key.clone()
        };
        let lifted_rel = format!("lifted/{artifact_key}.ptx");
        let sm61_rel = format!("sm61/{artifact_key}.sm61.cubin");
        let lifted_full = self.dir.join(&lifted_rel);
        let sm61_full = self.dir.join(&sm61_rel);
        let lifted_size = std::fs::metadata(&lifted_full).ok().map(|m| m.len() as usize);
        let (sm61_path, sm61_size, sm61_elf) = read_existing_cubin_meta(&sm61_full, &sm61_rel);
        self.append_event(&EventRecord {
            mode,
            who,
            source,
            target_sm,
            kernel: Some(kernel),
            kernel_hash: Some(&khash),
            lifted_path: lifted_size.map(|_| lifted_rel.as_str()),
            lifted_size,
            sm61_path: sm61_path.as_deref(),
            sm61_size,
            sm61_elf_sm: sm61_elf.map(|e| e.sm),
            sm61_e_flags: sm61_elf.map(|e| e.e_flags),
            compile_ms: 0.0,
            dedup_hit: true,
            link_status: "dedup",
            link_error_code: None,
            link_error: None,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_artifact_with<F>(
        &self,
        mode: &str,
        source: &CaptureSource,
        who: &str,
        kernel_info: Option<(&str, &str)>,
        artifact_key: &str,
        ptx: &[u8],
        target_sm: u32,
        compile: F,
    ) -> Result<bool, LinkError>
    where
        F: FnOnce(&[u8], u32) -> Result<Vec<u8>, LinkError>,
    {
        let ptx_clean = strip_trailing_nuls(ptx);
        let lifted_rel = format!("lifted/{artifact_key}.ptx");
        if let Err(e) = write_if_missing_atomic(&self.dir.join(&lifted_rel), ptx_clean) {
            log::warn(format_args!("capture: failed to write {lifted_rel}: {e}"));
        }

        let sm61_rel = format!("sm61/{artifact_key}.sm61.cubin");
        let sm61_full = self.dir.join(&sm61_rel);

        // Deduplicate compilation when the compiled sm_61 cubin already exists on disk.
        if let (Some(existing_rel), Some(existing_size), Some(existing_elf)) =
            read_existing_cubin_meta(&sm61_full, &sm61_rel)
        {
            self.append_event(&EventRecord {
                mode,
                who,
                source,
                target_sm,
                kernel: kernel_info.map(|(k, _)| k),
                kernel_hash: kernel_info.map(|(_, h)| h),
                lifted_path: Some(&lifted_rel),
                lifted_size: Some(ptx_clean.len()),
                sm61_path: Some(&existing_rel),
                sm61_size: Some(existing_size),
                sm61_elf_sm: Some(existing_elf.sm),
                sm61_e_flags: Some(existing_elf.e_flags),
                compile_ms: 0.0,
                dedup_hit: true,
                link_status: "dedup",
                link_error_code: None,
                link_error: None,
            });
            return Ok(true);
        }

        let t0 = Instant::now();
        let compiled = compile(ptx_clean, target_sm);
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

        match compiled {
            Ok(cubin) => {
                let Some(elf) = parse_elf_info(&cubin) else {
                    let err = LinkError {
                        code: -2,
                        message: format!(
                            "cuLinkComplete returned {} bytes that are not a valid cubin ELF",
                            cubin.len()
                        ),
                    };
                    log::warn(format_args!(
                        "capture ({mode}, {who}): {} ({})",
                        err.message,
                        kernel_info.map_or(source.orig_key.as_str(), |(k, _)| k)
                    ));
                    self.append_event(&EventRecord {
                        mode,
                        who,
                        source,
                        target_sm,
                        kernel: kernel_info.map(|(k, _)| k),
                        kernel_hash: kernel_info.map(|(_, h)| h),
                        lifted_path: Some(&lifted_rel),
                        lifted_size: Some(ptx_clean.len()),
                        sm61_path: None,
                        sm61_size: None,
                        sm61_elf_sm: None,
                        sm61_e_flags: None,
                        compile_ms,
                        dedup_hit: false,
                        link_status: "err",
                        link_error_code: Some(err.code),
                        link_error: Some(&err.message),
                    });
                    return Err(err);
                };

                if let Err(e) = write_if_missing_atomic(&sm61_full, &cubin) {
                    let err = LinkError {
                        code: -3,
                        message: format!("failed to write {sm61_rel}: {e}"),
                    };
                    log::warn(format_args!("capture ({mode}, {who}): {}", err.message));
                    self.append_event(&EventRecord {
                        mode,
                        who,
                        source,
                        target_sm,
                        kernel: kernel_info.map(|(k, _)| k),
                        kernel_hash: kernel_info.map(|(_, h)| h),
                        lifted_path: Some(&lifted_rel),
                        lifted_size: Some(ptx_clean.len()),
                        sm61_path: None,
                        sm61_size: None,
                        sm61_elf_sm: None,
                        sm61_e_flags: None,
                        compile_ms,
                        dedup_hit: false,
                        link_status: "err",
                        link_error_code: Some(err.code),
                        link_error: Some(&err.message),
                    });
                    return Err(err);
                }

                self.append_event(&EventRecord {
                    mode,
                    who,
                    source,
                    target_sm,
                    kernel: kernel_info.map(|(k, _)| k),
                    kernel_hash: kernel_info.map(|(_, h)| h),
                    lifted_path: Some(&lifted_rel),
                    lifted_size: Some(ptx_clean.len()),
                    sm61_path: Some(&sm61_rel),
                    sm61_size: Some(cubin.len()),
                    sm61_elf_sm: Some(elf.sm),
                    sm61_e_flags: Some(elf.e_flags),
                    compile_ms,
                    dedup_hit: false,
                    link_status: "ok",
                    link_error_code: None,
                    link_error: None,
                });
                Ok(true)
            }
            Err(err) => {
                log::warn(format_args!(
                    "capture ({mode}, {who}) failed for {} (error {}): {}",
                    kernel_info.map_or(source.orig_key.as_str(), |(k, _)| k),
                    err.code,
                    err.message
                ));
                self.append_event(&EventRecord {
                    mode,
                    who,
                    source,
                    target_sm,
                    kernel: kernel_info.map(|(k, _)| k),
                    kernel_hash: kernel_info.map(|(_, h)| h),
                    lifted_path: Some(&lifted_rel),
                    lifted_size: Some(ptx_clean.len()),
                    sm61_path: None,
                    sm61_size: None,
                    sm61_elf_sm: None,
                    sm61_e_flags: None,
                    compile_ms,
                    dedup_hit: false,
                    link_status: "err",
                    link_error_code: Some(err.code),
                    link_error: Some(&err.message),
                });
                Err(err)
            }
        }
    }

    fn append_event(&self, ev: &EventRecord<'_>) {
        let line = format!(
            "{{\"ts_ms\":{},\"pid\":{},\"mode\":{},\"who\":{},\"orig_key\":{},\"orig_kind\":{},\"orig_size\":{},\
             \"orig_path\":{},\"orig_cubin_paths\":{},\"from_sm\":{},\"target_sm\":{},\"kernel\":{},\
             \"kernel_hash\":{},\"lifted_path\":{},\"lifted_size\":{},\"sm61_path\":{},\"sm61_size\":{},\
             \"sm61_elf_sm\":{},\"sm61_e_flags\":{},\"compile_ms\":{:.3},\"dedup_hit\":{},\"link_status\":{},\
             \"link_error_code\":{},\"link_error\":{}}}\n",
            now_unix_ms(),
            std::process::id(),
            json_escape(ev.mode),
            json_escape(ev.who),
            json_escape(&ev.source.orig_key),
            json_escape(ev.source.orig_kind),
            ev.source.orig_size,
            json_escape(&ev.source.orig_path),
            json_str_array(&ev.source.orig_cubin_paths),
            ev.source.from_sm,
            ev.target_sm,
            json_opt_str(ev.kernel),
            json_opt_str(ev.kernel_hash),
            json_opt_str(ev.lifted_path),
            json_opt_u64(ev.lifted_size.map(|n| n as u64)),
            json_opt_str(ev.sm61_path),
            json_opt_u64(ev.sm61_size.map(|n| n as u64)),
            json_opt_u64(ev.sm61_elf_sm.map(u64::from)),
            json_opt_u64(ev.sm61_e_flags.map(u64::from)),
            ev.compile_ms,
            if ev.dedup_hit { "true" } else { "false" },
            json_escape(ev.link_status),
            json_opt_i32(ev.link_error_code),
            json_opt_str(ev.link_error),
        );

        let _guard = self.log_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = std::fs::create_dir_all(&self.dir) {
            log::warn(format_args!("capture: failed to create {}: {e}", self.dir.display()));
            return;
        }
        let path = self.dir.join("events.jsonl");
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(mut f) => {
                if let Err(e) = f.write_all(line.as_bytes()) {
                    log::warn(format_args!("capture: failed to append {}: {e}", path.display()));
                }
            }
            Err(e) => {
                log::warn(format_args!("capture: failed to open {}: {e}", path.display()));
            }
        }
    }
}

fn read_existing_cubin_meta(full_path: &Path, rel: &str) -> (Option<String>, Option<usize>, Option<ElfInfo>) {
    let Ok(meta) = std::fs::metadata(full_path) else {
        return (None, None, None);
    };
    if !meta.is_file() || meta.len() < 0x40 {
        return (None, None, None);
    }
    let Ok(mut f) = std::fs::File::open(full_path) else {
        return (None, None, None);
    };
    let mut header = [0u8; 64];
    use std::io::Read as _;
    if f.read_exact(&mut header).is_err() {
        return (None, None, None);
    }
    let Some(info) = parse_elf_info(&header) else {
        return (None, None, None);
    };
    (Some(rel.to_string()), Some(meta.len() as usize), Some(info))
}

struct LinkStateGuard {
    state: *mut c_void,
    destroy: LinkDestroy,
}

impl Drop for LinkStateGuard {
    fn drop(&mut self) {
        if !self.state.is_null() {
            // SAFETY: `state` was returned by `cuLinkCreate_v2` and has not been destroyed yet.
            unsafe { (self.destroy)(self.state) };
        }
    }
}

fn extract_error_log(buf: &[u8]) -> String {
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let text = String::from_utf8_lossy(&buf[..len]);
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).take(5).collect();
    lines.join(" | ")
}

/// Compile NUL-terminated or raw PTX text to a real cubin ELF using NVIDIA's driver linker
/// (`cuLinkCreate_v2` -> `cuLinkAddData_v2` -> `cuLinkComplete` -> `cuLinkDestroy`).
fn compile_ptx_with_driver(ptx: &[u8], target_sm: u32) -> Result<Vec<u8>, LinkError> {
    let create_addr = REALS[idx::cuLinkCreate_v2].load(Relaxed);
    let add_addr = REALS[idx::cuLinkAddData_v2].load(Relaxed);
    let complete_addr = REALS[idx::cuLinkComplete].load(Relaxed);
    let destroy_addr = REALS[idx::cuLinkDestroy].load(Relaxed);
    if create_addr == 0 || add_addr == 0 || complete_addr == 0 || destroy_addr == 0 {
        return Err(LinkError {
            code: -1,
            message: "driver cuLink* symbols are not resolved".into(),
        });
    }

    // SAFETY: REALS holds NVIDIA's resolved driver entry points matching these prototypes.
    let create: LinkCreate = unsafe { std::mem::transmute(create_addr) };
    let add_data: LinkAddData = unsafe { std::mem::transmute(add_addr) };
    let complete: LinkComplete = unsafe { std::mem::transmute(complete_addr) };
    let destroy: LinkDestroy = unsafe { std::mem::transmute(destroy_addr) };

    let mut error_log = vec![0u8; LINK_ERROR_LOG_SIZE];
    let mut opts = [
        CU_JIT_TARGET,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    ];
    let mut vals: [*mut c_void; 3] = [
        target_sm as usize as *mut c_void,
        error_log.as_mut_ptr().cast(),
        error_log.len() as *mut c_void,
    ];
    let mut state: *mut c_void = std::ptr::null_mut();

    // SAFETY: options and values arrays have length 3 and live for the call.
    let rc = unsafe { create(opts.len() as c_uint, opts.as_mut_ptr(), vals.as_mut_ptr(), &mut state) };
    if rc != CUDA_SUCCESS || state.is_null() {
        let detail = extract_error_log(&error_log);
        let msg = if detail.is_empty() {
            format!("cuLinkCreate_v2 failed (error {rc})")
        } else {
            format!("cuLinkCreate_v2 failed (error {rc}): {detail}")
        };
        return Err(LinkError { code: rc, message: msg });
    }
    let _guard = LinkStateGuard { state, destroy };

    let mut ptx_z = Vec::with_capacity(ptx.len() + 1);
    ptx_z.extend_from_slice(strip_trailing_nuls(ptx));
    ptx_z.push(0);

    let name = c"vf_capture.ptx";
    // SAFETY: `state` is valid; `ptx_z` is NUL-terminated and lives for the call.
    let rc = unsafe {
        add_data(
            state,
            CU_JIT_INPUT_PTX,
            ptx_z.as_mut_ptr().cast(),
            ptx_z.len(),
            name.as_ptr(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if rc != CUDA_SUCCESS {
        let detail = extract_error_log(&error_log);
        let msg = if detail.is_empty() {
            format!("cuLinkAddData_v2 failed (error {rc})")
        } else {
            format!("cuLinkAddData_v2 failed (error {rc}): {detail}")
        };
        return Err(LinkError { code: rc, message: msg });
    }

    let mut cubin_ptr: *mut c_void = std::ptr::null_mut();
    let mut cubin_size: usize = 0;
    // SAFETY: `state` is valid; `cubin_ptr` and `cubin_size` are writable.
    let rc = unsafe { complete(state, &mut cubin_ptr, &mut cubin_size) };
    if rc != CUDA_SUCCESS || cubin_ptr.is_null() || cubin_size == 0 {
        let detail = extract_error_log(&error_log);
        let msg = if detail.is_empty() {
            format!("cuLinkComplete failed (error {rc})")
        } else {
            format!("cuLinkComplete failed (error {rc}): {detail}")
        };
        return Err(LinkError { code: rc, message: msg });
    }

    // Copy the cubin bytes BEFORE `_guard` calls `cuLinkDestroy`, which frees `cubin_ptr`.
    // SAFETY: `cuLinkComplete` returned a valid buffer of `cubin_size` bytes owned by `state`.
    let cubin = unsafe { std::slice::from_raw_parts(cubin_ptr as *const u8, cubin_size) }.to_vec();
    Ok(cubin)
}

// ---- Global singleton & hook entry points ----------------------------------------------------------

type PendingEager = (CaptureSource, String, Vec<u8>);

static SINK: OnceLock<Option<CaptureSink>> = OnceLock::new();
/// Eager lifted loads that could not run `cuLinkCreate_v2` yet because no CUDA context was active
/// at `cuLibraryLoadData` time; retried on first `cuLibraryGetKernel` / `cuModuleGetFunction`.
static PENDING_EAGER: LazyLock<Mutex<HashMap<usize, PendingEager>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
/// Live eager lifted module/library handles, for recording kernel lookups in `events.jsonl`.
static EAGER_SOURCES: LazyLock<Mutex<HashMap<usize, CaptureSource>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn sink() -> Option<&'static CaptureSink> {
    SINK.get_or_init(|| {
        let dir = parse_capture_dir(std::env::var("VF_CAPTURE_SM61").ok().as_deref())?;
        Some(CaptureSink::new(dir))
    })
    .as_ref()
}

/// Whether `VF_CAPTURE_SM61=DIR` is enabled. Zero overhead when unset or empty.
pub fn enabled() -> bool {
    sink().is_some()
}

/// Register the original guest bytes of an image whose `vf-adapt` outcome was `Outcome::Lifted`.
pub fn register_lifted_original(original: &[u8], orig_kind: &'static str, from_sm: u32) -> Option<CaptureSource> {
    let sink = sink()?;
    sink.register_original(original, orig_kind, from_sm)
}

/// When a lazy library is restored from the proxy cache (`lazy::setup_from_cache`), detect whether
/// its original fatbin would take the lift route under `policy`, and if so register its original
/// bytes so subsequent `lazy::get_kernel` calls still capture `sm_61` cubins.
pub fn register_cached_if_lifted(original: &[u8], policy: &vf_adapt::Policy) -> Option<CaptureSource> {
    let sink = sink()?;
    let from_sm = lifted_fatbin_source_sm(original, policy)?;
    sink.register_original(original, "fatbin", from_sm)
}

/// Determine the source SM (75 or 80) if `original` is a fatbin that `policy` lifts to PTX.
pub fn lifted_fatbin_source_sm(original: &[u8], policy: &vf_adapt::Policy) -> Option<u32> {
    if policy.device_sm != 61
        || !matches!(
            policy.translate,
            vf_adapt::Translate::WithoutPtx
                | vf_adapt::Translate::First
                | vf_adapt::Translate::Force
                | vf_adapt::Translate::Lift
        )
    {
        return None;
    }
    if original.len() < 4 || original[..4] != fatbin::MAGIC.to_le_bytes() {
        return None;
    }
    let fat = fatbin::parse(original).ok()?;
    if fat.entries.iter().any(|e| policy.usable(e)) {
        return None;
    }
    if policy.translate == vf_adapt::Translate::WithoutPtx
        && fat
            .entries
            .iter()
            .any(|e| e.kind() == fatbin::KIND_PTX && (e.sm() <= policy.device_sm || e.sm() > policy.device_sm))
    {
        return None;
    }
    fat.entries
        .iter()
        .filter(|e| e.kind() == fatbin::KIND_ELF && matches!(e.sm(), 75 | 80))
        .map(fatbin::Entry::sm)
        .min()
}

/// Capture an eagerly loaded lifted module (from `cuModuleLoad*`, `cuLibraryLoad*` eager path, or
/// `cuLinkAddData*`). Strictly observational: never fails the load.
pub fn on_eager_loaded(handle: Option<usize>, source: &CaptureSource, who: &str, adapted_bytes: &[u8]) {
    let Some(sink) = sink() else {
        return;
    };
    let target_sm = config().policy.device_sm;
    let Some(ptx) = extract_lifted_ptx(adapted_bytes, target_sm) else {
        log::warn(format_args!(
            "capture ({who}): lifted image {} contains no extractable PTX",
            source.orig_key
        ));
        return;
    };
    if let Some(h) = handle {
        EAGER_SOURCES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(h, source.clone());
    }
    if let Err(err) = sink.capture_eager_with(source, who, &ptx, target_sm, compile_ptx_with_driver)
        && err.code == CUDA_ERROR_INVALID_CONTEXT
        && let Some(h) = handle
    {
        // Context-free `cuLibraryLoadData` before any CUDA context exists: defer retry until the
        // first kernel lookup on this handle, when a context is active.
        PENDING_EAGER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(h, (source.clone(), who.to_string(), ptx));
    }
}

/// Capture a lazily compiled lifted kernel sub-module (in `lazy::get_kernel`).
pub fn on_lazy_kernel_compiled(source: &CaptureSource, kernel: &str, sub_ptx: &[u8]) {
    let Some(sink) = sink() else {
        return;
    };
    let target_sm = config().policy.device_sm;
    let _ = sink.capture_lazy_kernel_with(
        source,
        "cuLibraryGetKernel",
        kernel,
        sub_ptx,
        target_sm,
        compile_ptx_with_driver,
    );
}

/// Record a repeat lookup hit on a lazily compiled kernel already ready in memory.
pub fn on_lazy_kernel_hit(source: &CaptureSource, kernel: &str) {
    let Some(sink) = sink() else {
        return;
    };
    let target_sm = config().policy.device_sm;
    sink.record_kernel_event("lazy_kernel_hit", "cuLibraryGetKernel", source, kernel, target_sm);
}

/// Capture a lifted lazy library that fell back to whole-module materialization.
pub fn on_lazy_materialized(source: &CaptureSource, adapted_bytes: &[u8]) {
    let Some(sink) = sink() else {
        return;
    };
    let target_sm = config().policy.device_sm;
    let Some(ptx) = extract_lifted_ptx(adapted_bytes, target_sm) else {
        return;
    };
    let _ = sink.capture_materialized_with(source, "lazy::materialize", &ptx, target_sm, compile_ptx_with_driver);
}

/// Called on successful kernel lookup (`cuModuleGetFunction` / `cuLibraryGetKernel`):
/// retries deferred eager capture if the initial load had no CUDA context, and logs kernel lookups
/// on eager lifted modules for hotspot tracking.
pub fn on_kernel_lookup(handle: usize, who: &str, kernel: &str) {
    let Some(sink) = sink() else {
        return;
    };
    let target_sm = config().policy.device_sm;
    let pending = PENDING_EAGER.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle);
    if let Some((source, orig_who, ptx)) = pending {
        let _ = sink.capture_eager_with(&source, &orig_who, &ptx, target_sm, compile_ptx_with_driver);
    }
    let source = EAGER_SOURCES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .cloned();
    if let Some(source) = source {
        sink.record_kernel_event("kernel_lookup", who, &source, kernel, target_sm);
    }
}

/// Clean up per-handle capture tracking when a module or library is unloaded.
pub fn on_unload(handle: usize) {
    if !enabled() {
        return;
    }
    PENDING_EAGER.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle);
    EAGER_SOURCES.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vf-capture-test-{}-{tag}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn fake_cubin_elf(sm: u32, abi_version: u8) -> Vec<u8> {
        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // 64-bit
        buf[5] = 1; // little-endian
        buf[8] = abi_version;
        let e_flags = if abi_version >= 8 { (sm << 8) | 0x5 } else { sm };
        buf[0x30..0x34].copy_from_slice(&e_flags.to_le_bytes());
        buf
    }

    #[test]
    fn disabled_when_env_unset_or_empty() {
        assert_eq!(parse_capture_dir(None), None);
        assert_eq!(parse_capture_dir(Some("")), None);
        assert_eq!(parse_capture_dir(Some("   ")), None);
        assert_eq!(parse_capture_dir(Some("/tmp/cap")), Some(PathBuf::from("/tmp/cap")));
    }

    #[test]
    fn parses_elf_sm_and_flags() {
        let abi8 = fake_cubin_elf(61, 8);
        let info8 = parse_elf_info(&abi8).expect("valid ABI v8 ELF");
        assert_eq!(info8.sm, 61);
        assert_eq!(info8.e_flags, (61 << 8) | 0x5);

        let abi7 = fake_cubin_elf(61, 7);
        let info7 = parse_elf_info(&abi7).expect("valid ABI v7 ELF");
        assert_eq!(info7.sm, 61);
        assert_eq!(info7.e_flags, 61);

        assert_eq!(parse_elf_info(b"not an elf"), None);
        assert_eq!(parse_elf_info(b"\x7fELFshort"), None);
    }

    #[test]
    fn eager_capture_writes_deduped_artifacts_and_jsonl() {
        let dir = temp_dir("eager");
        let sink = CaptureSink::new(dir.clone());
        let orig = fake_cubin_elf(75, 8);
        let ptx = b".version 6.5\n.target sm_61\n.address_size 64\n.visible .entry k0() { ret; }\n";
        let compiled_sm61 = fake_cubin_elf(61, 8);

        let source = sink
            .register_original(&orig, "cubin", 75)
            .expect("register_original succeeds");
        assert!(dir.join(&source.orig_path).is_file());
        assert_eq!(std::fs::read(dir.join(&source.orig_path)).unwrap(), orig);
        assert_eq!(source.orig_cubin_paths, vec![source.orig_path.clone()]);

        let calls = AtomicUsize::new(0);
        let ok1 = sink
            .capture_eager_with(&source, "cuModuleLoadData", ptx, 61, |_ptx, sm| {
                assert_eq!(sm, 61);
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(compiled_sm61.clone())
            })
            .expect("first compile succeeds");
        assert!(ok1);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Second capture of the same artifact must dedup compilation but still append an event.
        let ok2 = sink
            .capture_eager_with(&source, "cuModuleLoadData", ptx, 61, |_ptx, _sm| {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(compiled_sm61.clone())
            })
            .expect("dedup capture succeeds");
        assert!(ok2);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let lifted_path = dir.join("lifted").join(format!("{}.ptx", source.orig_key));
        let sm61_path = dir.join("sm61").join(format!("{}.sm61.cubin", source.orig_key));
        assert_eq!(std::fs::read(&lifted_path).unwrap(), ptx);
        assert_eq!(std::fs::read(&sm61_path).unwrap(), compiled_sm61);

        let events = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let lines: Vec<&str> = events.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\"mode\":\"eager\""));
        assert!(lines[0].contains("\"link_status\":\"ok\""));
        assert!(lines[0].contains("\"sm61_elf_sm\":61"));
        assert!(lines[0].contains("\"dedup_hit\":false"));
        assert!(lines[1].contains("\"link_status\":\"dedup\""));
        assert!(lines[1].contains("\"dedup_hit\":true"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lazy_kernel_capture_writes_per_kernel_artifacts_and_records_errors() {
        let dir = temp_dir("lazy");
        let sink = CaptureSink::new(dir.clone());
        let orig = b"dummy-fatbin-bytes";
        let ptx = b".version 6.5\n.target sm_61\n.address_size 64\n.visible .entry saxpy() { ret; }\n\0";
        let compiled_sm61 = fake_cubin_elf(61, 8);

        let source = sink
            .register_original(orig, "fatbin", 75)
            .expect("register_original succeeds");

        let ok = sink
            .capture_lazy_kernel_with(&source, "cuLibraryGetKernel", "saxpy", ptx, 61, |_ptx, sm| {
                assert_eq!(sm, 61);
                Ok(compiled_sm61.clone())
            })
            .expect("lazy compile succeeds");
        assert!(ok);

        // Error path must not write corrupt cubin, must still preserve lifted PTX, and must log error.
        let err = sink
            .capture_lazy_kernel_with(&source, "cuLibraryGetKernel", "broken_k", ptx, 61, |_ptx, _sm| {
                Err(LinkError {
                    code: 201,
                    message: "CUDA_ERROR_INVALID_CONTEXT".into(),
                })
            })
            .expect_err("returns linker error to caller");
        assert_eq!(err.code, 201);

        // Non-ELF output from compiler must be rejected and logged cleanly.
        let bad_elf = sink.capture_lazy_kernel_with(&source, "cuLibraryGetKernel", "bad_elf_k", ptx, 61, |_, _| {
            Ok(b"NOT_AN_ELF".to_vec())
        });
        assert!(bad_elf.is_err());

        let events = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let lines: Vec<&str> = events.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("\"mode\":\"lazy_kernel\""));
        assert!(lines[0].contains("\"kernel\":\"saxpy\""));
        assert!(lines[0].contains("\"link_status\":\"ok\""));
        assert!(lines[1].contains("\"kernel\":\"broken_k\""));
        assert!(lines[1].contains("\"link_status\":\"err\""));
        assert!(lines[1].contains("\"link_error_code\":201"));
        assert!(lines[2].contains("\"kernel\":\"bad_elf_k\""));
        assert!(lines[2].contains("\"link_status\":\"err\""));

        let broken_hash = hash_hex(b"broken_k");
        assert!(
            dir.join("lifted")
                .join(format!("{}__{broken_hash}.ptx", source.orig_key))
                .is_file()
        );
        assert!(
            !dir.join("sm61")
                .join(format!("{}__{broken_hash}.sm61.cubin", source.orig_key))
                .exists()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn build_test_fatbin(entries: &[(u16, u32, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for &(kind, sm, payload) in entries {
            let mut data = payload.to_vec();
            if kind == fatbin::KIND_PTX {
                data.push(0);
            }
            data.resize(data.len().next_multiple_of(8), 0);
            let mut hdr = [0u8; 64];
            hdr[0..2].copy_from_slice(&kind.to_le_bytes());
            hdr[2..4].copy_from_slice(&0x0101u16.to_le_bytes());
            hdr[4..8].copy_from_slice(&64u32.to_le_bytes());
            hdr[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
            hdr[0x1c..0x20].copy_from_slice(&sm.to_le_bytes());
            body.extend_from_slice(&hdr);
            body.extend_from_slice(&data);
        }
        let mut out = Vec::with_capacity(16 + body.len());
        out.extend_from_slice(&fatbin::MAGIC.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn extracts_sm75_cubin_from_fatbin_and_detects_lifted_policy() {
        let dir = temp_dir("fatbin");
        let sink = CaptureSink::new(dir.clone());
        let cubin75 = fake_cubin_elf(75, 8);
        let fat_bytes = build_test_fatbin(&[(fatbin::KIND_ELF, 75, &cubin75)]);

        let policy = vf_adapt::Policy {
            device_sm: 61,
            ..Default::default()
        };
        assert_eq!(lifted_fatbin_source_sm(&fat_bytes, &policy), Some(75));

        let source = sink
            .register_original(&fat_bytes, "fatbin", 75)
            .expect("register_original fatbin");
        assert_eq!(source.orig_cubin_paths.len(), 1);
        assert_eq!(std::fs::read(dir.join(&source.orig_cubin_paths[0])).unwrap(), cubin75);

        // Extract PTX from a fatbin-wrapped lifted image as well as raw PTX.
        let ptx = b".version 6.5\n.target sm_61\n.address_size 64\n.visible .entry f() { ret; }\n";
        let fat_ptx = build_test_fatbin(&[(fatbin::KIND_PTX, 61, ptx)]);
        assert_eq!(extract_lifted_ptx(&fat_ptx, 61).as_deref(), Some(ptx.as_slice()));
        let mut raw_z = ptx.to_vec();
        raw_z.push(0);
        assert_eq!(extract_lifted_ptx(&raw_z, 61).as_deref(), Some(ptx.as_slice()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
