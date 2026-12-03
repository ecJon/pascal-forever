//! Per-kernel hybrid routing on `sm_61`: primary SASS-translated image (`M_sass`) plus on-demand
//! lifted PTX fallback (`M_lift`) for kernels `vf-sass` could not translate.
//!
//! Shape B invariants:
//! - The handle returned to the program (`owner`: `CUmodule` or `CUlibrary`) IS the real driver
//!   handle of `M_sass`. SASS-taken kernels, module globals, textures, surfaces, and `fit` retries
//!   operate on `owner` directly with zero JIT overhead.
//! - Kernels in `lifted` are disjoint from `sass_kernels` and never execute `M_sass`'s stub body:
//!   - Lookups (`cuLibraryGetKernel`, `cuModuleGetFunction`, including derived modules from
//!     `cuLibraryGetModule`) route lifted kernel names to `M_lift` (per-kernel lazy sub-module
//!     when `VF_LAZY=1`, or materialized fallback unit with `REFUSAL_ROUNDS` retry).
//!   - Enumerations (`cuLibraryEnumerateKernels`, `cuModuleEnumerateFunctions`) replace `M_sass`'s
//!     stub handles with live `M_lift` handles (or drop them if the driver JIT refuses them).
//!   - `guard` / `kernels::verdict` refuses any direct `M_sass` handle whose name is routed to
//!     `M_lift` (`is_sass_stub`), closing private export-table leaks.
//! - Data coherence: `vf-lift` copies `.nv.constant3` into private `c3_k*` mirrors; mutual
//!   exclusion between host global lookups (`name_global`) and lifted `const3` readers prevents
//!   silent divergence after host writes.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Condvar, LazyLock, Mutex, RwLock};

use vf_adapt::{FallbackUnit, Refused};
use vf_ptx::deps::ModuleInfo;

use crate::{REALS, idx, log};

type CUresult = c_int;
const CUDA_SUCCESS: CUresult = 0;
const CUDA_ERROR_INVALID_PTX: CUresult = 218;
const CUDA_ERROR_NOT_FOUND: CUresult = 500;
const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;

const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

const KEPT_KERNELS: usize = 4096;

/// Which machine-code adaptation route served a kernel on `sm_61`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Sass,
    Lifted,
}

/// Hybrid fallback payload attached to `images::Replacement` for `Outcome::Hybrid` (or
/// `Outcome::Translated` when `VF_SASS_LIMIT` / `VF_VERIFY_SASS` needs on-demand single-kernel
/// lifting of SASS-eligible kernels).
#[derive(Clone, Debug)]
pub struct HybridPlan {
    pub from_sm: u32,
    pub sass_kernels: HashSet<String>,
    /// True when the primary image came from `Outcome::Translated` (every non-refused kernel in the
    /// image is SASS-eligible without enumerating them upfront).
    pub all_non_refused_sass: bool,
    pub fallback: Vec<FallbackUnit>,
    /// Original cubin/fatbin bytes kept when `VF_SASS_LIMIT` or `VF_VERIFY_SASS` may lift
    /// SASS-eligible kernels on demand.
    pub original_image: Option<Arc<Vec<u8>>>,
}

/// Compilation state of one lifted kernel within a `HybridOwner`.
#[derive(Clone, Debug)]
enum LiftedState {
    Pending,
    Compiling,
    /// Compiled as an independent per-kernel sub-module (`CUlibrary` or `CUmodule`).
    Compiled {
        sub_handle: usize,
        /// For libraries: `CUkernel`; for modules: `CUfunction`.
        kernel_handle: usize,
    },
    /// Served from the unit's materialized whole fallback module/library.
    Materialized,
    /// Failed to compile or refused by driver JIT / const3 coherence.
    Failed(CUresult),
}

struct LiftedEntry {
    unit_idx: usize,
    sass_reason: String,
    reads_const3: bool,
    state: LiftedState,
}

struct UnitState {
    ptx: Vec<u8>,
    info: Option<ModuleInfo>,
    materialized: Option<usize>,
    materializing: bool,
    materialized_failed: Option<CUresult>,
}

struct HybridOwner {
    id: u64,
    is_library: bool,
    from_sm: u32,
    /// For `CUmodule` loads, the context active when `owner` was loaded.
    owner_ctx: Option<usize>,
    sass_kernels: HashSet<String>,
    all_non_refused_sass: bool,
    original_image: Option<Arc<Vec<u8>>>,
    units: Vec<UnitState>,
    lifted: HashMap<String, LiftedEntry>,
    jit_options: Vec<c_int>,
    jit_values: Vec<usize>,
    library_options: Vec<c_int>,
    library_values: Vec<usize>,
    cache_key: Option<crate::cache::CacheKey>,
    capture_source: Option<crate::capture::CaptureSource>,
    /// Lifted `const3` readers that have been compiled/loaded into `M_lift`.
    const3_loaded: HashSet<String>,
    /// Whether the program has asked for a global symbol by name on `owner`.
    global_named: bool,
}

#[derive(Clone, Copy, Debug)]
struct LiftedHandleMeta {
    owner: usize,
    sub_handle: usize,
    from_sm: u32,
    is_library: bool,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_COUNT: AtomicUsize = AtomicUsize::new(0);

static HYBRIDS: LazyLock<(Mutex<HashMap<usize, HybridOwner>>, Condvar)> =
    LazyLock::new(|| (Mutex::new(HashMap::new()), Condvar::new()));

/// Maps every `CUkernel` or `CUfunction` returned from `M_lift` to its hybrid metadata.
static LIFTED_HANDLES: LazyLock<Mutex<HashMap<usize, LiftedHandleMeta>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Maps every fallback sub-library/sub-module/materialized handle (and derived fallback `CUmodule`)
/// to its primary `owner` handle.
static FALLBACK_OWNERS: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Maps a library's derived `M_sass` `CUmodule` (from `cuLibraryGetModule`) to its hybrid `CUlibrary`.
static DERIVED_MODULES: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

// ---- per-run sm_61 route accounting ------------------------------------------------------------------

#[derive(Default)]
struct RouteAccounting {
    sass_given: HashSet<String>,
    sass_extra: usize,
    lift_given: HashSet<String>,
    lift_extra: usize,
    refused_asked: HashSet<String>,
    refused_extra: usize,
    announced: HashSet<String>,
    announced_beyond: bool,
}

static ACCOUNTING: LazyLock<Mutex<RouteAccounting>> = LazyLock::new(|| Mutex::new(RouteAccounting::default()));
static HANDLE_ROUTES: LazyLock<RwLock<HashMap<usize, Route>>> = LazyLock::new(|| RwLock::new(HashMap::new()));
static HANDLE_ROUTE_COUNT: AtomicUsize = AtomicUsize::new(0);
static SASS_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static LIFT_LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// Fast lock-free check used by `kernels::refusing()` so `guard` stays active while any hybrid
/// module is loaded (even when doubly-refused and `trap_only` lists are empty).
#[inline]
pub fn has_active() -> bool {
    ACTIVE_COUNT.load(SeqCst) != 0
}

fn sync_active_count(map: &HashMap<usize, HybridOwner>) {
    ACTIVE_COUNT.store(map.len(), SeqCst);
}

fn same_owner(map: &mut HashMap<usize, HybridOwner>, owner: usize, id: u64) -> Option<&mut HybridOwner> {
    map.get_mut(&owner).filter(|state| state.id == id)
}

/// Register a loaded primary SASS image `owner` with its lifted fallback units.
#[allow(clippy::too_many_arguments)]
pub fn register(
    owner: usize,
    is_library: bool,
    plan: HybridPlan,
    jit_options: Vec<c_int>,
    jit_values: Vec<usize>,
    library_options: Vec<c_int>,
    library_values: Vec<usize>,
    cache_key: Option<crate::cache::CacheKey>,
    capture_source: Option<crate::capture::CaptureSource>,
) {
    let id = NEXT_ID.fetch_add(1, Relaxed);
    let owner_ctx = (!is_library).then(crate::contexts::current_context).flatten();
    let mut units = Vec::with_capacity(plan.fallback.len());
    let mut lifted = HashMap::new();
    for (unit_idx, fb) in plan.fallback.into_iter().enumerate() {
        let const3_set: HashSet<&str> = fb.const3_readers.iter().map(String::as_str).collect();
        let reason_map: HashMap<String, String> = fb.sass_reasons.into_iter().collect();
        for name in fb.kernels {
            let reads_const3 = const3_set.contains(name.as_str());
            let sass_reason = reason_map
                .get(&name)
                .cloned()
                .unwrap_or_else(|| "not translated".to_string());
            lifted.insert(
                name,
                LiftedEntry {
                    unit_idx,
                    sass_reason,
                    reads_const3,
                    state: LiftedState::Pending,
                },
            );
        }
        units.push(UnitState {
            ptx: fb.ptx,
            info: None,
            materialized: None,
            materializing: false,
            materialized_failed: None,
        });
    }
    let state = HybridOwner {
        id,
        is_library,
        from_sm: plan.from_sm,
        owner_ctx,
        sass_kernels: plan.sass_kernels,
        all_non_refused_sass: plan.all_non_refused_sass,
        original_image: plan.original_image,
        units,
        lifted,
        jit_options,
        jit_values,
        library_options,
        library_values,
        cache_key,
        capture_source,
        const3_loaded: HashSet::new(),
        global_named: false,
    };
    let (mutex, condvar) = &*HYBRIDS;
    let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
    map.insert(owner, state);
    sync_active_count(&map);
    condvar.notify_all();
    drop(map);
    crate::kernels::new_generation();
}

/// Whether `handle` (a module, library, or derived module of a library) is managed as a hybrid.
pub fn is_hybrid(handle: usize) -> bool {
    let owner = module_owner(handle).unwrap_or(handle);
    if !has_active() {
        return false;
    }
    HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&owner)
}

/// Associate a library's derived `CUmodule` (from `cuLibraryGetModule`) with its hybrid `CUlibrary`.
pub fn share_module(module: usize, library: usize) {
    if module == 0 || module == library || !has_active() {
        return;
    }
    let is_lib = HYBRIDS
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&library)
        .is_some_and(|s| s.is_library);
    if is_lib {
        DERIVED_MODULES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(module, library);
    }
}

/// Drop any stale derived-module mapping when a module address is created or retired.
pub fn forget_module(module: usize) {
    if module == 0 {
        return;
    }
    DERIVED_MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&module);
}

/// If `module` is a derived `M_sass` module of a hybrid library, return that library handle.
pub fn module_owner(module: usize) -> Option<usize> {
    DERIVED_MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&module)
        .copied()
}

/// If `kernel` is a `CUkernel` obtained from a hybrid library's lifted fallback, return the primary
/// `CUlibrary` handle (`owner`) for `cuKernelGetLibrary` and `kernels::owner_of`.
pub fn library_of(kernel: usize) -> Option<usize> {
    LIFTED_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&kernel)
        .filter(|m| m.is_library)
        .map(|m| m.owner)
}

/// If `sub_or_mod` is an internal fallback `CUlibrary`/`CUmodule`, return its primary `owner`.
pub fn fallback_owner(sub_or_mod: usize) -> Option<usize> {
    FALLBACK_OWNERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&sub_or_mod)
        .copied()
}

/// Whether `handle` (`CUkernel` or `CUfunction`) was served by a hybrid lifted fallback.
pub fn is_lifted_handle(handle: usize) -> bool {
    LIFTED_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&handle)
}

/// For `kernels::retargeted_from`: returns `Some(from_sm)` for lifted handles of a hybrid module
/// (whose driver `PTX_VERSION` is 61 and must report `from_sm`), and `None` for SASS handles
/// (whose ELF cubin already reports `from_sm`).
pub fn lifted_from_sm(handle: usize) -> Option<u32> {
    let from = LIFTED_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .map(|m| m.from_sm)?;
    (from > crate::config().policy.device_sm).then_some(from)
}

/// Record a `CUfunction` resolved from a lifted `CUkernel` via `cuKernelGetFunction`, plus its
/// backing `CUmodule` (if known), so attributes, fault reports, guard checks, and launch counts
/// see it as lifted.
pub fn register_lifted_function(function: usize, kernel: usize, module: Option<usize>) {
    if function == 0 {
        return;
    }
    let meta = {
        let mut handles = LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(kmeta) = handles.get(&kernel).copied() else {
            return;
        };
        handles.insert(
            function,
            LiftedHandleMeta {
                owner: kmeta.owner,
                sub_handle: kmeta.sub_handle,
                from_sm: kmeta.from_sm,
                is_library: false,
            },
        );
        kmeta
    };
    if let Some(m) = module.filter(|&m| m != 0) {
        FALLBACK_OWNERS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(m, meta.owner);
    }
    record_handle_route(function, Route::Lifted);
}

/// If `handle` (module, library, or derived module) is hybrid and routes `name` to the lifted
/// fallback, returns `Some((owner, from_sm, sass_reason))`.
pub fn route_of_lifted(handle: usize, name: &str) -> Option<(usize, u32, String)> {
    if !has_active() {
        return None;
    }
    let owner = module_owner(handle).unwrap_or(handle);
    let map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
    let state = map.get(&owner)?;
    let entry = state.lifted.get(name)?;
    Some((owner, state.from_sm, entry.sass_reason.clone()))
}

/// All kernel names routed to `M_lift` for `handle` (sorted for deterministic enumeration).
pub fn lifted_names(handle: usize) -> Vec<String> {
    if !has_active() {
        return Vec::new();
    }
    let owner = module_owner(handle).unwrap_or(handle);
    let map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = map.get(&owner) else {
        return Vec::new();
    };
    let mut names: Vec<String> = state.lifted.keys().cloned().collect();
    names.sort_unstable();
    names
}

/// If `handle` is hybrid and routes `name` to the primary SASS image, returns `Some(from_sm)`.
pub fn route_of_sass(handle: usize, name: &str) -> Option<u32> {
    if !has_active() {
        return None;
    }
    let owner = module_owner(handle).unwrap_or(handle);
    let map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
    let state = map.get(&owner)?;
    if state.lifted.contains_key(name) {
        return None;
    }
    (state.all_non_refused_sass || state.sass_kernels.contains(name)).then_some(state.from_sm)
}

/// Deterministic per-process ordinal tracker for `VF_SASS_LIMIT=N`.
///
/// Assigns 1-based ordinals (`#1`, `#2`, ...) to SASS-eligible kernels in lookup order, memoised
/// by `(owner_id, kernel_name)` so repeat lookups of the same kernel keep the same ordinal and
/// route. Ordinals `1..=N` stay on SASS; ordinals `> N` are redirected to the `vf-lift` fallback.
#[derive(Default)]
pub(crate) struct SassLimitTracker {
    next_ordinal: usize,
    assigned: HashMap<(u64, String), (usize, Route)>,
}

impl SassLimitTracker {
    fn assign_or_get(&mut self, owner_id: u64, name: &str, limit: usize) -> (usize, bool, Route) {
        let key = (owner_id, name.to_string());
        if let Some(&(ord, route)) = self.assigned.get(&key) {
            return (ord, false, route);
        }
        self.next_ordinal += 1;
        let ord = self.next_ordinal;
        let route = if ord <= limit { Route::Sass } else { Route::Lifted };
        self.assigned.insert(key, (ord, route));
        (ord, true, route)
    }

    fn override_route(&mut self, owner_id: u64, name: &str, route: Route) {
        if let Some(entry) = self.assigned.get_mut(&(owner_id, name.to_string())) {
            entry.1 = route;
        }
    }
}

static SASS_LIMIT_TRACKER: LazyLock<Mutex<SassLimitTracker>> =
    LazyLock::new(|| Mutex::new(SassLimitTracker::default()));

/// Check whether `VF_SASS_LIMIT` redirects a SASS-eligible kernel `(handle, name)` to the lifted
/// PTX fallback. Returns `true` if `name` is now registered in `state.lifted` and must be resolved
/// through `M_lift`, `false` if it should remain on `M_sass`.
pub fn redirect_by_sass_limit(handle: usize, name: &str) -> bool {
    let Some(limit) = crate::config().sass_limit else {
        return false;
    };
    redirect_with_limit(handle, name, limit, &SASS_LIMIT_TRACKER)
}

pub(crate) fn redirect_with_limit(handle: usize, name: &str, limit: usize, tracker: &Mutex<SassLimitTracker>) -> bool {
    if !has_active() {
        return false;
    }
    let owner = module_owner(handle).unwrap_or(handle);
    let (owner_id, from_sm, orig_opt) = {
        let map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = map.get(&owner) else {
            return false;
        };
        if state.lifted.contains_key(name) {
            return true;
        }
        if !state.all_non_refused_sass && !state.sass_kernels.contains(name) {
            return false;
        }
        (state.id, state.from_sm, state.original_image.clone())
    };

    let (ord, is_new, planned_route) = {
        let mut tr = tracker.lock().unwrap_or_else(|e| e.into_inner());
        tr.assign_or_get(owner_id, name, limit)
    };

    if planned_route == Route::Sass {
        if is_new {
            log::info(format_args!("VF_SASS_LIMIT: #{ord} {name} -> sass (limit {limit})"));
        }
        return false;
    }

    // Already redirected by another thread? Re-check before lifting.
    {
        let map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&owner)
            .is_some_and(|s| s.id == owner_id && s.lifted.contains_key(name))
        {
            return true;
        }
    }

    let Some(orig) = orig_opt else {
        tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .override_route(owner_id, name, Route::Sass);
        log::warn(format_args!(
            "VF_SASS_LIMIT: #{ord} {name} exceeds limit {limit} but original image was not retained; keeping sass"
        ));
        return false;
    };

    // Lift just this single kernel outside the HYBRIDS lock.
    let lift_policy = vf_adapt::Policy {
        device_sm: 61,
        ..crate::images::policy()
    };
    let lifted = match lift_policy.lift_one_kernel(&orig, from_sm, name) {
        Ok(l) => l,
        Err(why) => {
            tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .override_route(owner_id, name, Route::Sass);
            log::warn(format_args!(
                "VF_SASS_LIMIT: #{ord} {name} exceeds limit {limit} but cannot fall back to lift ({why}); keeping sass"
            ));
            return false;
        }
    };
    if lifted.uses_device_global {
        tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .override_route(owner_id, name, Route::Sass);
        log::warn(format_args!(
            "VF_SASS_LIMIT: #{ord} {name} exceeds limit {limit} but references a module device global; keeping sass"
        ));
        return false;
    }

    let (mutex, condvar) = &*HYBRIDS;
    let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = same_owner(&mut map, owner, owner_id) else {
        return false;
    };
    if !state.lifted.contains_key(name) {
        let unit_idx = state.units.len();
        state.units.push(UnitState {
            ptx: lifted.ptx,
            info: None,
            materialized: None,
            materializing: false,
            materialized_failed: None,
        });
        state.sass_kernels.remove(name);
        state.lifted.insert(
            name.to_string(),
            LiftedEntry {
                unit_idx,
                sass_reason: format!("VF_SASS_LIMIT={limit} (#{ord})"),
                reads_const3: lifted.uses_const3,
                state: LiftedState::Pending,
            },
        );
        condvar.notify_all();
    }
    drop(map);
    crate::kernels::new_generation();
    if is_new {
        log::info(format_args!(
            "VF_SASS_LIMIT: #{ord} {name} -> lift (exceeds limit {limit})"
        ));
    }
    true
}

/// Check for `kernels::verdict` (`guard`): returns `Some((owner, is_library))` when `handle` is a
/// direct handle to `M_sass`'s stub for a kernel routed to `M_lift` (i.e., `handle` was NOT handed
/// out from `M_lift`, its raw owner is NOT a fallback sub-module, and `owner` is a hybrid whose
/// `lifted` map contains `name`).
pub fn is_sass_stub(raw_owner: usize, handle: usize, name: &str) -> Option<(usize, bool)> {
    if !has_active() {
        return None;
    }
    if is_lifted_handle(handle) || fallback_owner(raw_owner).is_some() {
        return None;
    }
    let owner = module_owner(raw_owner).unwrap_or(raw_owner);
    let map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
    let state = map.get(&owner)?;
    state.lifted.contains_key(name).then_some((owner, state.is_library))
}

/// Route description for fault reports (`images::origin_text`).
pub fn route_description(owner: usize, kernel: usize, name: &str) -> Option<String> {
    if let Some(meta) = LIFTED_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&kernel)
        .copied()
    {
        return Some(format!(
            "lifted fallback to PTX (sm_{} -> PTX -> sm_{})",
            meta.from_sm,
            crate::config().policy.device_sm
        ));
    }
    if !has_active() {
        return None;
    }
    let primary = module_owner(owner).unwrap_or(owner);
    let map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
    let state = map.get(&primary)?;
    let dev = crate::config().policy.device_sm;
    if state.lifted.contains_key(name) {
        Some(format!(
            "lifted fallback to PTX (sm_{} -> PTX -> sm_{dev})",
            state.from_sm
        ))
    } else if state.all_non_refused_sass || state.sass_kernels.contains(name) {
        Some(format!("SASS word translation (sm_{} -> sm_{dev})", state.from_sm))
    } else {
        None
    }
}

/// Enforce `.nv.constant3` coherence when the program asks for a global symbol by name
/// (`cuModuleGetGlobal`, `cuModuleGetGlobal_v2`, `cuLibraryGetGlobal`) on `handle`.
///
/// Returns `true` if the lookup may proceed; `false` if a lifted `const3` reader is already loaded
/// in `M_lift` (its private `c3_k*` copy would diverge if the host writes `.nv.constant3`).
pub fn name_global(handle: usize, global_name: &str) -> bool {
    if !has_active() {
        return true;
    }
    let owner = module_owner(handle).unwrap_or(handle);
    let mut map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = map.get_mut(&owner) else {
        return true;
    };
    if !state.const3_loaded.is_empty() {
        drop(map);
        warn_const3_global_once(global_name);
        return false;
    }
    state.global_named = true;
    true
}

/// Whether the program has previously named a global symbol on `handle` (used by `verify` to
/// enforce `.nv.constant3` coherence when checking a SASS kernel against a lifted twin).
pub fn global_was_named(handle: usize) -> bool {
    if !has_active() {
        return false;
    }
    let owner = module_owner(handle).unwrap_or(handle);
    HYBRIDS
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&owner)
        .is_some_and(|s| s.global_named)
}

fn warn_const3_global_once(name: &str) {
    static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    if !SAID
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .insert(name.to_string())
    {
        return;
    }
    log::warn(format_args!(
        "the variable {name} is not given to the program (error {CUDA_ERROR_NOT_SUPPORTED}): lifted fallback kernels \
         of this hybrid module hold private copies of constant bank 3, and a host write to {name} would not reach them \
         (use VF_TRANSLATE=sass or VF_TRANSLATE=lift to keep a single backing image)"
    ));
}

/// Record a refusal when a lifted `const3` reader is requested after the host named a global on
/// `owner` (prevents silent divergence between `.nv.constant3` in `M_sass` and `c3_k*` in `M_lift`).
fn refuse_const3_after_global(owner: usize, from_sm: u32, name: &str, sass_reason: &str, is_library: bool) {
    crate::kernels::describe(
        owner,
        None,
        vec![Refused {
            kernel: name.to_string(),
            function: name.to_string(),
            reason: format!(
                "its machine code for sm_{from_sm} is not translated ({sass_reason}), and the program accessed \
                 module data by name while the lifted fallback holds a separate copy of constant bank 3"
            ),
        }],
        Vec::new(),
        is_library,
    );
    let _ = crate::kernels::refused(owner, name);
}

/// Format a combined refusal reason when a SASS-refused kernel is also refused by the driver JIT
/// after lifting to PTX.
pub(crate) fn combine_jit_refusal(from_sm: u32, sass_reason: &str, jit_reason: &str) -> String {
    format!(
        "its machine code for sm_{from_sm} is not translated ({sass_reason}), and the driver refused its lifted PTX \
         ({jit_reason})"
    )
}

// ---- fallback lookup & compilation (library and module) ---------------------------------------------

fn real_lib_get_kernel() -> unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuLibraryGetKernel].load(Relaxed)) }
}

fn real_lib_unload() -> unsafe extern "C" fn(*mut c_void) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuLibraryUnload].load(Relaxed)) }
}

fn real_mod_get_function() -> unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuModuleGetFunction].load(Relaxed)) }
}

fn real_mod_unload() -> unsafe extern "C" fn(*mut c_void) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuModuleUnload].load(Relaxed)) }
}

fn real_kernel_get_function() -> unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuKernelGetFunction].load(Relaxed)) }
}

fn real_func_get_module() -> unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuFuncGetModule].load(Relaxed)) }
}

/// RAII guard that switches to `target_ctx` if it differs from the current thread's context,
/// restoring the previous context on drop.
struct ContextGuard {
    pushed: bool,
}

impl ContextGuard {
    unsafe fn enter(target_ctx: Option<usize>) -> Self {
        let Some(target) = target_ctx.filter(|&c| c != 0) else {
            return Self { pushed: false };
        };
        if crate::contexts::current_context() == Some(target) {
            return Self { pushed: false };
        }
        let push_addr = REALS[idx::cuCtxPushCurrent_v2].load(Relaxed);
        if push_addr == 0 {
            return Self { pushed: false };
        }
        let push: unsafe extern "C" fn(*mut c_void) -> CUresult = unsafe { std::mem::transmute(push_addr) };
        let rc = unsafe { push(target as *mut c_void) };
        Self {
            pushed: rc == CUDA_SUCCESS,
        }
    }
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        if !self.pushed {
            return;
        }
        let pop_addr = REALS[idx::cuCtxPopCurrent_v2].load(Relaxed);
        if pop_addr == 0 {
            return;
        }
        let pop: unsafe extern "C" fn(*mut *mut c_void) -> CUresult = unsafe { std::mem::transmute(pop_addr) };
        let mut ignored = std::ptr::null_mut();
        unsafe {
            let _ = pop(&mut ignored);
        }
    }
}

/// Load a NUL-terminated PTX image via `cuModuleLoadDataEx` with `REFUSAL_ROUNDS` retry on 218.
unsafe fn load_module_ptx(mut ptx_z: Vec<u8>) -> Result<(usize, Vec<u8>, Vec<Refused>), CUresult> {
    let policy = &crate::config().policy;
    let load_ex: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult = unsafe { std::mem::transmute(REALS[idx::cuModuleLoadDataEx].load(Relaxed)) };
    let mut refused = Vec::new();
    let mut attempt = 1;
    loop {
        let mut error_log = vec![0u8; crate::images::ERROR_LOG_SIZE];
        let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut vals = [error_log.as_mut_ptr() as *mut c_void, error_log.len() as *mut c_void];
        let mut handle = std::ptr::null_mut();
        let rc = unsafe {
            load_ex(
                &mut handle,
                ptx_z.as_ptr().cast(),
                opts.len() as c_uint,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        let len = error_log.iter().position(|&b| b == 0).unwrap_or(error_log.len());
        let log_str = String::from_utf8_lossy(&error_log[..len]).into_owned();
        let retry = if attempt <= crate::images::REFUSAL_ROUNDS {
            policy.without_refused(&ptx_z, &log_str)
        } else {
            None
        };
        let Some(retry) = retry else {
            if rc != CUDA_SUCCESS {
                log::warn(format_args!(
                    "hybrid: the driver refused the lifted fallback module (error {rc}): {}",
                    crate::lazy::first_messages(&log_str)
                ));
                return Err(rc);
            }
            return Ok((handle as usize, ptx_z, refused));
        };
        if rc == CUDA_SUCCESS && !handle.is_null() {
            unsafe { real_mod_unload()(handle) };
        }
        refused.extend(retry.kernels);
        ptx_z = retry.image;
        attempt += 1;
    }
}

/// Record driver JIT refusals from a materialized fallback unit into `kernels::describe(owner, ...)`
/// combining each kernel's original SASS refusal reason with the driver's JIT refusal reason.
fn record_jit_refusals(owner: usize, from_sm: u32, is_library: bool, state: &HybridOwner, jit_refused: Vec<Refused>) {
    if jit_refused.is_empty() {
        return;
    }
    let combined: Vec<Refused> = jit_refused
        .into_iter()
        .map(|r| {
            let sass = state
                .lifted
                .get(&r.kernel)
                .map(|e| e.sass_reason.as_str())
                .unwrap_or("not translated");
            Refused {
                kernel: r.kernel,
                function: r.function,
                reason: combine_jit_refusal(from_sm, sass, &r.reason),
            }
        })
        .collect();
    crate::kernels::describe(owner, None, combined, Vec::new(), is_library);
}

/// Ensure `unit_idx` of hybrid library `owner` is materialized as a whole `CUlibrary`.
unsafe fn materialize_library_unit(owner: usize, unit_idx: usize) -> Result<usize, CUresult> {
    let (mutex, condvar) = &*HYBRIDS;
    let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let (id, from_sm, ptx, jit_opts, jit_vals, lib_opts, lib_vals, capture_source) = loop {
        let Some(state) = map.get_mut(&owner) else {
            return Err(CUDA_ERROR_NOT_FOUND);
        };
        let Some(unit) = state.units.get_mut(unit_idx) else {
            return Err(CUDA_ERROR_NOT_FOUND);
        };
        if let Some(handle) = unit.materialized {
            return Ok(handle);
        }
        if let Some(err) = unit.materialized_failed {
            return Err(err);
        }
        if unit.materializing {
            map = condvar.wait(map).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        unit.materializing = true;
        let mut ptx_z = unit.ptx.clone();
        if !ptx_z.ends_with(&[0]) {
            ptx_z.push(0);
        }
        break (
            state.id,
            state.from_sm,
            ptx_z,
            state.jit_options.clone(),
            state.jit_values.clone(),
            state.library_options.clone(),
            state.library_values.clone(),
            state.capture_source.clone(),
        );
    };
    drop(map);

    let loaded = unsafe { crate::lazy::load_whole(ptx, &jit_opts, &jit_vals, &lib_opts, &lib_vals) };
    if let (Ok((_, data, _)), Some(src)) = (&loaded, &capture_source) {
        crate::capture::on_lazy_materialized(src, data);
    }

    let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let result = match (loaded, same_owner(&mut map, owner, id)) {
        (Ok((handle, _data, jit_refused)), Some(state)) => {
            record_jit_refusals(owner, from_sm, true, state, jit_refused);
            state.units[unit_idx].materializing = false;
            state.units[unit_idx].materialized = Some(handle);
            FALLBACK_OWNERS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(handle, owner);
            Ok(handle)
        }
        (Err(rc), Some(state)) => {
            state.units[unit_idx].materializing = false;
            state.units[unit_idx].materialized_failed = Some(rc);
            Err(rc)
        }
        (Ok((handle, _, _)), None) => {
            drop(map);
            unsafe { real_lib_unload()(handle as *mut c_void) };
            condvar.notify_all();
            return Err(CUDA_ERROR_NOT_FOUND);
        }
        (Err(rc), None) => Err(rc),
    };
    condvar.notify_all();
    result
}

/// Ensure `unit_idx` of eager hybrid `CUmodule` `owner` is materialized as a whole `CUmodule`.
unsafe fn materialize_module_unit(owner: usize, unit_idx: usize) -> Result<usize, CUresult> {
    let (mutex, condvar) = &*HYBRIDS;
    let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let (id, from_sm, owner_ctx, ptx, capture_source) = loop {
        let Some(state) = map.get_mut(&owner) else {
            return Err(CUDA_ERROR_NOT_FOUND);
        };
        let Some(unit) = state.units.get_mut(unit_idx) else {
            return Err(CUDA_ERROR_NOT_FOUND);
        };
        if let Some(handle) = unit.materialized {
            return Ok(handle);
        }
        if let Some(err) = unit.materialized_failed {
            return Err(err);
        }
        if unit.materializing {
            map = condvar.wait(map).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        unit.materializing = true;
        let mut ptx_z = unit.ptx.clone();
        if !ptx_z.ends_with(&[0]) {
            ptx_z.push(0);
        }
        break (
            state.id,
            state.from_sm,
            state.owner_ctx,
            ptx_z,
            state.capture_source.clone(),
        );
    };
    drop(map);

    let loaded = {
        let _ctx = unsafe { ContextGuard::enter(owner_ctx) };
        unsafe { load_module_ptx(ptx) }
    };
    if let (Ok((_, data, _)), Some(src)) = (&loaded, &capture_source) {
        crate::capture::on_lazy_materialized(src, data);
    }

    let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let result = match (loaded, same_owner(&mut map, owner, id)) {
        (Ok((handle, _data, jit_refused)), Some(state)) => {
            record_jit_refusals(owner, from_sm, false, state, jit_refused);
            state.units[unit_idx].materializing = false;
            state.units[unit_idx].materialized = Some(handle);
            FALLBACK_OWNERS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(handle, owner);
            Ok(handle)
        }
        (Err(rc), Some(state)) => {
            state.units[unit_idx].materializing = false;
            state.units[unit_idx].materialized_failed = Some(rc);
            Err(rc)
        }
        (Ok((handle, _, _)), None) => {
            drop(map);
            let _ctx = unsafe { ContextGuard::enter(owner_ctx) };
            unsafe { real_mod_unload()(handle as *mut c_void) };
            condvar.notify_all();
            return Err(CUDA_ERROR_NOT_FOUND);
        }
        (Err(rc), None) => Err(rc),
    };
    condvar.notify_all();
    result
}

/// Extract single-kernel sub-module PTX for `name` from `unit_idx` (checking proxy cache first,
/// analysing `ModuleInfo` lazily on first demand).
fn extract_unit_submodule(owner: usize, id: u64, unit_idx: usize, name: &str) -> Option<Vec<u8>> {
    let (cache_key, need_info, unit_ptx) = {
        let map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
        let state = map.get(&owner).filter(|s| s.id == id)?;
        let unit = state.units.get(unit_idx)?;
        if let Some(ref info) = unit.info {
            return info.is_entry_independent(name).then(|| info.extract(name)).flatten();
        }
        (state.cache_key, true, unit.ptx.clone())
    };
    if let Some(ref ck) = cache_key
        && let Some(cached) = crate::cache::load_submodule(ck, name)
    {
        return Some(cached);
    }
    if !need_info {
        return None;
    }
    let info = ModuleInfo::analyse(&unit_ptx);
    let extracted = info.is_entry_independent(name).then(|| info.extract(name)).flatten();
    let mut map = HYBRIDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(state) = same_owner(&mut map, owner, id)
        && state.units[unit_idx].info.is_none()
    {
        state.units[unit_idx].info = Some(info);
    }
    extracted
}

/// Look up a lifted fallback kernel `name` on hybrid `CUlibrary` `owner`.
///
/// # Safety
/// `c_name` must be a valid NUL-terminated string matching `name`; `kernel_out` must be writable
/// or null.
pub unsafe fn get_library_kernel(
    owner: usize,
    name: &str,
    c_name: *const c_char,
    kernel_out: *mut *mut c_void,
) -> CUresult {
    let (mutex, condvar) = &*HYBRIDS;
    let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());

    let (id, from_sm, unit_idx, reads_const3, jit_opts, jit_vals, lib_opts, lib_vals, cache_key, capture_source) = loop {
        let Some(state) = map.get_mut(&owner) else {
            return CUDA_ERROR_NOT_FOUND;
        };
        let id = state.id;
        let from_sm = state.from_sm;
        let global_named = state.global_named;
        let capture_source = state.capture_source.clone();
        let Some(entry) = state.lifted.get_mut(name) else {
            return CUDA_ERROR_NOT_FOUND;
        };
        if entry.reads_const3 && global_named {
            let sass = entry.sass_reason.clone();
            drop(map);
            crate::kernels::describe(
                owner,
                None,
                vec![Refused {
                    kernel: name.to_string(),
                    function: name.to_string(),
                    reason: format!(
                        "its machine code for sm_{from_sm} is not translated ({sass}), and the program accessed \
                         module data by name while the lifted fallback holds a separate copy of constant bank 3"
                    ),
                }],
                Vec::new(),
                true,
            );
            let _ = crate::kernels::refused(owner, name);
            if !kernel_out.is_null() {
                unsafe { *kernel_out = std::ptr::null_mut() };
            }
            return CUDA_ERROR_INVALID_PTX;
        }
        match entry.state {
            LiftedState::Compiled { kernel_handle, .. } => {
                drop(map);
                if let Some(ref src) = capture_source {
                    crate::capture::on_lazy_kernel_hit(src, name);
                }
                if !kernel_out.is_null() {
                    unsafe { *kernel_out = kernel_handle as *mut c_void };
                }
                return CUDA_SUCCESS;
            }
            LiftedState::Materialized => {
                let unit_idx = entry.unit_idx;
                let mat = state.units[unit_idx].materialized;
                drop(map);
                if let Some(mat_handle) = mat {
                    let mut kh = std::ptr::null_mut();
                    let rc = unsafe { real_lib_get_kernel()(&mut kh, mat_handle as *mut c_void, c_name) };
                    if rc == CUDA_SUCCESS && !kh.is_null() {
                        LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner()).insert(
                            kh as usize,
                            LiftedHandleMeta {
                                owner,
                                sub_handle: mat_handle,
                                from_sm,
                                is_library: true,
                            },
                        );
                        if !kernel_out.is_null() {
                            unsafe { *kernel_out = kh };
                        }
                    }
                    return rc;
                }
                return CUDA_ERROR_NOT_FOUND;
            }
            LiftedState::Failed(rc) => return rc,
            LiftedState::Compiling => {
                map = condvar.wait(map).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            LiftedState::Pending => {
                let unit_idx = entry.unit_idx;
                let reads_const3 = entry.reads_const3;
                entry.state = LiftedState::Compiling;
                break (
                    id,
                    from_sm,
                    unit_idx,
                    reads_const3,
                    state.jit_options.clone(),
                    state.jit_values.clone(),
                    state.library_options.clone(),
                    state.library_values.clone(),
                    state.cache_key,
                    capture_source,
                );
            }
        }
    };
    drop(map);

    // Attempt per-kernel lazy compilation when VF_LAZY=1.
    if crate::lazy::enabled()
        && let Some(sub_ptx) = extract_unit_submodule(owner, id, unit_idx, name)
    {
        let mut sub_ptx_z = sub_ptx.clone();
        sub_ptx_z.push(0);
        let lr = unsafe {
            crate::lazy::load_through_driver(sub_ptx_z.as_ptr().cast(), &jit_opts, &jit_vals, &lib_opts, &lib_vals)
        };
        let compiled_ok = lr.code == CUDA_SUCCESS && vf_ptx::parse_error_lines(&lr.error_log).is_empty();
        if compiled_ok {
            let mut kh = std::ptr::null_mut();
            let krc = unsafe { real_lib_get_kernel()(&mut kh, lr.handle as *mut c_void, c_name) };
            if krc == CUDA_SUCCESS && !kh.is_null() {
                if let Some(ref ck) = cache_key {
                    crate::cache::save_submodule(ck, name, &sub_ptx);
                }
                if let Some(ref src) = capture_source {
                    crate::capture::on_lazy_kernel_compiled(src, name, &sub_ptx);
                }
                let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(state) = same_owner(&mut map, owner, id) {
                    if reads_const3 && state.global_named {
                        let sass = state
                            .lifted
                            .get(name)
                            .map(|e| e.sass_reason.clone())
                            .unwrap_or_default();
                        if let Some(entry) = state.lifted.get_mut(name) {
                            entry.state = LiftedState::Failed(CUDA_ERROR_INVALID_PTX);
                        }
                        condvar.notify_all();
                        drop(map);
                        unsafe { real_lib_unload()(lr.handle as *mut c_void) };
                        refuse_const3_after_global(owner, from_sm, name, &sass, true);
                        if !kernel_out.is_null() {
                            unsafe { *kernel_out = std::ptr::null_mut() };
                        }
                        return CUDA_ERROR_INVALID_PTX;
                    }
                    if let Some(entry) = state.lifted.get_mut(name) {
                        entry.state = LiftedState::Compiled {
                            sub_handle: lr.handle,
                            kernel_handle: kh as usize,
                        };
                    }
                    if reads_const3 {
                        state.const3_loaded.insert(name.to_string());
                    }
                    LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner()).insert(
                        kh as usize,
                        LiftedHandleMeta {
                            owner,
                            sub_handle: lr.handle,
                            from_sm,
                            is_library: true,
                        },
                    );
                    FALLBACK_OWNERS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(lr.handle, owner);
                    condvar.notify_all();
                    if !kernel_out.is_null() {
                        unsafe { *kernel_out = kh };
                    }
                    return CUDA_SUCCESS;
                }
                drop(map);
                unsafe { real_lib_unload()(lr.handle as *mut c_void) };
                condvar.notify_all();
                return CUDA_ERROR_NOT_FOUND;
            }
            unsafe { real_lib_unload()(lr.handle as *mut c_void) };
        } else if lr.code == CUDA_SUCCESS && lr.handle != 0 {
            unsafe { real_lib_unload()(lr.handle as *mut c_void) };
        }
    }

    // Fallback: materialize the unit whole (handles VF_LAZY=0, dependent entries, and JIT refusal rounds).
    match unsafe { materialize_library_unit(owner, unit_idx) } {
        Ok(mat_handle) => {
            if crate::kernels::refused(owner, name) {
                let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(state) = same_owner(&mut map, owner, id)
                    && let Some(entry) = state.lifted.get_mut(name)
                {
                    entry.state = LiftedState::Failed(CUDA_ERROR_INVALID_PTX);
                }
                condvar.notify_all();
                if !kernel_out.is_null() {
                    unsafe { *kernel_out = std::ptr::null_mut() };
                }
                return CUDA_ERROR_INVALID_PTX;
            }
            let mut kh = std::ptr::null_mut();
            let rc = unsafe { real_lib_get_kernel()(&mut kh, mat_handle as *mut c_void, c_name) };
            let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = same_owner(&mut map, owner, id) {
                if reads_const3 && state.global_named {
                    let sass = state
                        .lifted
                        .get(name)
                        .map(|e| e.sass_reason.clone())
                        .unwrap_or_default();
                    if let Some(entry) = state.lifted.get_mut(name) {
                        entry.state = LiftedState::Failed(CUDA_ERROR_INVALID_PTX);
                    }
                    condvar.notify_all();
                    drop(map);
                    refuse_const3_after_global(owner, from_sm, name, &sass, true);
                    if !kernel_out.is_null() {
                        unsafe { *kernel_out = std::ptr::null_mut() };
                    }
                    return CUDA_ERROR_INVALID_PTX;
                }
                if let Some(entry) = state.lifted.get_mut(name) {
                    entry.state = if rc == CUDA_SUCCESS && !kh.is_null() {
                        if reads_const3 {
                            state.const3_loaded.insert(name.to_string());
                        }
                        LiftedState::Materialized
                    } else {
                        LiftedState::Failed(rc)
                    };
                }
                if rc == CUDA_SUCCESS && !kh.is_null() {
                    LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner()).insert(
                        kh as usize,
                        LiftedHandleMeta {
                            owner,
                            sub_handle: mat_handle,
                            from_sm,
                            is_library: true,
                        },
                    );
                }
            }
            condvar.notify_all();
            if rc == CUDA_SUCCESS && !kernel_out.is_null() {
                unsafe { *kernel_out = kh };
            }
            rc
        }
        Err(rc) => {
            let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = same_owner(&mut map, owner, id)
                && let Some(entry) = state.lifted.get_mut(name)
            {
                entry.state = LiftedState::Failed(rc);
            }
            condvar.notify_all();
            rc
        }
    }
}

/// Look up a lifted fallback function `name` on hybrid `CUmodule` `module` (either an eager
/// `cuModuleLoad*` module or a derived `CUmodule` obtained from a hybrid `CUlibrary` via
/// `cuLibraryGetModule`).
///
/// # Safety
/// `c_name` must be a valid NUL-terminated string matching `name`; `func_out` must be writable or null.
pub unsafe fn get_module_function(
    module: usize,
    name: &str,
    c_name: *const c_char,
    func_out: *mut *mut c_void,
) -> CUresult {
    // Case 1: derived CUmodule belonging to a hybrid CUlibrary.
    if let Some(lib_owner) = module_owner(module) {
        let mut kh = std::ptr::null_mut();
        let rc = unsafe { get_library_kernel(lib_owner, name, c_name, &mut kh) };
        if rc != CUDA_SUCCESS || kh.is_null() {
            if !func_out.is_null() {
                unsafe { *func_out = std::ptr::null_mut() };
            }
            return rc;
        }
        let mut fh = std::ptr::null_mut();
        let frc = unsafe { real_kernel_get_function()(&mut fh, kh) };
        if frc == CUDA_SUCCESS && !fh.is_null() {
            let mut fb_mod = std::ptr::null_mut();
            let has_mod = unsafe { real_func_get_module()(&mut fb_mod, fh) } == CUDA_SUCCESS && !fb_mod.is_null();
            register_lifted_function(fh as usize, kh as usize, has_mod.then_some(fb_mod as usize));
            if !func_out.is_null() {
                unsafe { *func_out = fh };
            }
        }
        return frc;
    }

    // Case 2: eager CUmodule loaded directly via cuModuleLoad*.
    let owner = module;
    let (mutex, condvar) = &*HYBRIDS;
    let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let (id, from_sm, owner_ctx, unit_idx, reads_const3, cache_key, capture_source) = loop {
        let Some(state) = map.get_mut(&owner) else {
            return CUDA_ERROR_NOT_FOUND;
        };
        let id = state.id;
        let from_sm = state.from_sm;
        let owner_ctx = state.owner_ctx;
        let global_named = state.global_named;
        let capture_source = state.capture_source.clone();
        let Some(entry) = state.lifted.get_mut(name) else {
            return CUDA_ERROR_NOT_FOUND;
        };
        if entry.reads_const3 && global_named {
            let sass = entry.sass_reason.clone();
            drop(map);
            crate::kernels::describe(
                owner,
                None,
                vec![Refused {
                    kernel: name.to_string(),
                    function: name.to_string(),
                    reason: format!(
                        "its machine code for sm_{from_sm} is not translated ({sass}), and the program accessed \
                         module data by name while the lifted fallback holds a separate copy of constant bank 3"
                    ),
                }],
                Vec::new(),
                false,
            );
            let _ = crate::kernels::refused(owner, name);
            if !func_out.is_null() {
                unsafe { *func_out = std::ptr::null_mut() };
            }
            return CUDA_ERROR_INVALID_PTX;
        }
        match entry.state {
            LiftedState::Compiled { kernel_handle, .. } => {
                drop(map);
                if let Some(ref src) = capture_source {
                    crate::capture::on_lazy_kernel_hit(src, name);
                }
                if !func_out.is_null() {
                    unsafe { *func_out = kernel_handle as *mut c_void };
                }
                return CUDA_SUCCESS;
            }
            LiftedState::Materialized => {
                let unit_idx = entry.unit_idx;
                let mat = state.units[unit_idx].materialized;
                drop(map);
                if let Some(mat_handle) = mat {
                    let mut fh = std::ptr::null_mut();
                    let rc = unsafe { real_mod_get_function()(&mut fh, mat_handle as *mut c_void, c_name) };
                    if rc == CUDA_SUCCESS && !fh.is_null() {
                        LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner()).insert(
                            fh as usize,
                            LiftedHandleMeta {
                                owner,
                                sub_handle: mat_handle,
                                from_sm,
                                is_library: false,
                            },
                        );
                        if !func_out.is_null() {
                            unsafe { *func_out = fh };
                        }
                    }
                    return rc;
                }
                return CUDA_ERROR_NOT_FOUND;
            }
            LiftedState::Failed(rc) => return rc,
            LiftedState::Compiling => {
                map = condvar.wait(map).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            LiftedState::Pending => {
                let unit_idx = entry.unit_idx;
                let reads_const3 = entry.reads_const3;
                entry.state = LiftedState::Compiling;
                break (
                    id,
                    from_sm,
                    owner_ctx,
                    unit_idx,
                    reads_const3,
                    state.cache_key,
                    capture_source,
                );
            }
        }
    };
    drop(map);

    if crate::lazy::enabled()
        && let Some(sub_ptx) = extract_unit_submodule(owner, id, unit_idx, name)
    {
        let mut sub_ptx_z = sub_ptx.clone();
        sub_ptx_z.push(0);
        let sub_load = {
            let _ctx = unsafe { ContextGuard::enter(owner_ctx) };
            unsafe { load_module_ptx(sub_ptx_z) }
        };
        if let Ok((sub_mod, _, ref jit_refused)) = sub_load
            && jit_refused.is_empty()
        {
            let mut fh = std::ptr::null_mut();
            let frc = unsafe { real_mod_get_function()(&mut fh, sub_mod as *mut c_void, c_name) };
            if frc == CUDA_SUCCESS && !fh.is_null() {
                if let Some(ref ck) = cache_key {
                    crate::cache::save_submodule(ck, name, &sub_ptx);
                }
                if let Some(ref src) = capture_source {
                    crate::capture::on_lazy_kernel_compiled(src, name, &sub_ptx);
                }
                let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(state) = same_owner(&mut map, owner, id) {
                    if reads_const3 && state.global_named {
                        let sass = state
                            .lifted
                            .get(name)
                            .map(|e| e.sass_reason.clone())
                            .unwrap_or_default();
                        if let Some(entry) = state.lifted.get_mut(name) {
                            entry.state = LiftedState::Failed(CUDA_ERROR_INVALID_PTX);
                        }
                        condvar.notify_all();
                        drop(map);
                        let _ctx = unsafe { ContextGuard::enter(owner_ctx) };
                        unsafe { real_mod_unload()(sub_mod as *mut c_void) };
                        refuse_const3_after_global(owner, from_sm, name, &sass, false);
                        if !func_out.is_null() {
                            unsafe { *func_out = std::ptr::null_mut() };
                        }
                        return CUDA_ERROR_INVALID_PTX;
                    }
                    if let Some(entry) = state.lifted.get_mut(name) {
                        entry.state = LiftedState::Compiled {
                            sub_handle: sub_mod,
                            kernel_handle: fh as usize,
                        };
                    }
                    if reads_const3 {
                        state.const3_loaded.insert(name.to_string());
                    }
                    LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner()).insert(
                        fh as usize,
                        LiftedHandleMeta {
                            owner,
                            sub_handle: sub_mod,
                            from_sm,
                            is_library: false,
                        },
                    );
                    FALLBACK_OWNERS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(sub_mod, owner);
                    condvar.notify_all();
                    if !func_out.is_null() {
                        unsafe { *func_out = fh };
                    }
                    return CUDA_SUCCESS;
                }
                drop(map);
                let _ctx = unsafe { ContextGuard::enter(owner_ctx) };
                unsafe { real_mod_unload()(sub_mod as *mut c_void) };
                condvar.notify_all();
                return CUDA_ERROR_NOT_FOUND;
            }
            let _ctx = unsafe { ContextGuard::enter(owner_ctx) };
            unsafe { real_mod_unload()(sub_mod as *mut c_void) };
        } else if let Ok((sub_mod, _, _)) = sub_load {
            let _ctx = unsafe { ContextGuard::enter(owner_ctx) };
            unsafe { real_mod_unload()(sub_mod as *mut c_void) };
        }
    }

    // Fallback: materialize the full fallback PTX unit as a CUmodule in `owner_ctx`.
    match unsafe { materialize_module_unit(owner, unit_idx) } {
        Ok(mat_handle) => {
            if crate::kernels::refused(owner, name) {
                let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(state) = same_owner(&mut map, owner, id)
                    && let Some(entry) = state.lifted.get_mut(name)
                {
                    entry.state = LiftedState::Failed(CUDA_ERROR_INVALID_PTX);
                }
                condvar.notify_all();
                if !func_out.is_null() {
                    unsafe { *func_out = std::ptr::null_mut() };
                }
                return CUDA_ERROR_INVALID_PTX;
            }
            let mut fh = std::ptr::null_mut();
            let rc = unsafe { real_mod_get_function()(&mut fh, mat_handle as *mut c_void, c_name) };
            let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = same_owner(&mut map, owner, id) {
                if reads_const3 && state.global_named {
                    let sass = state
                        .lifted
                        .get(name)
                        .map(|e| e.sass_reason.clone())
                        .unwrap_or_default();
                    if let Some(entry) = state.lifted.get_mut(name) {
                        entry.state = LiftedState::Failed(CUDA_ERROR_INVALID_PTX);
                    }
                    condvar.notify_all();
                    drop(map);
                    refuse_const3_after_global(owner, from_sm, name, &sass, false);
                    if !func_out.is_null() {
                        unsafe { *func_out = std::ptr::null_mut() };
                    }
                    return CUDA_ERROR_INVALID_PTX;
                }
                if let Some(entry) = state.lifted.get_mut(name) {
                    entry.state = if rc == CUDA_SUCCESS && !fh.is_null() {
                        if reads_const3 {
                            state.const3_loaded.insert(name.to_string());
                        }
                        LiftedState::Materialized
                    } else {
                        LiftedState::Failed(rc)
                    };
                }
                if rc == CUDA_SUCCESS && !fh.is_null() {
                    LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner()).insert(
                        fh as usize,
                        LiftedHandleMeta {
                            owner,
                            sub_handle: mat_handle,
                            from_sm,
                            is_library: false,
                        },
                    );
                }
            }
            condvar.notify_all();
            if rc == CUDA_SUCCESS && !func_out.is_null() {
                unsafe { *func_out = fh };
            }
            rc
        }
        Err(rc) => {
            let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = same_owner(&mut map, owner, id)
                && let Some(entry) = state.lifted.get_mut(name)
            {
                entry.state = LiftedState::Failed(rc);
            }
            condvar.notify_all();
            rc
        }
    }
}

/// Resolve a live handle for a lifted kernel during enumeration (`cuLibraryEnumerateKernels` /
/// `cuModuleEnumerateFunctions`), replacing `M_sass`'s stub handle. Returns `None` if the driver
/// JIT refused the kernel.
///
/// # Safety
/// `owner` must be a valid library or module handle.
pub unsafe fn resolve_for_enumeration(
    owner: usize,
    name: &str,
    library: bool,
) -> Result<Option<*mut c_void>, CUresult> {
    let Ok(c_name) = CString::new(name) else {
        return Ok(None);
    };
    let mut out = std::ptr::null_mut();
    let rc = if library {
        unsafe { get_library_kernel(owner, name, c_name.as_ptr(), &mut out) }
    } else {
        unsafe { get_module_function(owner, name, c_name.as_ptr(), &mut out) }
    };
    match rc {
        CUDA_SUCCESS if !out.is_null() => Ok(Some(out)),
        CUDA_ERROR_INVALID_PTX | CUDA_ERROR_NOT_FOUND => Ok(None),
        other => Err(other),
    }
}

// ---- unload & context destruction lifecycle ----------------------------------------------------------

/// State removed from global maps before a driver unload; either unloaded on success or restored on
/// failure (exact same protocol as `told::Taken` and `images::Released`).
pub struct Taken {
    owner: usize,
    state: HybridOwner,
    lifted_handles: Vec<(usize, LiftedHandleMeta)>,
    fallback_owners: Vec<(usize, usize)>,
    derived_modules: Vec<(usize, usize)>,
}

/// Remove `owner`'s hybrid state before calling the real driver unload.
pub fn take(owner: usize) -> Option<Taken> {
    if !has_active() {
        return None;
    }
    let (mutex, condvar) = &*HYBRIDS;
    let state = {
        let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
        let state = map.remove(&owner)?;
        sync_active_count(&map);
        condvar.notify_all();
        state
    };
    let mut lifted_handles = Vec::new();
    {
        let mut lh = LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        lh.retain(|&k, &mut v| {
            if v.owner == owner {
                lifted_handles.push((k, v));
                false
            } else {
                true
            }
        });
    }
    let mut fallback_owners = Vec::new();
    {
        let mut fo = FALLBACK_OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        fo.retain(|&k, &mut v| {
            if v == owner {
                fallback_owners.push((k, v));
                false
            } else {
                true
            }
        });
    }
    let mut derived_modules = Vec::new();
    {
        let mut dm = DERIVED_MODULES.lock().unwrap_or_else(|e| e.into_inner());
        dm.retain(|&k, &mut v| {
            if v == owner {
                derived_modules.push((k, v));
                false
            } else {
                true
            }
        });
    }
    if !lifted_handles.is_empty() {
        let mut routes = HANDLE_ROUTES.write().unwrap_or_else(|e| e.into_inner());
        for (h, _) in &lifted_handles {
            routes.remove(h);
        }
        HANDLE_ROUTE_COUNT.store(routes.len(), Relaxed);
    }
    crate::kernels::new_generation();
    Some(Taken {
        owner,
        state,
        lifted_handles,
        fallback_owners,
        derived_modules,
    })
}

/// Restore `taken` when the real driver unload failed.
pub fn restore(taken: Taken) {
    let (mutex, condvar) = &*HYBRIDS;
    {
        let mut map = mutex.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(taken.owner).or_insert(taken.state);
        sync_active_count(&map);
        condvar.notify_all();
    }
    {
        let mut lh = LIFTED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        for (k, v) in taken.lifted_handles {
            lh.entry(k).or_insert(v);
        }
    }
    {
        let mut fo = FALLBACK_OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        for (k, v) in taken.fallback_owners {
            fo.entry(k).or_insert(v);
        }
    }
    {
        let mut dm = DERIVED_MODULES.lock().unwrap_or_else(|e| e.into_inner());
        for (k, v) in taken.derived_modules {
            dm.entry(k).or_insert(v);
        }
    }
    crate::kernels::new_generation();
}

/// Unload all fallback sub-modules/materialized modules after the primary driver unload succeeded.
///
/// # Safety
/// Must only be called after the primary unload succeeded, outside `kernels::ending()`.
pub unsafe fn unload_taken(taken: Taken) {
    let mut handles: Vec<usize> = Vec::new();
    for entry in taken.state.lifted.values() {
        if let LiftedState::Compiled { sub_handle, .. } = entry.state
            && sub_handle != 0
            && !handles.contains(&sub_handle)
        {
            handles.push(sub_handle);
        }
    }
    for unit in &taken.state.units {
        if let Some(mat) = unit.materialized
            && mat != 0
            && !handles.contains(&mat)
        {
            handles.push(mat);
        }
    }
    if handles.is_empty() {
        return;
    }
    if taken.state.is_library {
        let unload = real_lib_unload();
        for h in handles {
            unsafe { unload(h as *mut c_void) };
        }
    } else {
        let _ctx = unsafe { ContextGuard::enter(taken.state.owner_ctx) };
        let unload = real_mod_unload();
        for h in handles {
            unsafe { unload(h as *mut c_void) };
        }
    }
}

/// Drop hybrid state for a `CUmodule` whose context was destroyed (its fallback `CUmodule`s died
/// with the context and must NOT be unloaded).
pub fn dropped(handle: usize) {
    forget_module(handle);
    drop(take(handle));
}

// ---- per-run sm_61 route logging & accounting --------------------------------------------------------

fn record_handle_route(handle: usize, route: Route) {
    if handle == 0 {
        return;
    }
    let mut routes = HANDLE_ROUTES.write().unwrap_or_else(|e| e.into_inner());
    routes.insert(handle, route);
    HANDLE_ROUTE_COUNT.store(routes.len(), Relaxed);
}

/// Propagate the route recorded for `kernel` (a `CUkernel` from `cuLibraryGetKernel`) to
/// `function` (the `CUfunction` returned by `cuKernelGetFunction`) so `cuLaunchKernel` counts
/// launches from non-hybrid SASS and lifted libraries as well as hybrid fallback kernels.
pub fn alias_handle_route(function: usize, kernel: usize) {
    if function == 0 || kernel == 0 || function == kernel || HANDLE_ROUTE_COUNT.load(Relaxed) == 0 {
        return;
    }
    let route = HANDLE_ROUTES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&kernel)
        .copied();
    if let Some(route) = route {
        record_handle_route(function, route);
    }
}

/// Record that `name` (handle `kernel_handle`) was given to the program via `route` on `sm_61`.
/// Emits a once-per-kernel level-2 log line naming the route (and SASS refusal reason for hybrid
/// fallback kernels).
pub fn record_given(kernel_handle: usize, name: &str, route: Route, from_sm: u32, sass_reason: Option<&str>) {
    record_handle_route(kernel_handle, route);
    let log_line = {
        let mut acc = ACCOUNTING.lock().unwrap_or_else(|e| e.into_inner());
        match route {
            Route::Sass => {
                if !acc.sass_given.contains(name) {
                    if acc.sass_given.len() < KEPT_KERNELS {
                        acc.sass_given.insert(name.to_string());
                    } else {
                        acc.sass_extra += 1;
                    }
                }
            }
            Route::Lifted => {
                if !acc.lift_given.contains(name) {
                    if acc.lift_given.len() < KEPT_KERNELS {
                        acc.lift_given.insert(name.to_string());
                    } else {
                        acc.lift_extra += 1;
                    }
                }
            }
        }
        let dev = crate::config().policy.device_sm;
        if acc.announced.contains(name) {
            None
        } else if acc.announced.len() < KEPT_KERNELS {
            acc.announced.insert(name.to_string());
            Some(match (route, sass_reason) {
                (Route::Sass, _) => format!("kernel {name}: route sass (sm_{from_sm} -> sm_{dev})"),
                (Route::Lifted, Some(why)) if why.starts_with("VF_SASS_LIMIT=") => {
                    format!("kernel {name}: route lift (sm_{from_sm} -> PTX -> sm_{dev}; {why})")
                }
                (Route::Lifted, Some(why)) => {
                    format!("kernel {name}: route lift (sm_{from_sm} -> PTX -> sm_{dev}; SASS refused: {why})")
                }
                (Route::Lifted, None) => format!("kernel {name}: route lift (sm_{from_sm} -> PTX -> sm_{dev})"),
            })
        } else if !acc.announced_beyond {
            acc.announced_beyond = true;
            Some(format!(
                "further per-kernel route lines are omitted: more than {KEPT_KERNELS} kernels were given"
            ))
        } else {
            None
        }
    };
    if let Some(line) = log_line {
        log::info(format_args!("{line}"));
    }
}

/// Record a refused kernel lookup on `sm_61` for the exit route summary.
pub fn record_refused_asked(name: &str) {
    if crate::config().policy.device_sm != 61 {
        return;
    }
    let mut acc = ACCOUNTING.lock().unwrap_or_else(|e| e.into_inner());
    if !acc.refused_asked.contains(name) {
        if acc.refused_asked.len() < KEPT_KERNELS {
            acc.refused_asked.insert(name.to_string());
        } else {
            acc.refused_extra += 1;
        }
    }
}

/// Increment per-route launch counters on `sm_61` (no-op on Volta or when no handles are tracked).
#[inline]
pub fn record_launch(handle: usize) {
    if handle == 0 || HANDLE_ROUTE_COUNT.load(Relaxed) == 0 {
        return;
    }
    let route = HANDLE_ROUTES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .copied();
    match route {
        Some(Route::Sass) => {
            SASS_LAUNCHES.fetch_add(1, Relaxed);
        }
        Some(Route::Lifted) => {
            LIFT_LAUNCHES.fetch_add(1, Relaxed);
        }
        None => {}
    }
}

/// Format the exit route summary line (`routes (sm_61): ...`). Returns `None` when nothing ran on
/// `sm_61` machine-code routes (including all Volta runs).
pub fn summary_line() -> Option<(u8, String)> {
    let acc = ACCOUNTING.lock().unwrap_or_else(|e| e.into_inner());
    let sass_given = acc.sass_given.len() + acc.sass_extra;
    let lift_given = acc.lift_given.len() + acc.lift_extra;
    let refused_asked = acc.refused_asked.len() + acc.refused_extra;
    format_summary_line(
        sass_given,
        SASS_LAUNCHES.load(Relaxed),
        lift_given,
        LIFT_LAUNCHES.load(Relaxed),
        refused_asked,
    )
}

fn format_summary_line(
    sass_given: usize,
    sass_launches: u64,
    lift_given: usize,
    lift_launches: u64,
    refused_asked: usize,
) -> Option<(u8, String)> {
    if sass_given == 0 && lift_given == 0 && refused_asked == 0 {
        return None;
    }
    let level = if (sass_given > 0 && lift_given > 0) || refused_asked > 0 {
        1
    } else {
        2
    };
    Some((
        level,
        format!(
            "routes (sm_61): {sass_given} kernels given by SASS ({sass_launches} launches), {lift_given} by lift \
             ({lift_launches} launches), {refused_asked} refused"
        ),
    ))
}

/// Convenience helper for `hooks.rs` to check `name_global` with a C string pointer.
///
/// # Safety
/// `name` must be null or a valid NUL-terminated C string.
pub unsafe fn may_name_global(handle: usize, name: *const c_char) -> bool {
    if name.is_null() {
        return true;
    }
    let s = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    name_global(handle, &s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_plan() -> HybridPlan {
        HybridPlan {
            from_sm: 75,
            sass_kernels: ["double_gate".to_string()].into_iter().collect(),
            all_non_refused_sass: false,
            original_image: None,
            fallback: vec![FallbackUnit {
                ptx: b".version 8.0\n.target sm_61\n.address_size 64\n.visible .entry switch_pick() { ret; }\n"
                    .to_vec(),
                kernels: vec!["switch_pick".to_string(), "const3_reader".to_string()],
                const3_readers: vec!["const3_reader".to_string()],
                sass_reasons: vec![
                    ("switch_pick".to_string(), "BRX in barrier region".to_string()),
                    ("const3_reader".to_string(), "unsupported op".to_string()),
                ],
            }],
        }
    }

    #[test]
    fn hybrid_routing_handle_recycling_take_restore_and_dropped() {
        let owner = 0x7001_0000usize;
        let derived = 0x7001_0100usize;
        register(owner, true, sample_plan(), vec![], vec![], vec![], vec![], None, None);
        assert!(has_active());
        assert!(is_hybrid(owner));
        assert_eq!(route_of_sass(owner, "double_gate"), Some(75));
        assert_eq!(route_of_sass(owner, "switch_pick"), None);
        let (ro, sm, reason) = route_of_lifted(owner, "switch_pick").expect("switch_pick routed to lift");
        assert_eq!((ro, sm), (owner, 75));
        assert!(reason.contains("BRX"));

        // Derived module from cuLibraryGetModule resolves to the hybrid library.
        share_module(derived, owner);
        assert_eq!(module_owner(derived), Some(owner));
        assert!(is_hybrid(derived));
        assert_eq!(route_of_lifted(derived, "switch_pick").map(|x| x.0), Some(owner));

        // Guard verdict distinguishes M_sass stub handles from M_lift handles.
        assert_eq!(is_sass_stub(owner, 0x9999_0001, "switch_pick"), Some((owner, true)));
        assert_eq!(is_sass_stub(derived, 0x9999_0001, "switch_pick"), Some((owner, true)));
        assert_eq!(is_sass_stub(owner, 0x9999_0002, "double_gate"), None);

        // Simulate a compiled lifted kernel handle + fallback sub-library.
        let lifted_kh = 0x8888_0001usize;
        let sub_lib = 0x8888_0100usize;
        let lifted_fh = 0x8888_0002usize;
        let fb_mod = 0x8888_0200usize;
        LIFTED_HANDLES.lock().unwrap().insert(
            lifted_kh,
            LiftedHandleMeta {
                owner,
                sub_handle: sub_lib,
                from_sm: 75,
                is_library: true,
            },
        );
        FALLBACK_OWNERS.lock().unwrap().insert(sub_lib, owner);
        assert_eq!(library_of(lifted_kh), Some(owner));
        assert!(is_lifted_handle(lifted_kh));
        assert_eq!(is_sass_stub(owner, lifted_kh, "switch_pick"), None);
        assert_eq!(is_sass_stub(sub_lib, 0x9999_0003, "switch_pick"), None);

        // Resolving CUfunction from lifted CUkernel propagates lifted status and fallback module.
        register_lifted_function(lifted_fh, lifted_kh, Some(fb_mod));
        assert!(is_lifted_handle(lifted_fh));
        assert_eq!(fallback_owner(fb_mod), Some(owner));
        assert_eq!(is_sass_stub(fb_mod, lifted_fh, "switch_pick"), None);

        // Take + restore preserves all mappings (failed driver unload).
        let taken = take(owner).expect("taken");
        assert!(!is_hybrid(owner));
        assert_eq!(library_of(lifted_kh), None);
        assert_eq!(module_owner(derived), None);
        restore(taken);
        assert!(is_hybrid(owner));
        assert_eq!(library_of(lifted_kh), Some(owner));
        assert_eq!(module_owner(derived), Some(owner));

        // Handle recycling: re-registering same handle gets a fresh id.
        let old_id = HYBRIDS.0.lock().unwrap().get(&owner).unwrap().id;
        register(owner, true, sample_plan(), vec![], vec![], vec![], vec![], None, None);
        let new_id = HYBRIDS.0.lock().unwrap().get(&owner).unwrap().id;
        assert_ne!(old_id, new_id);

        // Dropped cleans everything up without unloading.
        dropped(derived);
        assert_eq!(module_owner(derived), None);
        dropped(owner);
        assert!(!is_hybrid(owner));
    }

    #[test]
    fn hybrid_const3_and_global_mutual_exclusion() {
        // Direction 1: host names a global first -> const3 reader must see global_named=true.
        let owner1 = 0x7002_0000usize;
        register(owner1, false, sample_plan(), vec![], vec![], vec![], vec![], None, None);
        assert!(name_global(owner1, "d_threshold"));
        assert!(HYBRIDS.0.lock().unwrap().get(&owner1).unwrap().global_named);
        dropped(owner1);

        // Direction 2: lifted const3 reader loaded first -> host name_global returns false (801).
        let owner2 = 0x7002_1000usize;
        register(owner2, false, sample_plan(), vec![], vec![], vec![], vec![], None, None);
        HYBRIDS
            .0
            .lock()
            .unwrap()
            .get_mut(&owner2)
            .unwrap()
            .const3_loaded
            .insert("const3_reader".to_string());
        assert!(!name_global(owner2, "d_threshold"));
        dropped(owner2);
    }

    #[test]
    fn combine_jit_refusal_names_both_routes_and_summary_formats_cleanly() {
        let msg = combine_jit_refusal(75, "unsupported opcode Foo", "ptxas syntax error");
        assert!(msg.contains("sm_75 is not translated (unsupported opcode Foo)"));
        assert!(msg.contains("driver refused its lifted PTX (ptxas syntax error)"));

        assert_eq!(format_summary_line(0, 0, 0, 0, 0), None);
        let (lvl_mix, line_mix) = format_summary_line(47, 1200, 46, 800, 2).unwrap();
        assert_eq!(lvl_mix, 1);
        assert_eq!(
            line_mix,
            "routes (sm_61): 47 kernels given by SASS (1200 launches), 46 by lift (800 launches), 2 refused"
        );
        let (lvl_sass, line_sass) = format_summary_line(7, 7, 0, 0, 0).unwrap();
        assert_eq!(lvl_sass, 2);
        assert_eq!(
            line_sass,
            "routes (sm_61): 7 kernels given by SASS (7 launches), 0 by lift (0 launches), 0 refused"
        );
    }

    #[test]
    fn alias_handle_route_propagates_sass_and_lift_launches() {
        let sass_kernel = 0x7003_0001usize;
        let sass_func = 0x7003_0002usize;
        let lift_kernel = 0x7003_0003usize;
        let lift_func = 0x7003_0004usize;
        record_handle_route(sass_kernel, Route::Sass);
        record_handle_route(lift_kernel, Route::Lifted);

        let before_sass = SASS_LAUNCHES.load(Relaxed);
        let before_lift = LIFT_LAUNCHES.load(Relaxed);
        // Before aliasing, launching the derived CUfunction handles records nothing.
        record_launch(sass_func);
        record_launch(lift_func);
        assert_eq!(SASS_LAUNCHES.load(Relaxed), before_sass);
        assert_eq!(LIFT_LAUNCHES.load(Relaxed), before_lift);

        alias_handle_route(sass_func, sass_kernel);
        alias_handle_route(lift_func, lift_kernel);
        record_launch(sass_func);
        record_launch(lift_func);
        assert_eq!(SASS_LAUNCHES.load(Relaxed), before_sass + 1);
        assert_eq!(LIFT_LAUNCHES.load(Relaxed), before_lift + 1);
    }

    #[test]
    fn parse_sass_limit_handles_valid_invalid_and_mode_interactions() {
        use crate::parse_sass_limit;
        use vf_adapt::Translate;

        // Unset / empty: disabled, no message.
        assert_eq!(parse_sass_limit(None, 61, Translate::WithoutPtx, false), (None, None));
        assert_eq!(
            parse_sass_limit(Some(""), 61, Translate::WithoutPtx, false),
            (None, None)
        );

        // Invalid values warn and resolve to None (never silently treated as 0).
        for bad in ["abc", "-1", "+1", " 2", "1.5", "99999999999999999999999999"] {
            let (lim, msg) = parse_sass_limit(Some(bad), 61, Translate::WithoutPtx, false);
            assert_eq!(lim, None, "bad value {bad:?} must not become Some");
            assert!(
                msg.as_deref().is_some_and(|m| m.contains("ignoring unrecognised")),
                "bad value {bad:?} must warn: {msg:?}"
            );
        }

        // Valid on sm_61 hybrid modes (default, first, force): active!
        for tr in [Translate::WithoutPtx, Translate::First, Translate::Force] {
            let (lim, msg) = parse_sass_limit(Some("0"), 61, tr, false);
            assert_eq!(lim, Some(0));
            assert!(msg.as_deref().is_some_and(|m| m.contains("active on sm_61")));
            let (lim3, _) = parse_sass_limit(Some("3"), 61, tr, false);
            assert_eq!(lim3, Some(3));
        }

        // Volta / non-sm_61: ignored with notice.
        let (lim, msg) = parse_sass_limit(Some("2"), 70, Translate::WithoutPtx, false);
        assert_eq!(lim, None);
        assert!(msg.as_deref().is_some_and(|m| m.contains("ignored on sm_70")));

        // VF_SAFE=1 on sm_61: no effect with notice.
        let (lim, msg) = parse_sass_limit(Some("2"), 61, Translate::Lift, true);
        assert_eq!(lim, None);
        assert!(msg.as_deref().is_some_and(|m| m.contains("VF_SAFE=1")));

        // VF_TRANSLATE=lift / 0 / sass on sm_61: inactive with notice.
        let (lim, msg) = parse_sass_limit(Some("2"), 61, Translate::Lift, false);
        assert_eq!(lim, None);
        assert!(msg.as_deref().is_some_and(|m| m.contains("VF_TRANSLATE=lift")));

        let (lim, msg) = parse_sass_limit(Some("2"), 61, Translate::Never, false);
        assert_eq!(lim, None);
        assert!(msg.as_deref().is_some_and(|m| m.contains("VF_TRANSLATE=0")));

        let (lim, msg) = parse_sass_limit(Some("2"), 61, Translate::Sass, false);
        assert_eq!(lim, None);
        assert!(msg.as_deref().is_some_and(|m| m.contains("VF_TRANSLATE=sass")));
    }

    #[test]
    fn sass_limit_ordinal_gating_redirects_beyond_n_and_is_idempotent() {
        let kbasic = Arc::new(include_bytes!("../../../tests/kernels/k_basic.135.sm75.cubin").to_vec());

        // Case 1: VF_SASS_LIMIT=1 on a translated cubin (all_non_refused_sass = true):
        //   #1 saxpy -> stays on SASS (repeat lookup stays on SASS without advancing ordinal)
        //   #2 histo -> redirected to lift, stub-protected, repeat lookup stays lifted
        //   #3 half_dot -> redirected to lift
        let owner1 = 0x7004_0001usize;
        let plan1 = HybridPlan {
            from_sm: 75,
            sass_kernels: HashSet::new(),
            all_non_refused_sass: true,
            fallback: Vec::new(),
            original_image: Some(Arc::clone(&kbasic)),
        };
        register(owner1, false, plan1, vec![], vec![], vec![], vec![], None, None);
        let tracker1 = Mutex::new(SassLimitTracker::default());

        assert!(!redirect_with_limit(owner1, "saxpy", 1, &tracker1));
        assert_eq!(route_of_sass(owner1, "saxpy"), Some(75));
        assert_eq!(route_of_lifted(owner1, "saxpy"), None);
        // Repeat lookup of #1 stays SASS and does not consume ordinal #2.
        assert!(!redirect_with_limit(owner1, "saxpy", 1, &tracker1));
        assert_eq!(tracker1.lock().unwrap().next_ordinal, 1);

        // #2 histo exceeds limit 1 -> lifted on demand and stub-blocked on M_sass.
        assert!(redirect_with_limit(owner1, "histo", 1, &tracker1));
        assert_eq!(route_of_sass(owner1, "histo"), None);
        let (_, sm, reason) = route_of_lifted(owner1, "histo").expect("histo redirected to lift");
        assert_eq!(sm, 75);
        assert!(reason.contains("VF_SASS_LIMIT=1 (#2)"));
        assert_eq!(is_sass_stub(owner1, 0x9999_0011, "histo"), Some((owner1, false)));
        // Repeat lookup of #2 remains lifted without incrementing ordinal.
        assert!(redirect_with_limit(owner1, "histo", 1, &tracker1));
        assert_eq!(tracker1.lock().unwrap().next_ordinal, 2);

        // #3 half_dot also exceeds limit 1 -> lifted.
        assert!(redirect_with_limit(owner1, "half_dot", 1, &tracker1));
        assert!(route_of_lifted(owner1, "half_dot").is_some());
        dropped(owner1);

        // Case 2: VF_SASS_LIMIT=0 redirects even #1 (including across mixed cubin with const3).
        let kswitch = Arc::new(include_bytes!("../../../tests/kernels/k_switch.135.sm75.cubin").to_vec());
        let owner2 = 0x7004_0002usize;
        let plan2 = HybridPlan {
            from_sm: 75,
            sass_kernels: ["double_gate".to_string()].into_iter().collect(),
            all_non_refused_sass: false,
            fallback: Vec::new(),
            original_image: Some(kswitch),
        };
        register(owner2, true, plan2, vec![], vec![], vec![], vec![], None, None);
        let tracker0 = Mutex::new(SassLimitTracker::default());
        assert!(redirect_with_limit(owner2, "double_gate", 0, &tracker0));
        let (_, _, reason0) = route_of_lifted(owner2, "double_gate").expect("double_gate redirected at N=0");
        assert!(reason0.contains("VF_SASS_LIMIT=0 (#1)"));
        // Verify reads_const3 was propagated from lift_one_kernel!
        assert!(
            HYBRIDS.0.lock().unwrap().get(&owner2).unwrap().lifted["double_gate"].reads_const3,
            "double_gate redirected via VF_SASS_LIMIT must retain reads_const3 coherence flag"
        );
        dropped(owner2);
    }
}
