use crate::Result;
use std::ffi::CStr;

#[derive(Clone, Copy)]
pub(crate) struct Capture {
    push: unsafe extern "C" fn(*const std::ffi::c_char) -> i32,
    pop: unsafe extern "C" fn() -> i32,
    start: unsafe extern "C" fn() -> i32,
    stop: unsafe extern "C" fn() -> i32,
    #[cfg(target_os = "linux")]
    context: linux::Context,
}

impl Capture {
    pub(crate) fn load() -> Result<Self> {
        #[cfg(target_os = "linux")]
        return linux::load();
        #[cfg(not(target_os = "linux"))]
        Err("gpu-timeline capture is not supported on this platform".into())
    }

    pub(crate) fn start(&self) -> Result<()> {
        self.control("cuProfilerStart", self.start)?;
        self.push(c"modurl.phase.measured");
        Ok(())
    }

    pub(crate) fn stop(&self) -> Result<()> {
        self.pop();
        self.control("cuProfilerStop", self.stop)
    }

    fn control(&self, name: &str, control: unsafe extern "C" fn() -> i32) -> Result<()> {
        #[cfg(target_os = "linux")]
        return self
            .context
            .with_current(|| check(name, unsafe { control() }));
        #[cfg(not(target_os = "linux"))]
        check(name, unsafe { control() })
    }

    pub(crate) fn push(&self, label: &CStr) {
        unsafe { (self.push)(label.as_ptr()) };
    }

    pub(crate) fn pop(&self) {
        unsafe { (self.pop)() };
    }
}

fn check(name: &str, result: i32) -> Result<()> {
    if result == 0 {
        Ok(())
    } else {
        Err(format!("{name} failed with CUDA error {result}").into())
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::{
        env,
        ffi::{CString, c_char, c_void},
        os::unix::ffi::OsStrExt,
        ptr,
        sync::{Once, OnceLock},
    };

    type Function = unsafe extern "C" fn();
    type FunctionTable = *mut *mut Option<Function>;
    type ExportTable = extern "C" fn(u32) -> *const c_void;
    type Initialize = unsafe extern "C" fn(ExportTable) -> i32;
    type Control = unsafe extern "C" fn() -> i32;
    type ContextSlot = unsafe extern "C" fn(*mut *mut c_void) -> i32;
    type Retain = unsafe extern "C" fn(*mut *mut c_void, i32) -> i32;
    type Push = unsafe extern "C" fn(*mut c_void) -> i32;
    type Release = unsafe extern "C" fn(i32) -> i32;

    #[derive(Clone, Copy)]
    pub(super) struct Context {
        current: ContextSlot,
        retain: Retain,
        push: Push,
        pop: ContextSlot,
        release: Release,
    }

    impl Context {
        pub(super) fn with_current(&self, action: impl FnOnce() -> Result<()>) -> Result<()> {
            let mut context = ptr::null_mut();
            check("cuCtxGetCurrent", unsafe { (self.current)(&mut context) })?;
            if !context.is_null() {
                return action();
            }
            // Bench CUDA workers use device 0; the fusion server owns its primary context.
            check("cuDevicePrimaryCtxRetain", unsafe {
                (self.retain)(&mut context, 0)
            })?;
            let result =
                check("cuCtxPushCurrent", unsafe { (self.push)(context) }).and_then(|()| {
                    let result = action();
                    let pop = check("cuCtxPopCurrent", unsafe { (self.pop)(&mut context) });
                    result.and(pop)
                });
            let release = check("cuDevicePrimaryCtxRelease", unsafe { (self.release)(0) });
            result.and(release)
        }
    }

    #[repr(C)]
    struct Callbacks {
        size: usize,
        table: unsafe extern "C" fn(u32, *mut FunctionTable, *mut u32) -> i32,
    }

    #[repr(C)]
    struct Version {
        size: usize,
        version: u32,
        reserved: u32,
        set_version: extern "C" fn(u32),
    }

    extern "C" fn set_version(_: u32) {}

    static CALLBACKS: Callbacks = Callbacks {
        size: size_of::<Callbacks>(),
        table: function_table,
    };
    static VERSION: Version = Version {
        size: size_of::<Version>(),
        version: 3,
        reserved: 0,
        set_version,
    };

    const CORE: usize = 1;
    const RANGE_PUSH_A: usize = 9;
    const RANGE_POP: usize = 11;
    const MODULE_SIZES: [usize; 7] = [0, 16, 9, 15, 7, 16, 7];
    // NVTX tables include the invalid entry at index 0 and a null sentinel at SIZE.
    const TABLE_WIDTH: usize = 17;
    static mut SLOTS: [[Option<Function>; TABLE_WIDTH]; 7] = [[None; TABLE_WIDTH]; 7];
    static mut TABLES: [[*mut Option<Function>; TABLE_WIDTH]; 7] =
        [[ptr::null_mut(); TABLE_WIDTH]; 7];

    fn populate_tables() {
        static PREPARE: Once = Once::new();
        PREPARE.call_once(|| unsafe {
            let slots = (&raw mut SLOTS).cast::<Option<Function>>();
            let tables = (&raw mut TABLES).cast::<*mut Option<Function>>();
            for (module, size) in MODULE_SIZES.into_iter().enumerate().skip(1) {
                for index in 1..size {
                    let offset = module * TABLE_WIDTH + index;
                    *tables.add(offset) = slots.add(offset);
                }
            }
        });
    }

    unsafe extern "C" fn function_table(
        module: u32,
        table: *mut FunctionTable,
        count: *mut u32,
    ) -> i32 {
        let module = module as usize;
        let Some(&size) = MODULE_SIZES.get(module).filter(|&&size| size != 0) else {
            return 0;
        };
        unsafe {
            if !table.is_null() {
                *table = (&raw mut TABLES)
                    .cast::<*mut Option<Function>>()
                    .add(module * TABLE_WIDTH);
            }
            if !count.is_null() {
                *count = size as u32;
            }
        }
        1
    }

    extern "C" fn export_table(id: u32) -> *const c_void {
        match id {
            1 => ptr::from_ref(&CALLBACKS).cast(),
            3 => ptr::from_ref(&VERSION).cast(),
            _ => ptr::null(),
        }
    }

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    fn symbol(handle: *mut c_void, name: &CStr) -> Result<*mut c_void> {
        let address = unsafe { dlsym(handle, name.as_ptr()) };
        if address.is_null() {
            return Err(format!("could not resolve {}", name.to_string_lossy()).into());
        }
        Ok(address)
    }

    fn open(path: &CStr) -> Result<*mut c_void> {
        let handle = unsafe { dlopen(path.as_ptr(), 2) };
        if handle.is_null() {
            let error = unsafe { dlerror() };
            let error = if error.is_null() {
                "unknown error".into()
            } else {
                unsafe { CStr::from_ptr(error) }.to_string_lossy()
            };
            return Err(format!("could not load {}: {error}", path.to_string_lossy()).into());
        }
        Ok(handle)
    }

    fn initialize() -> Result<Capture> {
        let path = env::var_os("NVTX_INJECTION64_PATH")
            .ok_or("NVTX_INJECTION64_PATH is unset; run the worker under nsys")?;
        let injection = open(&CString::new(path.as_bytes())?)?;
        let driver = open(c"libcuda.so.1")?;
        populate_tables();
        unsafe {
            let slots = (&raw mut SLOTS).cast::<Option<Function>>();
            let init = std::mem::transmute::<*mut c_void, Initialize>(symbol(
                injection,
                c"InitializeInjectionNvtx2",
            )?);
            if init(export_table) == 0 {
                return Err("Nsight rejected NVTX initialization".into());
            }
            let push = (*slots.add(CORE * TABLE_WIDTH + RANGE_PUSH_A))
                .ok_or("NVTX RangePushA callback unavailable")?;
            let pop = (*slots.add(CORE * TABLE_WIDTH + RANGE_POP))
                .ok_or("NVTX RangePop callback unavailable")?;
            Ok(Capture {
                push: std::mem::transmute::<Function, unsafe extern "C" fn(*const c_char) -> i32>(
                    push,
                ),
                pop: std::mem::transmute::<Function, Control>(pop),
                start: std::mem::transmute::<*mut c_void, Control>(symbol(
                    driver,
                    c"cuProfilerStart",
                )?),
                stop: std::mem::transmute::<*mut c_void, Control>(symbol(
                    driver,
                    c"cuProfilerStop",
                )?),
                context: Context {
                    current: std::mem::transmute::<*mut c_void, ContextSlot>(symbol(
                        driver,
                        c"cuCtxGetCurrent",
                    )?),
                    retain: std::mem::transmute::<*mut c_void, Retain>(symbol(
                        driver,
                        c"cuDevicePrimaryCtxRetain",
                    )?),
                    push: std::mem::transmute::<*mut c_void, Push>(symbol(
                        driver,
                        c"cuCtxPushCurrent_v2",
                    )?),
                    pop: std::mem::transmute::<*mut c_void, ContextSlot>(symbol(
                        driver,
                        c"cuCtxPopCurrent_v2",
                    )?),
                    release: std::mem::transmute::<*mut c_void, Release>(symbol(
                        driver,
                        c"cuDevicePrimaryCtxRelease_v2",
                    )?),
                },
            })
        }
    }

    pub(super) fn load() -> Result<Capture> {
        static CAPTURE: OnceLock<std::result::Result<Capture, String>> = OnceLock::new();
        CAPTURE
            .get_or_init(|| initialize().map_err(|error| error.to_string()))
            .as_ref()
            .copied()
            .map_err(|error| error.clone().into())
    }

    #[cfg(test)]
    #[test]
    fn callback_tables_expose_nvtx_sizes_and_sentinels() {
        populate_tables();
        for (module, expected) in [(1, 16), (2, 9), (3, 15), (4, 7), (5, 16), (6, 7)] {
            let mut table = ptr::null_mut();
            let mut size = 0;
            assert_eq!(
                unsafe { (CALLBACKS.table)(module, &mut table, &mut size) },
                1
            );
            assert_eq!(size, expected);
            assert!(unsafe { (*table).is_null() });
            assert!(unsafe { (*table.add(size as usize)).is_null() });
            for index in 1..size as usize {
                assert!(!unsafe { (*table.add(index)).is_null() });
            }
        }
        assert_eq!(
            unsafe { (CALLBACKS.table)(0, ptr::null_mut(), ptr::null_mut()) },
            0
        );
    }
}
