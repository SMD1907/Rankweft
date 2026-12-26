use rankweft_xdna::protocol::{Protocol, Route, checked_resident};
use rankweft_xdna::{HIDDEN, LIMIT, Lookup, check_ids, normalize};
use std::ffi::{CString, c_char, c_int, c_void};
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::time::Instant;

unsafe extern "C" {
    fn rw_open(dir: *const c_char, route: c_int, mask: *mut c_int) -> *mut c_void;
    fn rw_run(handle: *mut c_void, last: c_int, input: *mut u16, output: *mut u16) -> c_int;
    fn rw_close(handle: *mut c_void);
    fn rw_resident_open(dir: *const c_char) -> *mut c_void;
    fn rw_resident_run(
        handle: *mut c_void,
        last: c_int,
        input: *mut u16,
        output: *mut u16,
    ) -> c_int;
    fn rw_resident_close(handle: *mut c_void);
    fn dup2(old: c_int, new: c_int) -> c_int;
}

enum Plan {
    Dispatch(NonNull<c_void>),
    Resident(NonNull<c_void>),
}

impl Plan {
    fn new(root: &CString, route: Route, resident: Option<&CString>) -> io::Result<Self> {
        if let Some(dir) = resident.filter(|_| route == Route::Full) {
            let ptr = unsafe { rw_resident_open(dir.as_ptr()) };
            return NonNull::new(ptr)
                .map(Self::Resident)
                .ok_or_else(|| io::Error::other("Resident XRT initialization failed"));
        }
        let mut mask = 0;
        // The SDK copies the path before returning. Each instance has one owner.
        let ptr = unsafe { rw_open(root.as_ptr(), route as c_int, &mut mask) };
        let plan = Self::Dispatch(
            NonNull::new(ptr).ok_or_else(|| io::Error::other("AMD initialization failed"))?,
        );
        if mask != c_int::from(route.masked()) {
            return Err(io::Error::other("unexpected attention mask"));
        }
        Ok(plan)
    }

    fn run(&self, last: c_int, input: &mut [u16], output: &mut [u16]) -> c_int {
        // Both ABIs synchronously consume at most 1024 rows and return the route ID.
        assert_eq!(input.len(), HIDDEN * LIMIT);
        assert_eq!(output.len(), HIDDEN * LIMIT);
        let (x, y) = (input.as_mut_ptr(), output.as_mut_ptr());
        unsafe {
            match self {
                Self::Dispatch(p) => rw_run(p.as_ptr(), last, x, y),
                Self::Resident(p) => rw_resident_run(p.as_ptr(), last, x, y),
            }
        }
    }
}
impl Drop for Plan {
    fn drop(&mut self) {
        // Pair each unique handle with the destructor provided by its backend.
        unsafe {
            match self {
                Self::Dispatch(p) => rw_close(p.as_ptr()),
                Self::Resident(p) => rw_resident_close(p.as_ptr()),
            }
        }
    }
}

struct Engine {
    protocol: Protocol,
    plans: Vec<Plan>,
    input: Box<[u16]>,
    output: Box<[u16]>,
    lookup: Lookup,
}

impl Engine {
    fn open(weights: &Path, graph: &Path) -> io::Result<Self> {
        let dir = std::env::var_os("RANKWEFT_XDNA_RESIDENT").map(PathBuf::from);
        let resident =
            checked_resident(dir.as_deref(), Path::new("/sys/class/accel/accel0/device"))?
                .map(|p| CString::new(p.as_os_str().as_bytes()))
                .transpose()?;
        let protocol = Protocol::detect(graph, resident.is_some())?;
        let lookup = Lookup::load(weights, &graph.join("offsets.txt"))?;
        let root = CString::new(graph.as_os_str().as_bytes())?;
        let input = vec![0u16; HIDDEN * LIMIT].into_boxed_slice();
        let output = input.clone();
        let plans = protocol
            .plans()
            .iter()
            .map(|&route| Plan::new(&root, route, resident.as_ref()))
            .collect::<io::Result<_>>()?;
        Ok(Self {
            protocol,
            plans,
            input,
            output,
            lookup,
        })
    }

    fn run(&mut self, ids: &[u32], writer: &mut impl Write) -> io::Result<()> {
        check_ids(ids).map_err(io::Error::other)?;
        let route = self.protocol.route(ids.len())?;
        let plan = &self.plans[self.protocol.slot(route)?];
        let start = Instant::now();
        self.lookup.prepare(ids, &mut self.input);
        // A missing CLS write must never return the prior request's embedding.
        self.output[..HIDDEN].fill(0);
        let prepared = Instant::now();
        let last = rankweft_xdna::last_position(ids.len());
        if plan.run(last, &mut self.input, &mut self.output) != route as c_int {
            return Err(io::Error::other("NPU execution failed"));
        }
        let dispatch = prepared.elapsed().as_nanos() as u64;
        let vector = normalize(&self.output).map_err(io::Error::other)?;
        let prep = (prepared - start).as_nanos() as u64;
        self.protocol
            .write_response(writer, route, prep, dispatch, &vector)
    }
}
fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let weights = args
        .next()
        .ok_or_else(|| io::Error::other("expected path to model.onnx_data"))?;
    let graph = args
        .next()
        .ok_or_else(|| io::Error::other("expected path to exported profile"))?
        .canonicalize()?;
    // Separate the binary channel from stdout diagnostics printed by the vendor SDK.
    let mut pipe = File::from(io::stdout().as_fd().try_clone_to_owned()?);
    if unsafe { dup2(2, 1) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut engine = Engine::open(&weights, &graph)?;
    pipe.write_all(engine.protocol.magic())?;
    let mut reader = io::stdin().lock();
    let mut row = [0u32; LIMIT];
    let mut raw = [0u8; LIMIT * 4];
    loop {
        let mut len = [0u8; 4];
        if reader.read(&mut len[..1])? == 0 {
            return Ok(());
        }
        reader.read_exact(&mut len[1..])?;
        let n = u32::from_le_bytes(len) as usize;
        if !(2..=LIMIT).contains(&n) {
            return Err(io::Error::other("invalid frame length"));
        }
        reader.read_exact(&mut raw[..n * 4])?;
        for (v, bytes) in row[..n].iter_mut().zip(raw.as_chunks::<4>().0) {
            *v = u32::from_le_bytes(*bytes);
        }
        engine.run(&row[..n], &mut pipe)?;
    }
}
