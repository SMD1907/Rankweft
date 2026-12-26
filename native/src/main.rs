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
    fn rw_open(dir: *const c_char, full: c_int, mask: *mut c_int) -> *mut c_void;
    fn rw_run(handle: *mut c_void, last: c_int, input: *mut u16, output: *mut u16) -> c_int;
    fn rw_close(handle: *mut c_void);
    fn dup2(old: c_int, new: c_int) -> c_int;
}

struct Plan(NonNull<c_void>);

impl Plan {
    fn new(root: &CString, full: bool) -> io::Result<Self> {
        let mut mask = 0;
        // The SDK copies the path before returning. Each instance has one owner.
        let ptr = unsafe { rw_open(root.as_ptr(), full.into(), &mut mask) };
        let plan =
            Self(NonNull::new(ptr).ok_or_else(|| io::Error::other("AMD initialization failed"))?);
        if (mask != 0) == full {
            return Err(io::Error::other("unexpected attention mask"));
        }
        Ok(plan)
    }
}
impl Drop for Plan {
    fn drop(&mut self) {
        // This is the unique owner of the handle returned by rw_open.
        unsafe { rw_close(self.0.as_ptr()) }
    }
}

struct Engine {
    full: Plan,
    masked: Plan,
    input: Box<[u16]>,
    output: Box<[u16]>,
    lookup: Lookup,
}

impl Engine {
    fn open(weights: &Path, graph: &Path) -> io::Result<Self> {
        let lookup = Lookup::load(weights, &graph.join("offsets.txt"))?;
        let root = CString::new(graph.as_os_str().as_bytes())?;
        let input = vec![0u16; HIDDEN * LIMIT].into_boxed_slice();
        let output = input.clone();
        let full = Plan::new(&root, true)?;
        let masked = Plan::new(&root, false)?;
        Ok(Self {
            full,
            masked,
            input,
            output,
            lookup,
        })
    }

    fn run(&mut self, ids: &[u32]) -> io::Result<([f32; HIDDEN], u64, u64)> {
        check_ids(ids).map_err(io::Error::other)?;
        let plan = if rankweft_xdna::use_full_graph(ids.len()) {
            &self.full
        } else {
            &self.masked
        };
        let start = Instant::now();
        self.lookup.prepare(ids, &mut self.input);
        let prepared = Instant::now();
        // rw_run is synchronous and returns only once the output can be read.
        if unsafe {
            rw_run(
                plan.0.as_ptr(),
                rankweft_xdna::last_position(ids.len()),
                self.input.as_mut_ptr(),
                self.output.as_mut_ptr(),
            )
        } != 0
        {
            return Err(io::Error::other("NPU execution failed"));
        }
        let dispatch = prepared.elapsed().as_nanos() as u64;
        let vector = normalize(&self.output).map_err(io::Error::other)?;
        Ok((vector, (prepared - start).as_nanos() as u64, dispatch))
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
    pipe.write_all(b"RWD1")?;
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
        let (vector, prep, dispatch) = engine.run(&row[..n])?;
        let mut frame = [0u8; 16 + 4 * HIDDEN];
        frame[0..8].copy_from_slice(&prep.to_le_bytes());
        frame[8..16].copy_from_slice(&dispatch.to_le_bytes());
        for (bytes, v) in frame[16..].as_chunks_mut::<4>().0.iter_mut().zip(vector) {
            *bytes = v.to_le_bytes();
        }
        pipe.write_all(&frame)?;
    }
}
