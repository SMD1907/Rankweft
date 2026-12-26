pub mod protocol;

pub const HIDDEN: usize = 1024;
pub const LIMIT: usize = 1024;
pub const VOCAB: usize = 250002;
// The STX valid-sequence kernel consumes the index of the last unmasked token.
pub fn last_position(len: usize) -> i32 {
    (len - 1) as i32
}

use std::{
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

pub fn use_full_graph(len: usize) -> bool {
    len == LIMIT
}

pub fn check_ids(ids: &[u32]) -> Result<(), &'static str> {
    if !(2..=LIMIT).contains(&ids.len()) {
        return Err("unsupported sequence length");
    }
    if ids[0] != 0 || ids[ids.len() - 1] != 2 || ids.iter().any(|&v| v as usize >= VOCAB) {
        return Err("expected XLM-R ids with boundary tokens");
    }
    Ok(())
}

// Mirror XLM-R's cumsum(input_ids != 1), including literal <pad> inside user text.
// The attention mask still covers every token submitted by the tokenizer.
fn positions(ids: &[u32]) -> impl Iterator<Item = usize> + '_ {
    let mut position = 1;
    ids.iter().map(move |&id| {
        if id == 1 {
            return 1;
        }
        position += 1;
        position
    })
}

pub fn normalize(output: &[u16]) -> Result<[f32; HIDDEN], &'static str> {
    let mut cls = std::array::from_fn(|i| f32::from_bits((output[i] as u32) << 16));
    let norm = cls.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < 1e-12 {
        return Err("invalid CLS");
    }
    for x in &mut cls {
        *x /= norm;
    }
    Ok(cls)
}

// Pairwise lane accumulation lets the compiler vectorize without reassociating
// the scalar sum or enabling fast-math. Accumulate and normalize in float32.
#[inline]
fn embed_row<const D: usize>(
    word: &[f32; D],
    segment: &[f32; D],
    pos: &[f32; D],
    gamma: &[f32; D],
    beta: &[f32; D],
    out: &mut [u16; D],
) {
    let mut x = [0f32; D];
    let mut sum = [0.; 16];
    for i in 0..D {
        x[i] = word[i] + segment[i] + pos[i];
    }
    for chunk in x.chunks(16) {
        for (total, value) in sum.iter_mut().zip(chunk) {
            *total += value;
        }
    }
    let mean = sum.iter().sum::<f32>() / (D as f32);
    let mut sq = [0.; 16];
    for chunk in x.chunks_mut(16) {
        for (total, value) in sq.iter_mut().zip(chunk) {
            *value -= mean;
            *total += *value * *value;
        }
    }
    let scale = (sq.iter().sum::<f32>() / (D as f32) + 1e-5).sqrt().recip();
    for i in 0..D {
        let v = (x[i] * scale * gamma[i] + beta[i]).to_bits();
        // Round to nearest representable bfloat16, ties to even.
        out[i] = (v.wrapping_add(0x7fff + ((v >> 16) & 1)) >> 16) as u16;
    }
}

type Row = [f32; HIDDEN];

pub struct Lookup {
    words: Vec<Row>,
    positions: Vec<Row>,
    segment: Row,
    gamma: Row,
    beta: Row,
}

impl Lookup {
    pub fn load(weights: &Path, offsets: &Path) -> io::Result<Self> {
        let fields = fs::read_to_string(offsets)?;
        let mut offsets = fields.split_ascii_whitespace();
        let mut file = File::open(weights)?;
        let mut load = |rows: usize| -> io::Result<Vec<Row>> {
            let offset = offsets
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .ok_or_else(|| io::Error::other("missing embedding weight offset"))?;
            file.seek(SeekFrom::Start(offset))?;
            let mut values = vec![[0.; HIDDEN]; rows];
            // All f32 bit patterns are valid. The pinned ONNX external data is little endian.
            #[cfg(not(target_endian = "little"))]
            compile_error!("Requires a little-endian host");
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    values.as_mut_ptr().cast::<u8>(),
                    rows * size_of::<Row>(),
                )
            };
            file.read_exact(bytes)?;
            Ok(values)
        };
        Ok(Self {
            words: load(VOCAB)?,
            positions: load(LIMIT + 2)?,
            segment: load(1)?[0],
            gamma: load(1)?[0],
            beta: load(1)?[0],
        })
    }

    pub fn prepare(&self, ids: &[u32], out: &mut [u16]) {
        assert_eq!(out.len(), LIMIT * HIDDEN);
        for (i, (&id, position)) in ids.iter().zip(positions(ids)).enumerate() {
            let row = &mut out[i * HIDDEN..(i + 1) * HIDDEN];
            embed_row(
                &self.words[id as usize],
                &self.segment,
                &self.positions[position],
                &self.gamma,
                &self.beta,
                row.try_into().unwrap(),
            );
        }
        // Padding is masked on the accelerator. Never reuse another request's tail.
        out[ids.len() * HIDDEN..].fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn word_positions_and_norm() {
        let w = [1., -1., 0., 0.];
        let mut out = [0; 4];
        embed_row(&w, &[0.; 4], &[0.; 4], &[1.; 4], &[0.; 4], &mut out);
        assert_eq!(out, [0x3fb5, 0xbfb5, 0, 0]);
        let mut out = [0; 4];
        embed_row(
            &w,
            &[-1., 1., 0., 0.],
            &[0.; 4],
            &[1.; 4],
            &[2.; 4],
            &mut out,
        );
        assert_eq!(out, [0x4000; 4]);
    }
    #[test]
    fn cls_only() {
        let mut out = [0u16; HIDDEN * 2];
        out[0] = 0x4040;
        out[2] = 0xc080;
        out[HIDDEN] = 0x7fc0;
        let v = normalize(&out).unwrap();
        assert_eq!((v[0], v[2]), (0.6, -0.8));
        assert!(normalize(&[0; HIDDEN]).is_err());
        assert!(normalize(&[0x7f80; HIDDEN]).is_err());
        assert!(normalize(&[0x7fc0; HIDDEN]).is_err());
    }
    #[test]
    fn input_contract() {
        assert!(!use_full_graph(1023));

        assert!(use_full_graph(1024));
        assert_eq!(last_position(2), 1);
        assert_eq!(last_position(1024), 1023);
        assert!(check_ids(&[0, 2]).is_ok());
        // A literal "<pad>" in user text has id 1 and is inside the attention mask.
        assert!(check_ids(&[0, 1, 2]).is_ok());
        assert!(check_ids(&[0, VOCAB as u32, 2]).is_err());
        assert!(check_ids(&[2, 0]).is_err());
        assert_eq!(
            positions(&[0, 1, 23, 1, 2]).collect::<Vec<_>>(),
            [2, 1, 3, 1, 4]
        );
        assert!(check_ids(&[]).is_err());
        let mut v = vec![3; LIMIT];
        v[0] = 0;
        v[LIMIT - 1] = 2;
        assert!(check_ids(&v).is_ok());
        v.push(2);
        assert!(check_ids(&v).is_err());
    }
}
