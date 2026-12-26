//! Private worker protocol. All four versions accept the same request layout.
use crate::{HIDDEN, LIMIT, use_full_graph};
use std::io::{self, Write};
use std::path::Path;

// The first four IDs also index the DD metadata table in dispatch.cpp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Route {
    Masked = 0,
    Full = 1,
    Mixed = 2,
    Plain576 = 3,
    ResidentMasked = 4,
}

impl Route {
    pub fn masked(self) -> bool {
        matches!(self, Self::Masked | Self::Mixed | Self::ResidentMasked)
    }
}

// The resident transaction is specific to this Strix firmware. Check the
// physical device before any DD or resident plan can open an XRT context.
pub fn checked_resident<'a>(root: Option<&'a Path>, sysfs: &Path) -> io::Result<Option<&'a Path>> {
    let Some(dir) = root.filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(None);
    };
    if !dir.is_absolute() || !dir.is_dir() {
        return Err(io::Error::other(
            "RANKWEFT_XDNA_RESIDENT must be an absolute directory",
        ));
    }
    for (field, expected) in [
        ("fw_version", "1.1.2.64"),
        ("device", "0x17f0"),
        ("vbnv", "NPU Strix"),
    ] {
        if std::fs::read_to_string(sysfs.join(field))?.trim() != expected {
            return Err(io::Error::other(format!(
                "Resident XDNA requires {field}={expected}"
            )));
        }
    }
    Ok(Some(dir))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    Rwd1,
    Rwd4,
    Rwr1,
    Rwr4,
}

impl Protocol {
    pub fn detect(root: &Path, resident: bool) -> io::Result<Self> {
        let present = |name| {
            let path = root.join(name);
            match path.metadata() {
                Ok(meta) if meta.is_file() => Ok(true),
                Ok(_) => Err(io::Error::other(format!("Expected a file: {name}"))),
                Err(e) if e.kind() == io::ErrorKind::NotFound && !path.is_symlink() => Ok(false),
                Err(e) => Err(e),
            }
        };
        match (present("mixed.json")?, present("plain576.json")?, resident) {
            (false, false, false) => Ok(Self::Rwd1),
            (true, true, false) => Ok(Self::Rwd4),
            (false, false, true) => Ok(Self::Rwr1),
            (true, true, true) => Ok(Self::Rwr4),
            _ => Err(io::Error::other(
                "Expected both mixed.json and plain576.json",
            )),
        }
    }

    pub fn plans(self) -> &'static [Route] {
        match self {
            Self::Rwd1 | Self::Rwr1 => &[Route::Masked, Route::Full],
            Self::Rwd4 => &[Route::Masked, Route::Full, Route::Mixed, Route::Plain576],
            Self::Rwr4 => &[Route::Full, Route::Mixed, Route::Plain576],
        }
    }

    pub fn slot(self, route: Route) -> io::Result<usize> {
        // The valid index switches one XRT handle between masked and full attention.
        let owner = match route {
            Route::ResidentMasked if matches!(self, Self::Rwr1 | Self::Rwr4) => Route::Full,
            other => other,
        };
        self.plans()
            .iter()
            .position(|&plan| plan == owner)
            .ok_or_else(|| io::Error::other("unavailable XDNA route"))
    }

    pub fn magic(self) -> &'static [u8; 4] {
        match self {
            Self::Rwd1 => b"RWD1",
            Self::Rwd4 => b"RWD4",
            Self::Rwr1 => b"RWR1",
            Self::Rwr4 => b"RWR4",
        }
    }

    pub fn route(self, len: usize) -> io::Result<Route> {
        // Plain SD attention has no padding mask. It needs every row populated.
        match (self, len) {
            (_, n) if use_full_graph(n) => Ok(Route::Full),
            (Self::Rwd4 | Self::Rwr4, 2..=575) => Ok(Route::Mixed),
            (Self::Rwd4 | Self::Rwr4, 576) => Ok(Route::Plain576),
            (Self::Rwr1 | Self::Rwr4, 577..=1023) => Ok(Route::ResidentMasked),
            (_, 2..=LIMIT) => Ok(Route::Masked),
            _ => Err(io::Error::other("unsupported sequence length")),
        }
    }

    pub fn write_response(
        self,
        writer: &mut impl Write,
        route: Route,
        prep: u64,
        dispatch: u64,
        vector: &[f32; HIDDEN],
    ) -> io::Result<()> {
        let mut frame = [0u8; 20 + 4 * HIDDEN];
        frame[..8].copy_from_slice(&prep.to_le_bytes());
        frame[8..16].copy_from_slice(&dispatch.to_le_bytes());
        let offset = match self {
            Self::Rwd1 => 16,
            Self::Rwd4 | Self::Rwr1 | Self::Rwr4 => {
                frame[16..20].copy_from_slice(&(route as i32).to_le_bytes());
                20
            }
        };
        let payload = &mut frame[offset..offset + 4 * HIDDEN];
        for (bytes, value) in payload.as_chunks_mut::<4>().0.iter_mut().zip(vector) {
            *bytes = value.to_le_bytes();
        }
        writer.write_all(&frame[..offset + 4 * HIDDEN])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn resident_requires_an_explicit_directory_and_matching_device() {
        let dir = std::env::temp_dir().join(format!("rankweft-device-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        assert!(checked_resident(None, &dir).unwrap().is_none());
        assert!(
            checked_resident(Some(Path::new("")), &dir)
                .unwrap()
                .is_none()
        );
        assert!(checked_resident(Some(Path::new(".")), &dir).is_err());
        assert!(checked_resident(Some(&dir), &dir).is_err());
        let identity = [
            ("fw_version", "1.1.2.64"),
            ("device", "0x17f0"),
            ("vbnv", "NPU Strix"),
        ];
        for (field, value) in identity {
            fs::write(dir.join(field), format!("{value}\n")).unwrap();
        }
        assert_eq!(
            checked_resident(Some(&dir), &dir).unwrap(),
            Some(dir.as_path())
        );
        assert!(checked_resident(Some(&dir.join("device")), &dir).is_err());
        for (field, value) in identity {
            fs::write(dir.join(field), "unsupported").unwrap();
            assert!(checked_resident(Some(&dir), &dir).is_err());
            fs::write(dir.join(field), value).unwrap();
        }
        for (field, _) in identity {
            fs::remove_file(dir.join(field)).unwrap();
        }
        fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn resident_shares_one_handle_and_skips_unused_dd_graphs() {
        assert_eq!(Protocol::Rwr1.plans(), &[Route::Masked, Route::Full]);
        assert_eq!(
            Protocol::Rwr4.plans(),
            &[Route::Full, Route::Mixed, Route::Plain576]
        );
        for protocol in [Protocol::Rwr1, Protocol::Rwr4] {
            assert_eq!(
                protocol.slot(Route::ResidentMasked).unwrap(),
                protocol.slot(Route::Full).unwrap()
            );
        }
        assert!(Protocol::Rwr4.slot(Route::Masked).is_err());
    }

    #[test]
    fn both_short_graphs_or_neither() {
        let dir = std::env::temp_dir().join(format!("rankweft-graphs-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let mixed = dir.join("mixed.json");
        let plain = dir.join("plain576.json");
        assert_eq!(Protocol::detect(&dir, false).unwrap(), Protocol::Rwd1);
        assert_eq!(Protocol::detect(&dir, true).unwrap(), Protocol::Rwr1);
        fs::write(&mixed, "{}").unwrap();
        assert!(Protocol::detect(&dir, false).is_err());
        assert!(Protocol::detect(&dir, true).is_err());
        fs::write(&plain, "{}").unwrap();
        assert_eq!(Protocol::detect(&dir, false).unwrap(), Protocol::Rwd4);
        assert_eq!(Protocol::detect(&dir, true).unwrap(), Protocol::Rwr4);
        fs::remove_file(&mixed).unwrap();
        assert!(Protocol::detect(&dir, false).is_err());
        assert!(Protocol::detect(&dir, true).is_err());
        fs::remove_file(&plain).unwrap();
        fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn routes_match_the_wire_ids() {
        use Protocol::*;
        for protocol in [Rwd1, Rwd4, Rwr1, Rwr4] {
            for n in 2..=1024 {
                let expected = match (protocol, n) {
                    (_, 1024) => 1,
                    (Rwd4 | Rwr4, 2..=575) => 2,
                    (Rwd4 | Rwr4, 576) => 3,
                    (Rwr1 | Rwr4, 577..=1023) => 4,
                    _ => 0,
                };
                let route = protocol.route(n).unwrap();
                assert_eq!(route as i32, expected);
                let owner = protocol.plans()[protocol.slot(route).unwrap()];
                assert_eq!(owner as i32, if expected == 4 { 1 } else { expected });
                assert_eq!(route.masked(), matches!(expected, 0 | 2 | 4));
            }
            assert!(protocol.route(1).is_err());
            assert!(protocol.route(1025).is_err());
        }
    }

    #[test]
    fn responses_keep_the_legacy_wire_layout() {
        for (protocol, magic, size) in [
            (Protocol::Rwd1, b"RWD1", 4112),
            (Protocol::Rwd4, b"RWD4", 4116),
            (Protocol::Rwr1, b"RWR1", 4116),
            (Protocol::Rwr4, b"RWR4", 4116),
        ] {
            assert_eq!(protocol.magic(), magic);
            for n in [2, 575, 576, 577, 1023, 1024] {
                let route = protocol.route(n).unwrap();
                let mut out = vec![];
                protocol
                    .write_response(&mut out, route, 12, 34, &[1.25; 1024])
                    .unwrap();
                assert_eq!(out.len(), size);
                assert_eq!(&out[..8], &12u64.to_le_bytes());
                assert_eq!(&out[8..16], &34u64.to_le_bytes());
                if size == 4116 {
                    assert_eq!(&out[16..20], &(route as i32).to_le_bytes());
                }
                assert_eq!(&out[size - 4096..], &1.25f32.to_le_bytes().repeat(1024));
            }
        }
    }
}
