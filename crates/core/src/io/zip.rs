//! Minimal zip reader (stored and deflate entries), used for Anima .mcmx archives.

use super::Result;
use std::io::Read;

pub struct Entry {
    pub name: String,
    method: u16,
    csize: usize,
    local_offset: usize,
}

pub struct Archive {
    data: Vec<u8>,
    pub entries: Vec<Entry>,
}

fn u16_(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

impl Archive {
    pub fn new(data: Vec<u8>) -> Result<Self> {
        // End of central directory record: search backwards for its signature.
        let min = data.len().saturating_sub(22 + 65535);
        let eocd = (min..data.len().saturating_sub(21))
            .rev()
            .find(|&i| u32_(&data, i) == 0x06054b50)
            .ok_or("zip: no central directory")?;
        let mut n = u16_(&data, eocd + 10) as usize;
        let mut cd = u32_(&data, eocd + 16) as usize;
        // Zip64: locator just before the EOCD.
        if (n == 0xffff || cd == 0xffffffff) && eocd >= 20 && u32_(&data, eocd - 20) == 0x07064b50 {
            let z = u64::from_le_bytes(data[eocd - 12..eocd - 4].try_into().unwrap()) as usize;
            if z + 56 <= data.len() && u32_(&data, z) == 0x06064b50 {
                n = u64::from_le_bytes(data[z + 32..z + 40].try_into().unwrap()) as usize;
                cd = u64::from_le_bytes(data[z + 48..z + 56].try_into().unwrap()) as usize;
            }
        }
        let mut entries = Vec::with_capacity(n);
        let mut p = cd;
        for _ in 0..n {
            if p + 46 > data.len() || u32_(&data, p) != 0x02014b50 {
                return Err("zip: bad central directory entry".into());
            }
            let method = u16_(&data, p + 10);
            let mut csize = u32_(&data, p + 20) as usize;
            let mut usize_ = u32_(&data, p + 24) as usize;
            let nl = u16_(&data, p + 28) as usize;
            let el = u16_(&data, p + 30) as usize;
            let cl = u16_(&data, p + 32) as usize;
            let mut off = u32_(&data, p + 42) as usize;
            let name = String::from_utf8_lossy(&data[p + 46..p + 46 + nl]).to_string();
            // zip64 extra field
            let mut e = p + 46 + nl;
            let end = e + el;
            while e + 4 <= end {
                let id = u16_(&data, e);
                let sz = u16_(&data, e + 2) as usize;
                if id == 1 {
                    let mut q = e + 4;
                    let mut rd = |v: &mut usize| {
                        if *v == 0xffffffff && q + 8 <= e + 4 + sz {
                            *v = u64::from_le_bytes(data[q..q + 8].try_into().unwrap()) as usize;
                            q += 8;
                        }
                    };
                    rd(&mut usize_);
                    rd(&mut csize);
                    rd(&mut off);
                }
                e += 4 + sz;
            }
            entries.push(Entry { name, method, csize, local_offset: off });
            p += 46 + nl + el + cl;
        }
        Ok(Archive { data, entries })
    }

    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.entries.iter().find(|e| e.name == name).ok_or_else(|| format!("zip: no entry {name}"))?;
        let p = e.local_offset;
        if p + 30 > self.data.len() || u32_(&self.data, p) != 0x04034b50 {
            return Err("zip: bad local header".into());
        }
        let start = p + 30 + u16_(&self.data, p + 26) as usize + u16_(&self.data, p + 28) as usize;
        let raw = self.data.get(start..start + e.csize).ok_or("zip: truncated entry")?;
        match e.method {
            0 => Ok(raw.to_vec()),
            8 => {
                let mut out = Vec::new();
                flate2::read::DeflateDecoder::new(raw).read_to_end(&mut out).map_err(|e| format!("zip: {e}"))?;
                Ok(out)
            }
            m => Err(format!("zip: unsupported compression method {m}")),
        }
    }
}
