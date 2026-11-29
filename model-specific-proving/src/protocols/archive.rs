use crate::*;

pub(crate) const MAGIC: [u8; 8] = *b"ATLASBG1";
pub(crate) const WIRE: &str = "invalid proof record";
pub(crate) const FILE_IO: &str = "proof file operation failed";
pub(crate) const TRANSFORMER: &[u8] = b"atlas/window-bitz/greedy/v1";
pub(crate) const LOOKUP: &[u8] = b"atlas/lookup-window/v1";
pub(crate) const OPENING: &[u8] = b"atlas/bitz-window/v1";

pub(crate) fn codec() -> impl Options {
    bincode::DefaultOptions::new().with_fixint_encoding()
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Header {
    pub(crate) widths: Vec<u8>,
    pub(crate) messages: Messages,
    #[serde(with = "serde_bytes")]
    pub(crate) transcript: Vec<u8>,
    pub(crate) roots: Vec<Digest>,
}

pub(crate) struct Archive<W: Write>(pub(crate) BufWriter<W>);

impl<W: Write + Seek> Archive<W> {
    pub(crate) fn new(mut file: W) -> Result<Self> {
        if file.seek(SeekFrom::End(0)).map_err(|_| FILE_IO)? != 0 {
            return Err("proof destination is not empty");
        }
        let mut file = BufWriter::with_capacity(256 << 10, file);
        file.write_all(&[0; 16]).map_err(|_| FILE_IO)?;
        Ok(Self(file))
    }
    pub(crate) fn write(&mut self, value: &impl Serialize) -> Result<()> {
        codec()
            .serialize_into(&mut self.0, value)
            .map_err(|_| FILE_IO)
    }
    pub(crate) fn end(mut self, footer: &Header) -> Result<()> {
        let pos = self.0.stream_position().map_err(|_| FILE_IO)?;
        self.write(footer)?;
        let out = &mut self.0;
        out.rewind()
            .and_then(|_| out.write_all(&MAGIC))
            .and_then(|_| out.write_all(&pos.to_le_bytes()))
            .and_then(|_| out.flush())
            .map_err(|_| FILE_IO)
    }
}

pub(crate) fn decode<T: serde::de::DeserializeOwned>(r: &mut Take<impl Read>) -> Result<T> {
    codec()
        .with_limit(r.limit())
        .deserialize_from(r)
        .map_err(|_| WIRE)
}

pub(crate) fn footer(
    mut r: impl Read + Seek,
    advice: &mut Advice,
) -> Result<(Header, Take<impl Read>)> {
    let size = r.seek(SeekFrom::End(0)).map_err(|_| FILE_IO)?;
    r.rewind().map_err(|_| FILE_IO)?;
    let mut header = [0; 16];
    r.read_exact(&mut header).map_err(|_| WIRE)?;
    let n = u64::from_le_bytes(header[8..].try_into().unwrap());
    if header[..8] != MAGIC || !(16..=size).contains(&n) {
        return Err(WIRE);
    }
    r.seek(SeekFrom::Start(n)).map_err(|_| FILE_IO)?;
    let mut count = [0; 8];
    r.read_exact(&mut count).map_err(|_| WIRE)?;
    if u64::from_le_bytes(count) != advice.slots.len() as u64 {
        return Err("wrong number of witness widths");
    }
    let mut widths = vec![0; advice.slots.len()];
    r.read_exact(&mut widths).map_err(|_| WIRE)?;
    advice.check_widths(&widths)?;
    Plan::new(advice)?;
    // Metadata contains field messages and round transcripts, not PCS payloads.
    // Bound it by the public witness count and variable count before decoding.
    let bound = advice
        .slots
        .iter()
        .try_fold(1u64 << 20, |n, s| {
            n.checked_add((s.shape.vars() as u64 + 1) * (1 << 16))
        })
        .ok_or(WIRE)?;
    if size - n > bound {
        return Err("proof metadata exceeds model limit");
    }
    let consumed = 8 + widths.len() as u64;
    let remaining = (size - n).checked_sub(consumed).ok_or(WIRE)?;
    let mut metadata = (&mut r).take(remaining);
    let (messages, transcript, roots) = decode(&mut metadata)?;
    let header = Header {
        widths,
        messages,
        transcript,
        roots,
    };
    (metadata.limit() == 0)
        .then_some(())
        .ok_or("extra proof metadata")?;
    r.seek(SeekFrom::Start(16)).map_err(|_| FILE_IO)?;
    Ok((header, r.take(n - 16)))
}
