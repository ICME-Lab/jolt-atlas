use crate::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    Unsigned(u8),
    Signed(u8),
}

impl Width {
    pub(crate) fn bits(self) -> usize {
        match self {
            Self::Unsigned(n) | Self::Signed(n) => n.into(),
        }
    }
    pub(crate) fn signed(self) -> bool {
        matches!(self, Self::Signed(_))
    }
    pub(crate) fn offset(self) -> i128 {
        if self.signed() {
            1 << (self.bits() - 1)
        } else {
            0
        }
    }
    pub(crate) fn with_bits(self, n: usize) -> Self {
        if self.signed() {
            Self::Signed(n as u8)
        } else {
            Self::Unsigned(n as u8)
        }
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Slot(pub(crate) usize);
#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Packed(pub(crate) usize, pub(crate) u8, pub(crate) u32);
#[derive(Clone)]
pub(crate) struct Storage {
    pub(crate) shape: Shape,
    pub(crate) width: Width,
    pub(crate) data: Packed,
    pub(crate) digit: Option<(usize, usize)>,
}
#[derive(Default)]
pub(crate) struct Advice {
    pub(crate) pending: Option<File>,
    pub(crate) maps: Vec<Arc<memmap2::Mmap>>,
    pub(crate) offset: usize,
    pub(crate) slots: Vec<Storage>,
    pub(crate) layers: Vec<usize>,
}

impl Advice {
    pub(crate) fn new(proving: bool) -> Result<Self> {
        let mut advice = Self::default();
        if proving {
            advice.pending = Some(tempfile::tempfile().map_err(|_| "create witnesses")?);
        }
        Ok(advice)
    }
    pub(crate) fn seal(&mut self) -> Result<()> {
        let mut f = self.pending.take().ok_or("missing witness file")?;
        f.write_all(&[0; 16]).map_err(|_| "finish witnesses")?;
        let map = map_private_file(f).map_err(|_| "map witnesses")?;
        self.maps.push(Arc::new(map));
        Ok(())
    }
    pub(crate) fn cut(&mut self) {
        self.layers.push(self.slots.len());
    }
    pub(crate) fn pack(
        &mut self,
        s: Shape,
        bits: usize,
        f: impl Fn(usize) -> i128 + Sync,
    ) -> Result<Packed> {
        let width = u8::try_from(bits).map_err(|_| "invalid packed width")?;
        let at = self.offset;
        if let Some(file) = self.pending.as_mut().filter(|_| bits != 0) {
            let size = s.len();
            let mut raw = vec![0; (size * bits).div_ceil(8)];
            raw.par_chunks_mut(bits * 128)
                .enumerate()
                .try_for_each(|(block, out)| {
                    let limit = ((block + 1) * 1024).min(size);
                    let mut bytes = out.chunks_mut(8);
                    let (mut pending, mut buffered) = (0u128, 0);
                    for i in block * 1024..limit {
                        let x = f(i) as u128;
                        if x >= 1 << bits {
                            return Err("witness outside integer range");
                        }
                        pending |= x << buffered;
                        buffered += bits;
                        while buffered >= 64 {
                            bytes
                                .next()
                                .unwrap()
                                .copy_from_slice(&(pending as u64).to_le_bytes());
                            buffered -= 64;
                            pending = x >> (bits - buffered);
                        }
                    }
                    if let Some(tail) = bytes.next() {
                        tail.copy_from_slice(&pending.to_le_bytes()[..buffered.div_ceil(8)]);
                    }
                    Ok(())
                })?;
            file.write_all(&raw).map_err(|_| "write witnesses")?;
            self.offset += raw.len();
        }
        let shard = u32::try_from(self.maps.len()).map_err(|_| "too many witness shards")?;
        Ok(Packed(at, width, shard))
    }
    pub(crate) fn add(&mut self, entry: Storage) -> Slot {
        let id = Slot(self.slots.len());
        self.slots.push(entry);
        id
    }
    pub(crate) fn column(
        &mut self,
        s: Shape,
        limit: Width,
        f: impl Fn(usize) -> i128 + Sync,
    ) -> Result<Slot> {
        let mut width = limit;
        if self.pending.is_some() {
            let signed = limit.signed();
            let max = (0..s.cells())
                .into_par_iter()
                .with_min_len(8192)
                .map(|i| {
                    let x = f(i);
                    (if signed && x < 0 { !x } else { x }) as u128
                })
                .max()
                .unwrap_or(0);
            let bits = 128 - max.leading_zeros() as usize + usize::from(signed);
            if bits > limit.bits() {
                return Err("witness outside integer range");
            }
            width = limit.with_bits(bits);
        }
        let offset = width.offset();
        let data = self.pack(s, width.bits(), |i| s.index(i).map_or(0, &f) + offset)?;
        Ok(self.add(Storage {
            shape: s,
            width,
            data,
            digit: None,
        }))
    }
    pub(crate) fn columns<const N: usize>(
        &mut self,
        s: Shape,
        widths: [Width; N],
        f: impl Fn(usize, usize) -> i128 + Sync,
    ) -> Result<[Slot; N]> {
        let mut slots = [Slot(0); N];
        for (i, (slot, width)) in slots.iter_mut().zip(widths).enumerate() {
            *slot = self.column(s, width, |j| f(i, j))?;
        }
        Ok(slots)
    }
    pub(crate) fn digit(&mut self, s: Shape, data: Packed, shift: usize, bits: usize) -> Slot {
        self.add(Storage {
            shape: s,
            width: Width::Unsigned(1 << bits),
            data,
            digit: Some((shift, (1 << bits) - 1)),
        })
    }
    pub(crate) fn widths(&self) -> Vec<u8> {
        self.slots.iter().map(|x| x.width.bits() as u8).collect()
    }
    pub(crate) fn check_widths(&mut self, widths: &[u8]) -> Result<()> {
        if widths.len() != self.slots.len() {
            return Err("wrong number of witness widths");
        }
        for (slot, &n) in self.slots.iter_mut().zip(widths) {
            let n = usize::from(n);
            let allowed = slot.width.bits();
            if n > allowed
                || (n == 0 && slot.width.signed())
                || (slot.digit.is_some() && n != allowed)
            {
                return Err("invalid witness width");
            }
            slot.width = slot.width.with_bits(n);
        }
        Ok(())
    }
    pub(crate) fn get(&self, Packed(base, width, shard): Packed, i: usize) -> u128 {
        let width = usize::from(width);
        if width == 0 {
            return 0;
        }
        let bit = i * width;
        let bytes = &self.maps[shard as usize][base + bit / 8..][..16];
        (u128::from_le_bytes(bytes.try_into().unwrap()) >> (bit % 8)) & ((1 << width) - 1)
    }
    pub(crate) fn read(&self, Slot(id): Slot, i: usize) -> u128 {
        let s = &self.slots[id];
        let v = self.get(s.data, i);
        match s.digit {
            Some((shift, mask)) => 1 << ((v as usize >> shift) & mask),
            None => v,
        }
    }
}

pub(crate) enum Saved {
    InMemory(Box<LayerTrace>),
    OnDisk(usize, usize),
}
pub(crate) struct Run {
    pub(crate) advice: Advice,
    pub(crate) early: Option<EarlyCommit>,
    pub(crate) input: Vec<i32>,
    pub(crate) norm: Normalized,
    pub(crate) layers: Vec<Saved>,
    pub(crate) map: Option<memmap2::Mmap>,
}

pub(crate) mod trace_array {
    use bytemuck::{allocation::pod_collect_to_vec, cast_slice, Pod};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use serde_bytes::Bytes;

    // Layer traces are temporary files read by the same process.
    pub(crate) fn bytes<T: Pod>(values: &[T]) -> &Bytes {
        Bytes::new(cast_slice(values))
    }

    pub(crate) fn values<T: Pod>(bytes: &Bytes) -> Option<Vec<T>> {
        bytes
            .len()
            .is_multiple_of(size_of::<T>())
            .then(|| pod_collect_to_vec(bytes.as_ref()))
    }

    pub(crate) fn serialize<T: Pod, S: Serializer>(
        values: &Option<Vec<T>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        values.as_deref().map(bytes).serialize(s)
    }

    pub(crate) fn deserialize<'de, T: Pod, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<Vec<T>>, D::Error> {
        Option::<&Bytes>::deserialize(d)?
            .map(|bytes| {
                values(bytes).ok_or_else(|| serde::de::Error::custom("invalid trace array length"))
            })
            .transpose()
    }
}

pub(crate) fn map_private_file(file: File) -> std::io::Result<memmap2::Mmap> {
    // The completed temporary file has a single handle, which is closed on return.
    unsafe { memmap2::Mmap::map(&file) }
}

impl Run {
    pub(crate) fn read<'a, T: Deserialize<'a>>(&'a self, offset: usize) -> Result<T> {
        codec()
            .allow_trailing_bytes()
            .deserialize(&self.map.as_ref().unwrap()[offset..])
            .map_err(|_| "read layer trace")
    }
    pub(crate) fn output(&self, i: usize, decoder: bool) -> Result<Option<Cow<'_, [i32]>>> {
        match &self.layers[i] {
            Saved::InMemory(v) => Ok(v.after_mlp.values(decoder).map(Cow::Borrowed)),
            Saved::OnDisk(at, _) => trace_array::values(self.read(*at)?)
                .map(Cow::Owned)
                .map(Some)
                .ok_or("invalid layer output length"),
        }
    }
}

pub(crate) fn save_layer(file: &mut File, hidden: &[i32], layer: &LayerTrace) -> Result<Saved> {
    let _span = tracing::info_span!("atlas trace layer write").entered();
    let mut out = BufWriter::new(file);
    let output = out.stream_position().map_err(|_| "seek layer file")? as usize;
    codec()
        .serialize_into(&mut out, trace_array::bytes(hidden))
        .map_err(|_| "write layer output")?;
    let record = out.stream_position().map_err(|_| "seek layer file")? as usize;
    codec()
        .serialize_into(&mut out, layer)
        .map_err(|_| "write layer trace")?;
    out.flush().map_err(|_| "flush layer trace")?;
    Ok(Saved::OnDisk(output, record))
}
