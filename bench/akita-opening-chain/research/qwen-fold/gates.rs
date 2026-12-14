//! SmallGrid.lean supplies the centered sample and leading-term identities.
//! The independent verifier always receives its original nine samples.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Stock,
    Field,
    Metal,
    Check,
}
impl Mode {
    pub(super) fn read(enabled: bool) -> Result<Self> {
        if !enabled {
            return Ok(Self::Stock);
        }
        let x = match std::env::var("AKITA_GATE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("stock") => Self::Stock,
            Ok("field") => Self::Field,
            Ok("metal") => Self::Metal,
            Ok("check") => Self::Check,
            _ => return Err("invalid AKITA_GATE".into()),
        };
        if x != Self::Stock && !cfg!(feature = "metal") {
            return Err("gate grid requires Metal".into());
        }
        Ok(x)
    }
}

#[cfg(any(test, feature = "metal"))]
fn recover(z: &[E; 10]) -> [E; 9] {
    let mut v = [E::zero(); 13];
    v[..9].copy_from_slice(&z[..9]);
    let step = z[9] * e(15120);
    for i in 0..4 {
        v[i + 9] = step
            + v[i]
            + e(9) * (v[i + 8] - v[i + 1])
            + e(36) * (v[i + 2] - v[i + 7])
            + e(84) * (v[i + 6] - v[i + 3])
            + e(126) * (v[i + 4] - v[i + 5]);
    }
    [3, 5, 6, 7, 8, 9, 10, 11, 12].map(|i| v[i])
}

pub(super) fn message<const L: usize, const C: usize>(
    g: &Gate<L, C>,
    point: &[E],
    w: &[E],
    raw: &[Arc<Slab>],
    reader: &Reader,
) -> Result<[E; 9]> {
    if g.mode == Mode::Stock || point.len() >= 10 {
        return Ok(g.stock_message(point, w, raw, reader));
    }
    #[cfg(not(feature = "metal"))]
    {
        Err("gate grid unavailable".into())
    }
    #[cfg(feature = "metal")]
    {
        let j = point.len();
        let small = j == 0 && g.mode != Mode::Field;
        let (use_grid, compare) = super::super::rational::mode(true)?;
        let fractional = use_grid && j == 2 && reader.depth > 2;
        let mut msg = grid(g, w, raw, reader, j, small, fractional)?;
        if fractional && compare && msg != grid(g, w, raw, reader, j, false, false)? {
            return Err("H rational interpolation disagreement".into());
        }
        if g.mode == Mode::Check && small && msg != grid(g, w, raw, reader, j, false, false)? {
            return Err("centered and field gate samples disagree".into());
        }
        if j < 2 {
            for (v, h) in msg.iter_mut().zip(g.hist.message(point)) {
                *v += h
            }
        }
        if g.mode == Mode::Check && msg != g.stock_message(point, w, raw, reader) {
            return Err(format!("gate mismatch at round {}", j + 1).into());
        }
        Ok(msg)
    }
}

#[cfg(feature = "metal")]
fn grid<const L: usize, const C: usize>(
    g: &Gate<L, C>,
    w: &[E],
    raw: &[Arc<Slab>],
    reader: &Reader,
    j: usize,
    small: bool,
    fractional: bool,
) -> Result<[E; 9]> {
    extern "C" {
        fn gate_grid(
            source: *const u8,
            len: usize,
            raw: *const *const u8,
            values: *const u64,
            words: usize,
            coeff: *const u64,
            tags: *const u64,
            weights: *const u64,
            columns: *const u64,
            out: *mut u64,
            j: u32,
            depth: u32,
            rows: u32,
            small: u32,
        ) -> i32;
    }
    let width = K >> j;
    if L != 21
        || C != 8
        || g.pieces.len() != 9
        || g.a.len() != width
        || g.eq.len() != width
        || reader.level != j
        || raw.len() != 3
        || raw
            .iter()
            .any(|r| !r.as_ptr().addr().is_multiple_of(16384) || std::mem::size_of_val(&r[..]) != 6 << 20)
    {
        return Err("invalid gate dimensions".into());
    }
    let src = [0, 1, 2].map(|i| raw[i].as_ptr().cast::<u8>());
    let pack = |x: &E| x.coeffs.map(|v| v.to_canonical_u64());
    let table = if j >= reader.depth {
        g.pieces
            .iter()
            .flat_map(|p| p.data.iter().flatten())
            .map(pack)
            .collect::<Vec<_>>()
    } else if j > 0 {
        reader.lut.iter().map(pack).collect::<Vec<_>>()
    } else {
        vec![[0u64; 2]]
    };
    let coeff = g
        .pieces
        .iter()
        .flat_map(|p| p.coeff.iter().flatten())
        .map(pack)
        .collect::<Vec<_>>();
    let tags = g.pieces.iter().flat_map(|p| &p.tag).map(pack).collect::<Vec<_>>();
    let cols =
        g.a.iter()
            .chain(&g.eq)
            .chain(&g.inv)
            .map(pack)
            .collect::<Vec<_>>();
    if coeff.len() != 9 * 256 * 8 || tags.len() != 9 * 23 {
        return Err("invalid gate coefficients".into());
    }
    let mut weights = Vec::with_capacity(84 * width);
    for layer in 0..BODY {
        for tile in 0..3 {
            let start = down(layer, tile) * width;
            weights.extend(
                w.get(start..start + width)
                    .ok_or("missing down column")?
                    .iter()
                    .map(pack),
            );
        }
    }
    let mut out = [[0u64; 2]; 90];
    let source = concat!(
        include_str!("projection.metal"),
        "\n",
        include_str!("range.metal"),
        "\n",
        include_str!("rational.metal"),
        "\n",
        include_str!("gate.metal")
    );
    // All slices are owned by this synchronous call. The three packed
    // slabs also feed the aligned Akita openings after the column rounds.
    let rc = unsafe {
        gate_grid(
            source.as_ptr(),
            source.len(),
            src.as_ptr(),
            table.as_ptr().cast(),
            table.len(),
            coeff.as_ptr().cast(),
            tags.as_ptr().cast(),
            weights.as_ptr().cast(),
            cols.as_ptr().cast(),
            out.as_mut_ptr().cast(),
            j as u32,
            reader.depth as u32,
            g.rows as u32,
            if fractional { 2 } else { u32::from(small) },
        )
    };
    if rc != 0 || out.iter().flatten().any(|&x| x >= u64::MAX - 58) {
        return Err("Metal gate grid".into());
    }
    let sums: [E; 10] = std::array::from_fn(|i| {
        out[i * 9..(i + 1) * 9]
            .iter()
            .fold(E::zero(), |a, &[x, y]| a + E::new(F::from_u64(x), F::from_u64(y)))
    });
    Ok(if fractional {
        super::super::rational::interpolate(&sums, false)
    } else if small {
        recover(&sums)
    } else {
        std::array::from_fn(|i| sums[i])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn centered_degrees() {
        for d in 0..=9 {
            let top = E::new(F::from_u64(47), F::from_u64(53));
            let p = |x: E| (0..d).fold(top, |z, i| z * x + e(i * i + 17));
            let mut grid = std::array::from_fn(|i| p(e(i as i64 - 3)));
            grid[9] = if d == 9 { e(24) * top } else { E::zero() };
            assert_eq!(recover(&grid), samples().map(p))
        }
    }
}
