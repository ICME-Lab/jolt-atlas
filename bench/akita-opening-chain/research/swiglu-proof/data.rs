// The declared data are the v16 matrices, all normalized input rows and
// integer Down outputs. Use the registration hash and an independent pin
// for H and Y in addition to their transcript binding.
const L: usize = 28;
const D: usize = 1024;
const J: usize = 3 * D;
const S: i64 = 1 << 32;
const BIAS: i64 = 32768;
const RADIUS: i64 = 2064;
const WORDS: usize = 1 << 16;

#[derive(Clone, Copy)]
struct Shape {
    t: usize,
    bits: usize,
    expanded_tail: bool,
    control: bool,
}
impl Shape {
    fn n(self) -> usize {
        D * self.t.next_power_of_two()
    }
    fn e(self) -> usize {
        self.n().ilog2() as usize + 5
    }
    fn columns(self) -> usize {
        if self.control { 4 } else { 1 }
    }
    fn m(self) -> usize {
        1 << self.bits
    }
    fn late(self) -> usize {
        self.bits + if self.control { 1 } else { 3 }
    }
    fn radius(self) -> i32 {
        (7 * self.m() / if self.expanded_tail { 32 } else { 16 }) as i32
    }
    fn exceptions(self) -> usize {
        self.m() - 2 * self.radius() as usize
    }
}

fn check_file(path: &str, n: usize) -> Result<Vec<u8>> {
    if fs::metadata(path)?.len() != n as u64 {
        return Err("file length".into());
    }
    let b = fs::read(path)?;
    if b.len() != n {
        return Err("short read".into());
    }
    Ok(b)
}
fn small(b: &[u8]) -> Vec<i16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect()
}
fn large(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect()
}
fn hex(h: &[u8]) -> String {
    h.iter().map(|x| format!("{x:02x}")).collect()
}
struct Public {
    c: Shape,
    id: [u8; 32],
    g: Vec<i16>,
    u: Vec<i16>,
    d: Vec<i16>,
    pre: Vec<i32>,
    pg: Vec<i32>,
    pu: Vec<i32>,
    labels: Vec<i32>,
    x: Vec<i16>,
    y: Vec<i32>,
}
fn label(table: &[i32], g: i32) -> i32 {
    let q = ((i64::from(g) + 32) >> 6) as i32;
    if q <= -16384 {
        0
    } else if q >= 16384 {
        q.min(32768)
    } else {
        table[(q + 16384) as usize]
    }
}
fn check_row(row: &[i16], pre: &[i32]) -> bool {
    let sum: i64 = row
        .iter()
        .zip(pre)
        .map(|(&v, &e)| (i64::from(v) << (3 - e)).pow(2))
        .sum();
    sum <= (8 * RADIUS).pow(2)
}
fn norms(w: &[i16], pre: &[i32], post: &[i32]) -> Vec<u64> {
    w.chunks_exact(D)
        .map(|row| {
            let sum: u128 = row
                .iter()
                .zip(pre)
                .zip(post)
                .map(|((&v, &a), &b)| (u128::from(v.unsigned_abs()) << (a + b)).pow(2))
                .sum();
            ((RADIUS as u128).pow(2) * sum).isqrt() as u64
        })
        .collect()
}
impl Public {
    fn read(c: Shape, dir: &str, index: &str, reg: &str, pin: &str) -> Result<Self> {
        let bytes = |name: &str, n| check_file(&format!("{dir}/{name}"), n);
        let pre = bytes("pre", 4 * L * D)?;
        let pg = bytes("pg", 4 * L * D)?;
        let pu = bytes("pu", 4 * L * D)?;
        let g = bytes("g", 2 * L * J * D)?;
        let u = bytes("u", 2 * L * J * D)?;
        let d = bytes("d", 2 * L * J * D)?;
        let labels = bytes("lookup", 4 * 32769)?;
        let fixed = digest(&[TAG, &pre, &pg, &pu, &g, &u, &d, &labels]);
        if hex(&fixed) != reg {
            return Err("registered weights".into());
        }
        let x = bytes(&format!("h-{index}"), 2 * L * c.t * D)?;
        let y = bytes(&format!("y-{index}"), 4 * L * c.t * D)?;
        let pair = digest(&[TAG, &fixed, &(c.t as u32).to_le_bytes(), &x, &y]);
        if hex(&pair) != pin {
            return Err("stage binding".into());
        }
        let id = digest(&[
            TAG,
            &pair,
            &[
                c.control as u8,
                c.bits as u8 | ((c.expanded_tail as u8) << 7),
            ],
        ]);
        let p = Self {
            c,
            id,
            g: small(&g),
            u: small(&u),
            d: small(&d),
            pre: large(&pre),
            pg: large(&pg),
            pu: large(&pu),
            labels: large(&labels),
            x: small(&x),
            y: large(&y),
        };
        p.validate()?;
        Ok(p)
    }
    fn validate(&self) -> Result<()> {
        if self.pre.iter().any(|v| !(0..=3).contains(v))
            || self.pg.iter().chain(&self.pu).any(|v| !(0..=8).contains(v))
            || self.labels.iter().any(|&a| !(-16384..=32768).contains(&a))
            || self.y.iter().any(|a| a.unsigned_abs() > 1 << 30)
        {
            return Err("registered bounds".into());
        }
        let t = self.c.t;
        let ok = (0..L).into_par_iter().all(|l| {
            let pre = &self.pre[l * D..][..D];
            if self.x[l * t * D..][..t * D]
                .chunks_exact(D)
                .any(|v| !check_row(v, pre))
            {
                return false;
            }
            let gate = norms(&self.g[l * J * D..][..J * D], pre, &self.pg[l * D..][..D]);
            let up = norms(&self.u[l * J * D..][..J * D], pre, &self.pu[l * D..][..D]);
            if gate.iter().any(|&v| v >= 1 << 31) || up.iter().any(|&v| v >= 1 << 32) {
                return false;
            }
            self.d[l * D * J..][..D * J].chunks_exact(J).all(|w| {
                let bound: u64 = w
                    .iter()
                    .zip(&up)
                    .map(|(&x, &y)| u64::from(x.unsigned_abs()) * y)
                    .sum();
                bound <= 1 << 47
            })
        });
        if !ok {
            return Err("sphere or signed envelope".into());
        }
        Ok(())
    }
}
// The public input check bounds the sum of absolute products separately
// for each output. Every partial sum and every product in these double
// GEMMs is an exactly representable integer, regardless of reduction order.
#[cfg_attr(target_os = "macos", link(name = "Accelerate", kind = "framework"))]
#[cfg_attr(not(target_os = "macos"), link(name = "blas"))]
unsafe extern "C" {
    fn cblas_dgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}
fn mul_abt(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let (m, n) = (a.len() / k, b.len() / k);
    assert_eq!((m * k, n * k), (a.len(), b.len()));
    let mut y = vec![0.; m * n];
    // SAFETY: row major contiguous A[m,k], B[n,k] and distinct C[m,n].
    // All shape products are checked above and dimensions are at most 3072.
    unsafe {
        cblas_dgemm(
            101,
            111,
            112,
            m as i32,
            n as i32,
            k as i32,
            1.,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32,
            0.,
            y.as_mut_ptr(),
            n as i32,
        )
    }
    y
}
fn apply(x: &[i16], post: &[i32], w: &[i16]) -> Vec<f64> {
    let mut a = Vec::with_capacity(x.len());
    for row in x.chunks_exact(D) {
        a.extend(
            row.iter()
                .zip(post)
                .map(|(&z, &b)| f64::from(i32::from(z) << b)),
        );
    }
    let b = w.iter().map(|&z| f64::from(z)).collect::<Vec<_>>();
    mul_abt(&a, &b, D)
}
fn down(d: &[i16], prod: &[i64]) -> Vec<i64> {
    let b = d.iter().map(|&z| f64::from(z)).collect::<Vec<_>>();
    let hi = prod.iter().map(|&z| (z >> 23) as f64).collect::<Vec<_>>();
    let lo = prod
        .iter()
        .map(|&z| (z & ((1 << 23) - 1)) as f64)
        .collect::<Vec<_>>();
    let upper = mul_abt(&hi, &b, J);
    let lower = mul_abt(&lo, &b, J);
    upper
        .iter()
        .zip(lower)
        .map(|(&a, b)| ((a as i64) << 23) + b as i64)
        .collect()
}
fn split(value: i64, y: i32) -> std::result::Result<[u16; 2], &'static str> {
    let r = value + S / 2 - S * i64::from(y);
    if !(0..S).contains(&r) {
        return Err("wrong final rescale");
    }
    Ok([r as u16, (r >> 16) as u16])
}
struct Part {
    g: Vec<i32>,
    u: Vec<i64>,
    words: Vec<[u16; 2]>,
    sum: i64,
    extra: Vec<i32>,
}
struct Witness {
    parts: Vec<Part>,
    early: Vec<Vec<i16>>,
}
struct Alphabet {
    counts: Vec<u32>,
    extra: Vec<i32>,
    sum: i64,
}
impl Public {
    fn layer(&self, l: usize) -> std::result::Result<Part, &'static str> {
        let t = self.c.t;
        let h = &self.x[l * t * D..][..t * D];
        let g = apply(h, &self.pg[l * D..][..D], &self.g[l * J * D..][..J * D])
            .into_iter()
            .map(|x| x as i32)
            .collect::<Vec<_>>();
        let u = apply(h, &self.pu[l * D..][..D], &self.u[l * J * D..][..J * D])
            .into_iter()
            .map(|x| x as i64)
            .collect::<Vec<_>>();
        let mut sum = 0;
        let mut extra = Vec::new();
        let radius = self.c.radius();
        let prod = g
            .iter()
            .zip(&u)
            .map(|(&x, &y)| {
                let a = i64::from(label(&self.labels, x));
                if !(-radius..radius).contains(&x) {
                    extra.push(x)
                }
                sum += a;
                a * y
            })
            .collect::<Vec<_>>();
        extra.sort_unstable();
        extra.dedup();
        let y = down(&self.d[l * J * D..][..J * D], &prod);
        let mut words = vec![[0; 2]; self.c.n()];
        for ((pair, a), &b) in words.iter_mut().zip(y).zip(&self.y[l * t * D..]) {
            *pair = split(a, b)?;
        }
        Ok(Part {
            g,
            u,
            words,
            sum,
            extra,
        })
    }
    fn witness(&self) -> Result<(Witness, Alphabet)> {
        let c = self.c;
        let parts = (0..L)
            .into_par_iter()
            .map(|l| self.layer(l))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut extra = Vec::new();
        let mut counts = vec![0u32; WORDS];
        let mut early = vec![vec![0i16; 1 << c.e()]; c.columns()];
        let mut sum = 0;
        for (l, p) in parts.iter().enumerate() {
            extra.extend_from_slice(&p.extra);
            for (j, &[lo, hi]) in p.words.iter().enumerate() {
                counts[lo as usize] += 1;
                counts[hi as usize] += 1;
                if j < c.t * D {
                    early[0][l * c.n() + j] = (i32::from(hi) - 32768) as i16
                }
            }
            if c.control {
                for (i, row) in p.g.chunks_exact(J).enumerate() {
                    for (j, &g) in row.iter().enumerate() {
                        early[1 + j / D][l * c.n() + i * D + j % D] =
                            (label(&self.labels, g) - 1) as i16;
                    }
                }
            } else {
                sum += p.sum
            }
        }
        extra.sort_unstable();
        extra.dedup();
        if extra.len() > c.exceptions() {
            return Err(format!("too many exceptions {}", extra.len()).into());
        }
        Ok((Witness { parts, early }, Alphabet { counts, extra, sum }))
    }
}
impl Alphabet {
    fn wire(&self) -> Vec<u8> {
        let mut v = self.sum.to_le_bytes().to_vec();
        v.extend(self.counts.iter().flat_map(|x| x.to_le_bytes()));
        v.extend(self.extra.iter().flat_map(|x| x.to_le_bytes()));
        v
    }
    fn parse(c: Shape, b: &[u8]) -> Result<Self> {
        const START: usize = 8 + WORDS * 4;
        if b.len() < START || b.len() > START + 4 * c.exceptions() || b.len() % 4 != 0 {
            return Err("side length".into());
        }
        let sum = i64::from_le_bytes(b[..8].try_into().unwrap());
        let counts = b[8..START]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>();
        let extra = large(&b[START..]);
        let r = c.radius();
        if extra.windows(2).any(|v| v[0] >= v[1])
            || extra.iter().any(|x| (-r..r).contains(x))
            || (c.control && sum != 0)
            || sum.unsigned_abs() > (c.t * J * L * 32768) as u64
            || counts.iter().map(|&x| x as u64).sum::<u64>() != (L * c.n() * 2) as u64
        {
            return Err("side data".into());
        }
        Ok(Self { counts, extra, sum })
    }
    fn slot(&self, c: Shape, g: i32) -> usize {
        let r = c.radius();
        if (-r..r).contains(&g) {
            (g + r) as usize
        } else {
            (2 * r) as usize + self.extra.binary_search(&g).unwrap()
        }
    }
    fn entry(&self, c: Shape, f: &[i32], i: usize) -> (i64, i64) {
        let r = c.radius() as usize;
        let g = if i < 2 * r {
            i as i32 - r as i32
        } else if let Some(&x) = self.extra.get(i - 2 * r) {
            x
        } else {
            return (-(1i64 << 40) - i as i64, 0);
        };
        (g.into(), label(f, g).into())
    }
}
