// I0565. Sequential public layout. Both paths read the same bit fields.
struct Bits {
    data: Vec<u8>,
    pos: usize,
}
impl Bits {
    fn put(&mut self, width: usize, v: u32) {
        assert!(width <= 32 && (width == 32 || (v >> width) == 0));
        let mut left = width;
        let mut value = v;
        while left > 0 {
            let k = self.pos & 7;
            let n = left.min(8 - k);
            if k == 0 {
                self.data.push(0);
            }
            self.data[self.pos / 8] |= ((value & ((1 << n) - 1)) << k) as u8;
            value >>= n;
            self.pos += n;
            left -= n;
        }
    }
    fn read(&mut self, width: usize) -> Result<u32> {
        if self.pos + width > 8 * self.data.len() {
            return Err("short layout".into());
        }
        let mut out = 0;
        let mut left = width;
        while left > 0 {
            let k = self.pos & 7;
            let n = left.min(8 - k);
            out |= u32::from((self.data[self.pos / 8] >> k) & ((1u16 << n) - 1) as u8)
                << (width - left);
            self.pos += n;
            left -= n;
        }
        Ok(out)
    }
    fn end(&self) -> Result<()> {
        ensure(
            self.pos.div_ceil(8) == self.data.len()
                && (self.pos % 8 == 0 || (self.data[self.pos / 8] >> (self.pos & 7)) == 0),
            "layout suffix",
        )
    }
}
#[derive(Clone, Copy)]
struct Change {
    pos: u32,
    a: i32,
    b: i32,
}
struct Node {
    at: u32,
    first: u32,
    high: i32,
    n: u8,
    len: u8,
}
struct Map {
    centers: Vec<(i32, i32)>,
    nodes: Vec<Node>,
    edits: Vec<Change>,
    neg: Vec<usize>,
    disp: Vec<(usize, i32)>,
}
fn dx(pos: usize) -> usize {
    let (t, i) = (pos / V, pos % V);
    (((t / 16 * M + i / K) * 16 + t % 16) * K) + i % K
}
fn dsize(n: usize) -> usize {
    n.next_multiple_of(16) * PAD
}
fn tri(x: i32) -> i64 {
    i64::from(x) * i64::from(x - 1)
}
fn target(c: i32) -> i64 {
    i64::from(c) * i64::from(c + 3)
}
fn dyadic(bits: &mut Bits, c: i32, a: &[i32], prefix: &[i64], words: &mut Vec<u16>) {
    let h = target(c) - (prefix[a.len()] - prefix[0]);
    bits.put(1, u32::from(h >= 0));
    if h >= 0 {
        bits.put(16, (h >> 17) as u32);
        words.push((h >> 1) as u16);
    } else if a.len() == 4 {
        for &x in a {
            let k = x >> 16;
            bits.put(1, u32::from(k != 0));
            if k != 0 {
                bits.put(10, (k + 256) as u32);
            }
            words.push(x as u16);
        }
    } else {
        let n = a.len() / 2;
        dyadic(bits, c, &a[..n], prefix, words);
        dyadic(bits, c, &a[n..], &prefix[n..], words);
    }
}
fn fixed(bits: &mut Bits, mode: u8, c: i32, mu: i32, a: &[i32], words: &mut Vec<u16>) {
    let mut need = a.iter().map(|&x| tri(x - mu)).sum::<i64>() - target(c);
    bits.put(1, u32::from(need > 0));
    if need > 0 {
        let h = (c + 15) / 16;
        let mut options = [(0i64, 0usize, 0i32, 0i32); 32];
        for (i, &x) in a.iter().enumerate() {
            let s = if mode != AFFINE {
                17
            } else if x >= c {
                1
            } else if x > 0 {
                (c + x - 1) / x
            } else {
                17
            };
            let j = if s <= 16 { (s * x - c + h / 2) / h } else { 32 };
            let gain = tri(x - mu);
            options[i] = if j < 32 {
                (gain - tri(s * x - j * h - c), i, s, j)
            } else {
                (gain, i, 0, x - c)
            };
        }
        let pool = &mut options[..a.len()];
        pool.sort_unstable_by_key(|&(z, i, _, _)| (-z, i));
        let mut k = 0;
        while need > 0 {
            assert!(pool[k].0 > 0);
            need -= pool[k].0;
            k += 1;
        }
        pool[..k].sort_unstable_by_key(|v| v.1);
        for (l, &(_, i, s, x)) in pool[..k].iter().enumerate() {
            bits.put(a.len().ilog2() as usize, i as u32);
            if mode == AFFINE {
                bits.put(1, u32::from(s == 0));
            }
            if s == 0 {
                bits.put(25, (x + (1 << 24)) as u32);
            } else {
                bits.put(4, (s - 1) as u32);
                bits.put(5, x as u32);
            }
            bits.put(1, u32::from(l + 1 < k));
        }
    }
    bits.put(16, (-need >> 17) as u32);
    words.push((-need >> 1) as u16);
}
fn encode(p: &Data, r: &[i32]) -> (Vec<u8>, Vec<u16>) {
    if plain(p.mode) {
        let mut bytes = vec![];
        let mut words = vec![0; dsize(p.n)];
        for (pos, &x) in r.iter().enumerate() {
            words[dx(pos)] = x as u16;
            if x >> 16 != 0 {
                bytes.extend((pos as u32).to_le_bytes());
                bytes.extend(((x >> 16) as i16).to_le_bytes());
            }
        }
        return (bytes, words);
    }
    let mut bits = Bits {
        data: vec![],
        pos: 0,
    };
    let mut words = vec![];
    for row in r.chunks_exact(V) {
        let mean = ((row.iter().map(|&x| i64::from(x)).sum::<i64>() + V as i64 / 2)
            .div_euclid(V as i64)) as i32;
        let c = mean.clamp(128, 65535);
        let mu = if p.mode == DYADIC { c } else { c.max(mean) };
        bits.put(16, c as u32);
        bits.put(24, (mu - c) as u32);
        if p.mode == DYADIC {
            for a in row.chunks_exact(128) {
                let mut prefix = [0i64; 129];
                for i in 0..128 {
                    prefix[i + 1] = prefix[i] + tri(a[i] - c);
                }
                dyadic(&mut bits, c, a, &prefix, &mut words);
            }
        } else {
            for a in row.chunks_exact(shape(p.mode)) {
                fixed(&mut bits, p.mode, c, mu, a, &mut words);
            }
        }
    }
    (bits.data, words)
}
impl Map {
    fn span(&self, g: &Node) -> &[Change] {
        &self.edits[g.first as usize..][..g.len as usize]
    }
    fn dy(&mut self, bits: &mut Bits, pos: usize, n: usize) -> Result<()> {
        if bits.read(1)? != 0 {
            self.nodes.push(Node {
                at: pos as u32,
                n: n as u8,
                high: bits.read(16)? as i32,
                first: 0,
                len: 0,
            });
        } else if n == 4 {
            for t in pos..pos + 4 {
                let k = if bits.read(1)? == 0 {
                    0
                } else {
                    bits.read(10)? as i32 - 256
                };
                ensure(k.abs() <= 256, "group displacement")?;
                if k < 0 {
                    self.neg.push(t);
                }
                self.nodes.push(Node {
                    at: t as u32,
                    n: 1,
                    high: k,
                    first: 0,
                    len: 0,
                });
            }
        } else {
            self.dy(bits, pos, n / 2)?;
            self.dy(bits, pos + n / 2, n / 2)?;
        }
        Ok(())
    }
    fn read(p: &Data, data: Vec<u8>) -> Result<Self> {
        let mut m = Self {
            centers: vec![],
            nodes: vec![],
            edits: vec![],
            neg: vec![],
            disp: vec![],
        };
        if plain(p.mode) {
            let mut s = &data[..];
            while !s.is_empty() {
                let pos = uint(&mut s)?;
                let k = i16::from_le_bytes(get(&mut s)?) as i32;
                ensure(
                    pos < p.n * V
                        && k != 0
                        && k.abs() <= 256
                        && m.disp.last().is_none_or(|x| x.0 < pos),
                    "direct index",
                )?;
                m.disp.push((pos, k));
                if k < 0 {
                    m.neg.push(pos);
                }
            }
            return Ok(m);
        }
        let mut b = Bits { data, pos: 0 };
        for t in 0..p.n {
            let c = b.read(16)? as i32;
            let offset = b.read(24)? as i32;
            ensure(c >= 128 && (p.mode != DYADIC || offset == 0), "center")?;
            m.centers.push((c, c + offset));
            if p.mode == DYADIC {
                for j in (0..V).step_by(128) {
                    m.dy(&mut b, t * V + j, 128)?;
                }
            } else {
                let n = shape(p.mode);
                for j in (0..V).step_by(n) {
                    let start = t * V + j;
                    let first = m.edits.len();
                    let mut next = 0;
                    while b.read(1)? != 0 {
                        let i = b.read(n.ilog2() as usize)? as usize;
                        ensure(i >= next, "repair order")?;
                        next = i + 1;
                        let (a, d) = if p.mode == AFFINE && b.read(1)? == 0 {
                            (b.read(4)? as i32 + 1, b.read(5)? as i32 * ((c + 15) / 16))
                        } else {
                            (1, b.read(25)? as i32 - (1 << 24))
                        };
                        if d + c < 0 {
                            m.neg.push(start + i);
                        }
                        m.edits.push(Change {
                            pos: (start + i) as u32,
                            a,
                            b: d,
                        });
                    }
                    m.nodes.push(Node {
                        at: start as u32,
                        n: n as u8,
                        high: b.read(16)? as i32,
                        first: first as u32,
                        len: (m.edits.len() - first) as u8,
                    });
                }
            }
        }
        b.end()?;
        Ok(m)
    }
}
