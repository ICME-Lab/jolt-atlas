// Diagnostic forest. Each component of the last upper pair has its own check.
const K: usize = 4;
const SLOTS: usize = 1 << K;
struct Top {
    roots: Vec<E>,
    x: Vec<E>,
    weights: Vec<E>,
    target: [E; 2],
}

impl Top {
    fn read(io: &mut Wire, real: usize, low: usize) -> Result<Self> {
        let mut roots = io.take(real)?;
        roots.resize(SLOTS, E::one());
        let q = io.draw(K);
        let first = split_roots(&roots, &q);
        let (mut x, target) = walk(io, low, q, first)?;
        let weights = eq(&x.split_off(low));
        Ok(Self {
            roots,
            x,
            weights,
            target,
        })
    }

    fn descend(&mut self, io: &mut Wire, index: usize, levels: usize) -> Result<LastPair> {
        let mut start = [E::zero(); 2];
        io.fields(&mut start)?;
        for (a, v) in self.target.iter_mut().zip(start) {
            *a -= self.weights[index] * v;
        }
        let (x, pair) = walk(io, levels, self.x.clone(), start)?;
        Ok(LastPair {
            x,
            pair,
            scale: E::one(),
            goal: E::zero(),
            children: [E::zero(); 2],
        })
    }

    fn check(&self, real: usize) -> Result<()> {
        let missing = self.weights[real..]
            .iter()
            .copied()
            .fold(E::zero(), |a, b| a + b);
        check(self.target == [missing; 2], "two seam siblings")
    }
}

struct LastPair {
    x: Vec<E>,
    pair: [E; 2],
    scale: E,
    goal: E,
    children: [E; 2],
}
impl LastPair {
    fn step(&mut self, j: usize, r: E, msg: [E; 2], first: E) -> Result<()> {
        if j == 0 {
            self.goal = line(self.pair[0], self.pair[1], r) + r * (r - E::one()) * first;
        } else if j < self.x.len() {
            (self.goal, self.scale) = advance(self.x[j], r, msg[0], msg[1], self.goal, self.scale);
        } else {
            self.children = msg;
            check(
                !self.scale.is_zero() && self.goal == self.scale * msg[0] * msg[1],
                "paired terminal",
            )?;
        }
        Ok(())
    }
    fn read(&self, io: &mut Wire, j: usize) -> Result<([E; 2], E)> {
        if j == 0 {
            return Ok(([E::zero(); 2], io.field()?));
        }
        let mut m = [E::zero(); 2];
        io.fields(&mut m)?;
        Ok((m, E::zero()))
    }
    fn tag(&self, z: E, r: E) -> E {
        z - line(self.children[0], self.children[1], r)
    }
}

fn together(io: &mut Wire, z: E, mut a: LastPair, mut b: LastPair) -> Result<([E; 2], Vec<E>)> {
    check(a.x.len() > b.x.len() && !b.x.is_empty(), "paired depth")?;
    let mut x = Vec::with_capacity(a.x.len() + 1);
    for j in 0..=a.x.len() {
        let column = if j <= b.x.len() {
            Some(b.read(io, j)?)
        } else {
            None
        };
        let (u, k) = a.read(io, j)?;
        let r = io.coin();
        if let Some((v, l)) = column {
            b.step(j, r, v, l)?;
        }
        a.step(j, r, u, k)?;
        if j == a.x.len() {
            x.insert(0, r);
            return Ok(([a.tag(z, r), b.tag(z, r)], x));
        }
        x.push(r);
    }
    Err("missing last pair".into())
}

pub fn forest(
    io: &mut Wire,
    z: E,
    real: usize,
    d: usize,
    c: usize,
) -> Result<Vec<(E, [E; 2], Vec<E>)>> {
    let mut square = Top::read(io, real, d - K)?;
    let mut column = Top::read(io, real, c - 1)?;
    let mut rows = Vec::with_capacity(real);
    for j in 0..real {
        let a = square.descend(io, j, K - 1)?;
        let b = column.descend(io, j, 0)?;
        let (tags, x) = together(io, z, a, b)?;
        rows.push((square.roots[j] * column.roots[j], tags, x));
    }
    square.check(real)?;
    column.check(real)?;
    Ok(rows)
}
