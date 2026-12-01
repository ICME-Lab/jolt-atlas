use crate::{Checkpoint, Config, Result, SCALE, TABLE_RADIUS};
use jolt_metal::runtime::{Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary};
use std::time::Duration;

type Buffer = DeviceBuffer<i32>;
type Remainder = DeviceBuffer<i16>;
type Address = DeviceBuffer<u16>;
const LANES: usize = 64;
const TILE: usize = 16;

struct Layer {
    pre: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    o: Buffer,
    post: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
}

pub struct Executor {
    device: Device,
    shaders: ShaderLibrary,
    config: Config,
    layers: Vec<Layer>,
    embedding: Buffer,
    head: Option<Buffer>,
    norm: Buffer,
    silu: Buffer,
    exponential: Buffer,
}

/// The completed device buffers for one layer. The caller can encode
/// reductions on this device while the activation columns are still live.
pub struct Segment<'a> {
    pub device: &'a Device,
    pub layer: usize,
    pub tokens: usize,
    pub input: &'a Buffer,
    pub attention_residual: &'a Buffer,
    pub output: &'a Buffer,
    pub query: &'a Buffer,
    pub key: &'a Buffer,
    pub value: &'a Buffer,
    pub score: &'a Buffer,
    pub attention_weight: &'a Buffer,
    pub attention_mass: &'a DeviceBuffer<u64>,
    pub exponential_address: &'a Address,
    pub gate: &'a Buffer,
    pub silu_address: &'a Address,
    pub up: &'a Buffer,
    pub product: &'a Buffer,
    pub rounding: Remainders<'a>,
}

pub struct Remainders<'a> {
    pub query: &'a Remainder,
    pub key: &'a Remainder,
    pub value: &'a Remainder,
    pub attention_output: &'a Remainder,
    pub gate: &'a Remainder,
    pub up: &'a Remainder,
    pub product: &'a Remainder,
    pub down: &'a Remainder,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Output {
    pub ids: Vec<u32>,
    pub scores_q14: Vec<i64>,
    pub gpu_time: Duration,
}

impl Executor {
    pub fn new(checkpoint: Checkpoint) -> Result<Self> {
        let device = Device::system_default()?;
        let names = [
            "embedding",
            "projection",
            "norm",
            "rotate",
            "score",
            "probability",
            "attend",
            "add",
            "gate",
            "select_tile",
            "select_final",
        ];
        let spec = names.into_iter().fold(
            LibrarySpec::new().source("model.metal", include_str!("model.metal")),
            |spec, name| spec.kernel(name),
        );
        let shaders = ShaderLibrary::compile(&device, &spec)?;
        let upload = |values: &[i32]| Buffer::from_slice(&device, values);
        let embedding = upload(&checkpoint.embedding)?;
        let head = checkpoint.head.as_deref().map(upload).transpose()?;
        let norm = upload(&checkpoint.norm)?;
        let silu_values: Vec<_> = (-TABLE_RADIUS..=TABLE_RADIUS)
            .map(|i| {
                let x = f64::from(i) / 256.;
                (f64::from(SCALE) * x / (1. + libm::exp(-x))).round() as i32
            })
            .collect();
        let exp_values: Vec<_> = (0..TABLE_RADIUS)
            .map(|i| (f64::from(1 << 24) * libm::exp(-f64::from(i) / 256.)).round() as i32)
            .collect();
        let silu = upload(&silu_values)?;
        let exponential = upload(&exp_values)?;
        let layers = checkpoint
            .layers
            .into_iter()
            .map(|layer| {
                Ok::<_, jolt_metal::MetalError>(Layer {
                    pre: upload(&layer.input_norm)?,
                    q: upload(&layer.q)?,
                    k: upload(&layer.k)?,
                    v: upload(&layer.v)?,
                    q_norm: upload(&layer.q_norm)?,
                    k_norm: upload(&layer.k_norm)?,
                    o: upload(&layer.o)?,
                    post: upload(&layer.mlp_norm)?,
                    gate: upload(&layer.gate)?,
                    up: upload(&layer.up)?,
                    down: upload(&layer.down)?,
                })
            })
            .collect::<std::result::Result<_, _>>()?;
        Ok(Self {
            device,
            shaders,
            config: checkpoint.config,
            layers,
            embedding,
            head,
            norm,
            silu,
            exponential,
        })
    }

    pub fn infer(&self, tokens: &[u32], positions: &[u32]) -> Result<Output> {
        self.trace(tokens, positions, |_| Ok(()))
    }

    pub fn trace(
        &self,
        tokens: &[u32],
        positions: &[u32],
        mut consume: impl FnMut(Segment<'_>) -> Result<()>,
    ) -> Result<Output> {
        let c = &self.config;
        let n = tokens.len();
        let h = c.hidden_size;
        if n == 0
            || n > c.max_position_embeddings.min(4096)
            || positions.is_empty()
            || positions.len() > n
            || tokens.iter().any(|&t| t as usize >= c.vocab_size)
            || positions.iter().any(|&p| p as usize >= n)
        {
            return Err("input tokens or output positions exceed the checkpoint domain".into());
        }
        let tokens = DeviceBuffer::from_slice(&self.device, tokens)?;
        let positions = DeviceBuffer::from_slice(&self.device, positions)?;
        let mut status = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let mut stream = Buffer::zeroed(&self.device, h * n)?;
        let dims = [n as u32, h as u32];
        let mut batch = Batch::new(&self.device)?;
        self.run(
            &mut batch,
            "embedding",
            h * n,
            LANES,
            &[
                Binding::buffer(&self.embedding),
                Binding::buffer(&tokens),
                Binding::buffer(&stream),
                Binding::value(&dims),
            ],
        )?;
        let mut gpu_time = batch.commit_and_wait()?;
        let rotary = self.rotary(n)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let (next, time) =
                self.segment(index, layer, n, &stream, &rotary, &status, &mut consume)?;
            stream = next;
            gpu_time += time;
        }
        let norm = Buffer::zeroed(&self.device, h * n)?;
        let count = positions.len();
        let tiles = c.vocab_size.div_ceil(LANES);
        let partial = DeviceBuffer::<i64>::zeroed(&self.device, 2 * tiles * count)?;
        let mut selected = DeviceBuffer::<i64>::zeroed(&self.device, 2 * count)?;
        let norm_shape = [n as u32, h as u32, 1, self.epsilon()];
        let head_shape = [n as u32, h as u32, c.vocab_size as u32, tiles as u32];
        let tiles_word = tiles as u32;
        let mut batch = Batch::new(&self.device)?;
        self.normalize(&mut batch, &stream, &self.norm, &norm, &status, &norm_shape)?;
        self.run(
            &mut batch,
            "select_tile",
            tiles * count * LANES,
            LANES,
            &[
                Binding::buffer(&norm),
                Binding::buffer(self.head.as_ref().unwrap_or(&self.embedding)),
                Binding::buffer(&positions),
                Binding::buffer(&partial),
                Binding::value(&head_shape),
            ],
        )?;
        self.run(
            &mut batch,
            "select_final",
            count * LANES,
            LANES,
            &[
                Binding::buffer(&partial),
                Binding::buffer(&selected),
                Binding::value(&tiles_word),
            ],
        )?;
        gpu_time += batch.commit_and_wait()?;
        if status.read()?[0] != 0 {
            return Err("model activation exceeded the Q14 execution bound".into());
        }
        let pairs = selected.read()?;
        Ok(Output {
            ids: pairs.chunks_exact(2).map(|p| p[1] as u32).collect(),
            scores_q14: pairs.chunks_exact(2).map(|p| p[0]).collect(),
            gpu_time,
        })
    }

    fn epsilon(&self) -> u32 {
        (self.config.rms_norm_eps * f64::from(SCALE).powi(2))
            .round()
            .max(1.) as u32
    }

    fn rotary(&self, tokens: usize) -> Result<Buffer> {
        let d = self.config.head_dim;
        let mut coeff = Vec::with_capacity(tokens * d);
        for t in 0..tokens {
            for i in 0..d / 2 {
                let angle = t as f64 / libm::pow(self.config.rope_theta, 2. * i as f64 / d as f64);
                coeff.push((libm::cos(angle) * f64::from(SCALE)).round() as i32);
                coeff.push((libm::sin(angle) * f64::from(SCALE)).round() as i32);
            }
        }
        Ok(Buffer::from_slice(&self.device, &coeff)?)
    }

    fn segment(
        &self,
        index: usize,
        layer: &Layer,
        n: usize,
        input: &Buffer,
        rotary: &Buffer,
        status: &DeviceBuffer<u32>,
        consume: &mut impl FnMut(Segment<'_>) -> Result<()>,
    ) -> Result<(Buffer, Duration)> {
        let c = &self.config;
        let (h, f, d, heads, kv_heads) = (
            c.hidden_size,
            c.intermediate_size,
            c.head_dim,
            c.num_attention_heads,
            c.num_key_value_heads,
        );
        let (q, kv) = (d * heads, d * kv_heads);
        let alloc = |width| Buffer::zeroed(&self.device, width * n);
        let normal = alloc(h)?;
        let query = alloc(q)?;
        let key = alloc(kv)?;
        let value = alloc(kv)?;
        let q_norm = alloc(q)?;
        let k_norm = alloc(kv)?;
        let q_rot = alloc(q)?;
        let k_rot = alloc(kv)?;
        let scores = alloc(heads * n)?;
        let weights = alloc(heads * n)?;
        let mass = DeviceBuffer::<u64>::zeroed(&self.device, heads * n)?;
        let exponential_address = Address::zeroed(&self.device, heads * n * n)?;
        let silu_address = Address::zeroed(&self.device, f * n)?;
        let attention = alloc(q)?;
        let projected = alloc(h)?;
        let mid = alloc(h)?;
        let middle = alloc(h)?;
        let gate = alloc(f)?;
        let up = alloc(f)?;
        let product = alloc(f)?;
        let down = alloc(h)?;
        let output = alloc(h)?;
        // Each producer writes its quotient and signed remainder together.
        let rounding = |width| Remainder::zeroed(&self.device, width * n);
        let rq = rounding(q)?;
        let rk = rounding(kv)?;
        let rv = rounding(kv)?;
        let ro = rounding(h)?;
        let rg = rounding(f)?;
        let ru = rounding(f)?;
        let rp = rounding(f)?;
        let rd = rounding(h)?;

        let norm = |dim: usize, heads: usize| [n as u32, dim as u32, heads as u32, self.epsilon()];
        let gemm =
            |src: usize, dst: usize| [n as u32, src as u32, dst as u32, n.div_ceil(TILE) as u32];
        let nh = norm(h, 1);
        let nq = norm(d, heads);
        let nk = norm(d, kv_heads);
        let hq = gemm(h, q);
        let hk = gemm(h, kv);
        let qh = gemm(q, h);
        let hf = gemm(h, f);
        let fh = gemm(f, h);
        let attn = [
            n as u32,
            d as u32,
            heads as u32,
            (heads / kv_heads) as u32,
            (f64::from(SCALE) / libm::sqrt(d as f64)).round() as u32,
        ];
        let h_cells = (h * n) as u32;
        let f_cells = (f * n) as u32;
        let mut batch = Batch::new(&self.device)?;
        self.normalize(&mut batch, input, &layer.pre, &normal, status, &nh)?;
        self.project(&mut batch, &normal, &layer.q, &query, &rq, status, &hq)?;
        self.project(&mut batch, &normal, &layer.k, &key, &rk, status, &hk)?;
        self.project(&mut batch, &normal, &layer.v, &value, &rv, status, &hk)?;
        self.normalize(&mut batch, &query, &layer.q_norm, &q_norm, status, &nq)?;
        self.normalize(&mut batch, &key, &layer.k_norm, &k_norm, status, &nk)?;
        for (src, dst, shape, width) in [(&q_norm, &q_rot, &nq, q), (&k_norm, &k_rot, &nk, kv)] {
            self.run(
                &mut batch,
                "rotate",
                width * n / 2,
                LANES,
                &[
                    Binding::buffer(src),
                    Binding::buffer(rotary),
                    Binding::buffer(dst),
                    Binding::buffer(status),
                    Binding::value(shape),
                ],
            )?;
        }
        self.run(
            &mut batch,
            "score",
            heads * n * n,
            LANES,
            &[
                Binding::buffer(&q_rot),
                Binding::buffer(&k_rot),
                Binding::buffer(&scores),
                Binding::buffer(&status),
                Binding::value(&attn),
            ],
        )?;
        self.run(
            &mut batch,
            "probability",
            heads * n * LANES,
            LANES,
            &[
                Binding::buffer(&scores),
                Binding::buffer(&self.exponential),
                Binding::buffer(&weights),
                Binding::buffer(&mass),
                Binding::buffer(&exponential_address),
                Binding::value(&attn),
            ],
        )?;
        self.run(
            &mut batch,
            "attend",
            q * n,
            LANES,
            &[
                Binding::buffer(&weights),
                Binding::buffer(&mass),
                Binding::buffer(&value),
                Binding::buffer(&attention),
                Binding::buffer(&status),
                Binding::value(&attn),
            ],
        )?;
        self.project(
            &mut batch, &attention, &layer.o, &projected, &ro, status, &qh,
        )?;
        self.residual(&mut batch, input, &projected, &mid, status, &h_cells)?;
        self.normalize(&mut batch, &mid, &layer.post, &middle, status, &nh)?;
        self.project(&mut batch, &middle, &layer.gate, &gate, &rg, status, &hf)?;
        self.project(&mut batch, &middle, &layer.up, &up, &ru, status, &hf)?;
        self.run(
            &mut batch,
            "gate",
            f * n,
            LANES,
            &[
                Binding::buffer(&gate),
                Binding::buffer(&up),
                Binding::buffer(&self.silu),
                Binding::buffer(&product),
                Binding::buffer(&rp),
                Binding::buffer(&silu_address),
                Binding::buffer(status),
                Binding::value(&f_cells),
            ],
        )?;
        self.project(&mut batch, &product, &layer.down, &down, &rd, status, &fh)?;
        self.residual(&mut batch, &mid, &down, &output, status, &h_cells)?;
        let time = batch.commit_and_wait()?;
        consume(Segment {
            device: &self.device,
            layer: index,
            tokens: n,
            input,
            attention_residual: &mid,
            output: &output,
            query: &query,
            key: &key,
            value: &value,
            score: &scores,
            attention_weight: &weights,
            attention_mass: &mass,
            exponential_address: &exponential_address,
            gate: &gate,
            silu_address: &silu_address,
            up: &up,
            product: &product,
            rounding: Remainders {
                query: &rq,
                key: &rk,
                value: &rv,
                attention_output: &ro,
                gate: &rg,
                up: &ru,
                product: &rp,
                down: &rd,
            },
        })?;
        Ok((output, time))
    }

    fn project<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        input: &'a Buffer,
        weight: &'a Buffer,
        output: &'a Buffer,
        remainder: &'a Remainder,
        status: &'a DeviceBuffer<u32>,
        shape: &'a [u32; 4],
    ) -> Result<()> {
        let groups = (shape[3] as usize) * (shape[2] as usize).div_ceil(TILE);
        self.run(
            batch,
            "projection",
            groups * TILE * TILE,
            TILE * TILE,
            &[
                Binding::buffer(input),
                Binding::buffer(weight),
                Binding::buffer(output),
                Binding::buffer(remainder),
                Binding::buffer(status),
                Binding::value(shape),
            ],
        )
    }

    fn normalize<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        input: &'a Buffer,
        weight: &'a Buffer,
        output: &'a Buffer,
        status: &'a DeviceBuffer<u32>,
        shape: &'a [u32; 4],
    ) -> Result<()> {
        self.run(
            batch,
            "norm",
            LANES * (shape[0] * shape[2]) as usize,
            LANES,
            &[
                Binding::buffer(input),
                Binding::buffer(weight),
                Binding::buffer(output),
                Binding::buffer(status),
                Binding::value(shape),
            ],
        )
    }

    fn residual<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        left: &'a Buffer,
        right: &'a Buffer,
        output: &'a Buffer,
        status: &'a DeviceBuffer<u32>,
        len: &'a u32,
    ) -> Result<()> {
        self.run(
            batch,
            "add",
            *len as usize,
            LANES,
            &[
                Binding::buffer(left),
                Binding::buffer(right),
                Binding::buffer(output),
                Binding::buffer(status),
                Binding::value(len),
            ],
        )
    }

    fn run<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        kernel: &str,
        grid: usize,
        group: usize,
        bindings: &[Binding<'a>],
    ) -> Result<()> {
        // The model validates every tensor shape and token index before
        // encoding. Each writer has an exclusive destination or atomic status.
        unsafe {
            batch.dispatch_unchecked(
                self.shaders.pipeline(kernel)?,
                bindings,
                Grid::linear(grid, group),
            )?;
        }
        Ok(())
    }
}
