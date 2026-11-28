use crate::*;

pub struct PublicEmbeddings<'a> {
    pub width: usize,
    pub tokens: &'a [i32],
    pub positions: Option<&'a [i32]>,
    pub segments: Option<&'a [i32]>,
}
pub struct Layer<'a> {
    pub attention: Attention<'a>,
    pub mlp: Mlp<'a>,
    pub attention_norm: NormalizationParameters<'a>,
    pub mlp_norm: NormalizationParameters<'a>,
}
pub enum Architecture<'a> {
    Encoder {
        embedding_norm: NormalizationParameters<'a>,
    },
    Decoder {
        final_norm: NormalizationParameters<'a>,
    },
}

pub struct Model<'a> {
    pub(crate) shape: Shape,
    pub(crate) bits: u32,
    pub(crate) embedding: PublicEmbeddings<'a>,
    pub(crate) layers: Vec<Layer<'a>>,
    pub(crate) head_norms: Vec<Option<[NormalizationParameters<'a>; 2]>>,
    pub(crate) gates: Vec<bool>,
    pub(crate) decoder: bool,
    pub(crate) norm: NormalizationParameters<'a>,
    pub(crate) key: Digest,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct LayerTrace {
    pub(crate) attention: AttentionTrace,
    pub(crate) mlp: Feed,
    pub(crate) after_attention: Residual,
    pub(crate) after_mlp: Residual,
}

#[derive(Clone, Copy)]
pub(crate) enum Target<'a> {
    Hidden(&'a [i32]),
    Top(&'a TopKConfig, &'a [Vec<Candidate>]),
}
pub(crate) struct Statement<'a> {
    pub(crate) ids: &'a [usize],
    pub(crate) segments: Option<&'a [usize]>,
    pub(crate) target: Target<'a>,
}

pub(crate) fn present<S: Transcript, T>(
    t: &mut S,
    value: Option<T>,
    append: impl FnOnce(&mut S, T),
) {
    t.append(&(value.is_some() as u64));
    if let Some(value) = value {
        append(t, value);
    }
}

pub(crate) fn integers(t: &mut impl Transcript, x: &[i32]) {
    t.append(&(x.len() as u64));
    let mut bytes = [0u8; 4096];
    for chunk in x.chunks(1024) {
        let bytes = &mut bytes[..4 * chunk.len()];
        for (dest, &v) in bytes.chunks_exact_mut(4).zip(chunk) {
            dest.copy_from_slice(&v.to_le_bytes());
        }
        t.append_bytes(bytes);
    }
}

impl<'a> Statement<'a> {
    pub(crate) fn hidden(
        ids: &'a [usize],
        segments: Option<&'a [usize]>,
        output: &'a [i32],
    ) -> Self {
        Self {
            ids,
            segments,
            target: Target::Hidden(output),
        }
    }
    pub(crate) fn top(ids: &'a [usize], cfg: &'a TopKConfig, output: &'a [Vec<Candidate>]) -> Self {
        Self {
            ids,
            segments: None,
            target: Target::Top(cfg, output),
        }
    }
    pub(crate) fn append(&self, t: &mut impl Transcript, key: &Digest, widths: &[u8]) {
        t.append_bytes(key);
        for &i in self.ids {
            t.append(&(i as u64));
        }
        present(t, self.segments, |t, segments| {
            for &i in segments {
                t.append(&(i as u64));
            }
        });
        match self.target {
            Target::Hidden(v) => {
                t.append(&0u64);
                integers(t, v);
            }
            Target::Top(cfg, candidates) => {
                t.append(&[
                    1,
                    cfg.positions.start as u64,
                    cfg.positions.end as u64,
                    cfg.k as u64,
                    cfg.rows_per_block as u64,
                    cfg.vocab_per_block as u64,
                ]);
                for c in candidates.iter().flatten() {
                    t.append(&[c.id as u64, c.logit as u64]);
                }
            }
        }
        t.append_bytes(widths);
        t.append(&(WINDOW as u64));
    }
}

impl<'a> Model<'a> {
    pub fn vocab_size(&self) -> usize {
        self.embedding.tokens.len() / self.shape.cols
    }
    pub fn new(
        rows: usize,
        bits: u8,
        embedding: PublicEmbeddings<'a>,
        layers: Vec<Layer<'a>>,
        arch: Architecture<'a>,
    ) -> Result<Self> {
        Self::with_heads(rows, bits, embedding, layers, arch, Vec::new())
    }
    pub(crate) fn with_heads(
        rows: usize,
        bits: u8,
        embedding: PublicEmbeddings<'a>,
        layers: Vec<Layer<'a>>,
        arch: Architecture<'a>,
        head_norms: Vec<Option<[NormalizationParameters<'a>; 2]>>,
    ) -> Result<Self> {
        let shape = Shape::new(rows, embedding.width)?;
        if bits > 15
            || layers.is_empty()
            || embedding.tokens.is_empty()
            || embedding.tokens.len() % shape.cols != 0
            || head_norms.len() > layers.len()
        {
            return Err("invalid model dimensions");
        }
        let (decoder, norm) = match arch {
            Architecture::Encoder { embedding_norm } => (false, embedding_norm),
            Architecture::Decoder { final_norm } => (true, final_norm),
        };
        if decoder && embedding.segments.is_some() {
            return Err("decoder does not use segment embeddings");
        }
        let bits = u32::from(bits);
        let gates = layers
            .iter()
            .map(|l| {
                decoder
                    && l.mlp
                        .gate
                        .is_some_and(|g| bounded_gate(l.mlp_norm, g, bits))
            })
            .collect();
        let mut model = Self {
            shape,
            bits,
            embedding,
            layers,
            head_norms,
            gates,
            decoder,
            norm,
            key: [0; 32],
        };
        for layer in &model.layers {
            if Shape::new(rows, layer.mlp.up.bias.len())?.vars() > 28
                || Shape::new(rows, layer.attention.output.bias.len())?.vars() > 28
            {
                return Err("sequence length exceeds BitZ witness column limit");
            }
            ActivationTable::new(layer.mlp.activation)?;
            Softmax::new(rows, layer.attention.mask, layer.attention.tables)?;
        }
        model.key = model.hash();
        Ok(model)
    }
    pub(crate) fn hash(&self) -> Digest {
        let tag = protocol_tag(b"atlas/transformer/model/v2");
        let mut t = prover_transcript::<Keccak>(&tag, b"");
        let norm = |t: &mut Writer, p: NormalizationParameters<'_>| {
            t.append(&[p.kind as u64, p.epsilon_variance_units as u64]);
            integers(t, p.gain);
            integers(t, p.bias);
        };
        let tensor = |t: &mut Writer, p: Projection<'_>| {
            integers(t, p.weights);
            integers(t, p.bias);
        };
        t.append(&[
            self.shape.rows as u64,
            self.shape.cols as u64,
            self.bits as u64,
            self.decoder as u64,
            self.layers.len() as u64,
        ]);
        let e = &self.embedding;
        for i in [Some(e.tokens), e.positions, e.segments] {
            integers(&mut t, i.unwrap_or_default());
        }
        norm(&mut t, self.norm);
        for (i, l) in self.layers.iter().enumerate() {
            norm(&mut t, l.attention_norm);
            norm(&mut t, l.mlp_norm);
            let a = &l.attention;
            t.append(&[
                a.mask as u64,
                a.factor as u64,
                a.tables.limit as u64,
                a.queries.len() as u64,
                a.groups.len() as u64,
            ]);
            for &p in a
                .queries
                .iter()
                .chain(a.groups.iter().flatten())
                .chain([&a.output])
            {
                tensor(&mut t, p);
            }
            integers(&mut t, a.tables.probabilities);
            integers(&mut t, a.tables.sums);
            present(&mut t, a.rotary, |t, r| {
                integers(t, r.cos);
                integers(t, r.sin);
            });
            present(
                &mut t,
                self.head_norms.get(i).copied().flatten(),
                |t, [q, k]| {
                    norm(t, q);
                    norm(t, k);
                },
            );
            let m = l.mlp;
            tensor(&mut t, m.up);
            tensor(&mut t, m.down);
            present(&mut t, m.gate, tensor);
            t.append(&(m.activation.lower as u64));
            integers(&mut t, m.activation.correction);
        }
        t.verifier_message_as(32, digest)
    }
    pub fn is_decoder(&self) -> bool {
        self.decoder
    }
    pub(crate) fn require_decoder(&self) -> Result<()> {
        self.decoder.then_some(()).ok_or("Top-K requires decoder")
    }
    pub fn cls<'b>(&self, output: &'b [i32]) -> Result<&'b [i32]> {
        if self.decoder || output.len() != self.shape.cells() {
            return Err("invalid encoder output");
        }
        Ok(&output[..self.shape.cols])
    }
    pub(crate) fn input(&self, tokens: &[usize], segments: Option<&[usize]>) -> Result<Vec<i32>> {
        let e = &self.embedding;
        if tokens.len() != self.shape.rows
            || segments.is_some_and(|s| s.len() != tokens.len() || e.segments.is_none())
        {
            return Err("invalid token sequence");
        }
        let cols = self.shape.cols;
        let row = |table: &'a [i32], i| {
            table
                .chunks_exact(cols)
                .nth(i)
                .ok_or("invalid embedding index")
        };
        let mut output = Vec::with_capacity(self.shape.cells());
        for (i, &id) in tokens.iter().enumerate() {
            let token = row(e.tokens, id)?;
            let position = e.positions.map(|p| row(p, i)).transpose()?;
            let segment = e
                .segments
                .map(|p| row(p, segments.map_or(0, |s| s[i])))
                .transpose()?;
            for (c, &v) in token.iter().enumerate() {
                let x = i64::from(v)
                    + position.map_or(0, |v| i64::from(v[c]))
                    + segment.map_or(0, |v| i64::from(v[c]));
                output.push(i32::try_from(x).map_err(|_| "embedding exceeds i32")?);
            }
        }
        Ok(output)
    }
    pub(crate) fn attention(&self, i: usize) -> AttentionPlan<'_> {
        AttentionPlan {
            p: &self.layers[i].attention,
            shape: self.shape,
            bits: self.bits,
            norm: self.head_norms.get(i).copied().flatten(),
        }
    }
    pub(crate) fn normalize(
        &self,
        a: &mut Advice,
        p: NormalizationParameters<'_>,
        x: Option<&[i32]>,
    ) -> Result<Normalized> {
        Normalized::record(a, self.shape, self.bits, p, x)
    }
    pub(crate) fn forward_layer(
        &self,
        i: usize,
        a: &mut Advice,
        x: Option<&[i32]>,
    ) -> Result<LayerTrace> {
        let p = &self.layers[i];
        let pre = |a: &mut Advice, n, x: Option<&[i32]>| {
            self.decoder.then(|| self.normalize(a, n, x)).transpose()
        };
        let norm = pre(a, p.attention_norm, x)?;
        let attention = self
            .attention(i)
            .record(a, norm.as_ref().map_or(x, Normalized::values))?;
        let after_attention =
            Residual::record(self, a, p.attention_norm, norm, x, &attention.output)?;
        let x = after_attention.values(self.decoder);
        let norm = pre(a, p.mlp_norm, x)?;
        let y = norm.as_ref().map_or(x, Normalized::values);
        let mlp = Feed::record(a, self.shape, self.bits, p.mlp, y, self.gates[i])?;
        let after_mlp = Residual::record(self, a, p.mlp_norm, norm, x, &mlp.output)?;
        Ok(LayerTrace {
            attention,
            mlp,
            after_attention,
            after_mlp,
        })
    }
    pub(crate) fn forward(
        &self,
        ids: &[usize],
        segments: Option<&[usize]>,
        prove: bool,
    ) -> Result<Run> {
        let input = self.input(ids, segments)?;
        let _span = tracing::info_span!("atlas forward").entered();
        let mut advice = Advice::new(prove)?;
        let x = prove.then_some(input.as_slice());
        let norm = (!self.decoder)
            .then(|| self.normalize(&mut advice, self.norm, x))
            .transpose()?;
        let file = (prove && self.layers.len() > 1 && self.shape.rows >= 128)
            .then(tempfile::tempfile)
            .transpose()
            .map_err(|_| "create layer file")?;
        let mut early = (file.is_some() && self.layers.len() > WINDOW && can_overlap())
            .then(|| EarlyCommit::new((rayon::current_num_threads() - 1).min(3)))
            .transpose()?;
        let (records, file) = std::thread::scope(|scope| -> Result<_> {
            let (send, writer) = if let Some(mut file) = file {
                let (send, jobs) = mpsc::sync_channel::<(Arc<Vec<i32>>, LayerTrace)>(0);
                let writer = scope.spawn(move || -> Result<_> {
                    let mut records = Vec::new();
                    for (hidden, layer) in jobs {
                        records.push(save_layer(&mut file, &hidden, &layer)?);
                    }
                    Ok((records, file))
                });
                (Some(send), Some(writer))
            } else {
                (None, None)
            };
            let mut records = Vec::with_capacity(self.layers.len());
            let mut hidden: Option<Arc<Vec<i32>>> = None;
            advice.cut();
            let trace = (|| {
                for i in 0..self.layers.len() {
                    let x = if let Some(hidden) = &hidden {
                        Some(hidden.as_slice())
                    } else if let Some(Saved::InMemory(layer)) = records.last() {
                        layer.after_mlp.values(self.decoder)
                    } else {
                        norm.as_ref().map_or(x, Normalized::values)
                    };
                    let mut layer = self.forward_layer(i, &mut advice, x)?;
                    if let Some(send) = send.as_ref().filter(|_| i + 1 < self.layers.len()) {
                        let values = Arc::new(layer.after_mlp.take(self.decoder));
                        tracing::info_span!("atlas trace writer wait")
                            .in_scope(|| send.send((values.clone(), layer)))
                            .map_err(|_| "layer writer stopped")?;
                        hidden = Some(values);
                    } else {
                        records.push(Saved::InMemory(Box::new(layer)));
                    }
                    advice.cut();
                    if let Some(early) = &mut early {
                        early.boundary(&mut advice, i + 1, self.layers.len())?;
                    }
                }
                Ok(())
            })();
            drop(send);
            if let Some(writer) = writer {
                let (mut saved, file) = tracing::info_span!("atlas trace writer drain")
                    .in_scope(|| writer.join())
                    .map_err(|_| "layer writer panicked")??;
                trace?;
                saved.extend(records);
                Ok((saved, Some(file)))
            } else {
                trace?;
                Ok((records, None))
            }
        })?;
        let norm = if let Some(norm) = norm {
            norm
        } else {
            let Saved::InMemory(layer) = records.last().unwrap() else {
                unreachable!()
            };
            self.normalize(&mut advice, self.norm, layer.after_mlp.values(true))?
        };
        let map = file
            .map(map_private_file)
            .transpose()
            .map_err(|_| "map layer file")?;
        Ok(Run {
            advice,
            early,
            input,
            norm,
            layers: records,
            map,
        })
    }
    pub(crate) fn top<'b>(&'b self, c: &'b TopKConfig) -> Result<Top<'b>> {
        Top::new(c, self.shape, self.embedding.tokens, self.bits)
    }
    pub fn prove_to(
        &self,
        ids: &[usize],
        segments: Option<&[usize]>,
        file: impl Write + Seek + Send,
    ) -> Result<Vec<i32>> {
        if self.decoder {
            return Err("decoder requires Top-K");
        }
        let mut run = self.forward(ids, segments, true)?;
        let last = run.layers.len() - 1;
        let output = run.output(last, false)?.unwrap().into_owned();
        let stmt = Statement::hidden(ids, segments, &output);
        self.write(stmt, &mut run, &[], Archive::new(file)?)?;
        Ok(output)
    }
    pub fn prove_top_k_to(
        &self,
        ids: &[usize],
        cfg: &TopKConfig,
        file: impl Write + Seek + Send,
    ) -> Result<Vec<Vec<Candidate>>> {
        self.require_decoder()?;
        let file = Archive::new(file)?;
        let top = self.top(cfg)?;
        let mut run = self.forward(ids, None, true)?;
        let (result, raw) = top.select(run.norm.values().unwrap())?;
        let bounds = top.record(&mut run.advice, &result, Some(&raw))?;
        drop(raw);
        self.write(Statement::top(ids, cfg, &result), &mut run, &bounds, file)?;
        Ok(result)
    }
    pub fn verify_from(
        &self,
        ids: &[usize],
        segments: Option<&[usize]>,
        output: &[i32],
        file: impl Read + Seek,
    ) -> Result<()> {
        self.cls(output)?;
        self.verify(Statement::hidden(ids, segments, output), file)
    }
    pub fn verify_top_k_from(
        &self,
        ids: &[usize],
        cfg: &TopKConfig,
        output: &[Vec<Candidate>],
        file: impl Read + Seek,
    ) -> Result<()> {
        self.require_decoder()?;
        self.verify(Statement::top(ids, cfg, output), file)
    }
}

pub(crate) struct Reverse<'a> {
    pub(crate) m: &'a Model<'a>,
    pub(crate) run: &'a Run,
    pub(crate) claims: Vec<Evaluation>,
    pub(crate) requests: Requests,
    pub(crate) next: Option<LayerTrace>,
    pub(crate) output: Option<Cow<'a, [i32]>>,
}
pub(crate) type Job<'a> = (usize, Digest, Reads<'a>, Requests);
pub(crate) type Prepared = (usize, Digest, WindowProof, Vec<Requests>);

impl<'a> Reverse<'a> {
    pub(crate) fn new(
        m: &'a Model<'a>,
        run: &'a Run,
        target: Target<'_>,
        bounds: &[TopBounds],
        io: &mut Channel<'_, '_>,
    ) -> Result<Self> {
        let mut requests = Vec::new();
        let claims = match target {
            Target::Hidden(x) => {
                let point = io.draw(m.shape.vars())?;
                vec![Evaluation {
                    value: m.shape.eval(x, &point),
                    point,
                }]
            }
            Target::Top(cfg, top) => {
                m.top(cfg)?
                    .reverse(io, &mut requests, bounds, top, run.norm.values())?
            }
        };
        let last = run.output(run.layers.len() - 1, m.decoder)?;
        let mut walk = Self {
            m,
            run,
            claims,
            requests,
            next: None,
            output: None,
        };
        if m.decoder {
            walk.norm(io, last.as_deref())?;
        } else {
            walk.output = last;
        }
        Ok(walk)
    }
    pub(crate) fn norm(&mut self, io: &mut Channel<'_, '_>, x: Option<&[i32]>) -> Result<()> {
        self.claims = vec![self.run.norm.reverse(
            io,
            &mut self.requests,
            self.m.norm,
            x,
            &self.claims,
            &[],
        )?];
        Ok(())
    }
    pub(crate) fn window(
        &mut self,
        io: &mut Channel<'_, '_>,
        plan: &Plan,
        i: usize,
    ) -> Result<Job<'a>> {
        let span = plan.windows[i].layers.clone();
        let mut reads = Vec::new();
        for layer in span.clone().rev() {
            self.layer(io, layer, &mut reads)?;
        }
        if span.start == 0 {
            if !self.m.decoder {
                self.norm(io, Some(&self.run.input))?;
            }
            if self
                .claims
                .iter()
                .any(|q| self.m.shape.eval(&self.run.input, &q.point) != q.value)
            {
                return Err("invalid public embedding evaluation");
            }
            tracing::info_span!("atlas chain end").in_scope(|| ());
        }
        io.append(&[span.start as u64, span.end as u64]);
        let key = io.key();
        let q = plan.split(i, &mut self.requests);
        if span.start == 0 && !self.requests.is_empty() {
            return Err("unused witness requests");
        }
        Ok((i, key, reads, q))
    }
    pub(crate) fn layer(
        &mut self,
        io: &mut Channel<'_, '_>,
        i: usize,
        reads: &mut Reads<'a>,
    ) -> Result<()> {
        let m = self.m;
        let run = self.run;
        let mut owned;
        let layer = match &run.layers[i] {
            Saved::InMemory(layer) => layer.as_ref(),
            Saved::OnDisk(_, offset) => {
                owned = self.next.take().map_or_else(|| run.read(*offset), Ok)?;
                if let Some(x) = self.output.take() {
                    owned.after_mlp.norm.values = Some(x.into_owned());
                }
                &owned
            }
        };
        self.next = std::thread::scope(|s| -> Result<_> {
            let prev = i.checked_sub(1);
            let next = match prev.map(|i| &run.layers[i]) {
                Some(Saved::OnDisk(_, at)) => Some(s.spawn(|| run.read(*at))),
                _ => None,
            };
            let previous = prev
                .map(|i| run.output(i, m.decoder))
                .transpose()?
                .flatten();
            let input = if i != 0 {
                previous.as_deref()
            } else if m.decoder {
                Some(run.input.as_slice())
            } else {
                run.norm.values()
            };
            let config = &m.layers[i];
            let claims = layer.after_mlp.reverse(
                io,
                &mut self.requests,
                m.decoder,
                config.mlp_norm,
                layer.after_attention.values(m.decoder),
                std::mem::take(&mut self.claims),
                |io, r, x, q| {
                    tracing::info_span!("atlas mlp reverse")
                        .in_scope(|| layer.mlp.reverse(io, r, reads, config.mlp, m.shape, x, q))
                },
            )?;
            self.claims = layer.after_attention.reverse(
                io,
                &mut self.requests,
                m.decoder,
                config.attention_norm,
                input,
                claims,
                |io, r, x, q| {
                    tracing::info_span!("atlas attention reverse")
                        .in_scope(|| m.attention(i).reverse(io, r, reads, &layer.attention, x, q))
                },
            )?;
            if !m.decoder {
                self.output = previous;
            }
            next.map(|job| job.join().map_err(|_| "layer prefetch failed")?)
                .transpose()
        })?;
        Ok(())
    }
}

pub(crate) fn lookup_window(
    plan: &Plan,
    a: &Advice,
    (i, key, reads, mut requests): Job<'_>,
) -> Result<Prepared> {
    let _span = tracing::info_span!("atlas lookup").entered();
    let tag = protocol_tag(LOOKUP);
    let mut t = prover_transcript::<Keccak>(&tag, &key);
    let mut m = Messages::default();
    finish_reads(&mut Channel::Send(&mut t, &mut m, a), reads, &mut requests)?;
    let key = t.verifier_message_as(32, digest);
    let window = WindowProof(m.0, m.1, t.narg_string().to_vec(), Vec::new());
    Ok((i, key, window, plan.group(i, requests)?))
}

pub(crate) fn open_window<W: Write + Seek>(
    plan: &Plan,
    a: &Advice,
    roots: &[Digest],
    file: &mut Archive<W>,
    chain_finished: &AtomicBool,
    (i, key, mut proof, requests): Prepared,
) -> Result<(WindowProof, Digest)> {
    let _span = tracing::info_span!("atlas open").entered();
    let tag = protocol_tag(OPENING);
    let mut t = prover_transcript::<Keccak>(&tag, &key);
    let window = &plan.windows[i];
    window.prove(
        a,
        &roots[window.roots.clone()],
        requests,
        &mut t,
        chain_finished,
        |proof| {
            tracing::info_span!("atlas group complete").in_scope(|| ());
            tracing::info_span!("atlas bitz write").in_scope(|| file.write(&proof))
        },
    )?;
    proof.3 = t.narg_string().to_vec();
    Ok((proof, t.verifier_message_as(32, digest)))
}

impl Model<'_> {
    pub(crate) fn write(
        &self,
        stmt: Statement<'_>,
        run: &mut Run,
        bounds: &[TopBounds],
        mut file: Archive<impl Write + Seek + Send>,
    ) -> Result<()> {
        let tag = protocol_tag(TRANSFORMER);
        let mut t = prover_transcript::<Keccak>(&tag, b"");
        let widths = run.advice.widths();
        let plan = Plan::new(&run.advice)?;
        stmt.append(&mut t, &self.key, &widths);
        let mut roots = Vec::with_capacity(plan.roots);
        tracing::info_span!("atlas commit").in_scope(|| {
            run.advice.seal()?;
            let mut early = run
                .early
                .take()
                .map(|mut worker| worker.join(EarlyCommit::FINISHING))
                .transpose()?
                .unwrap_or_default();
            for w in &plan.windows {
                let window = if let Some(roots) = early.remove(&w.layers.start) {
                    if roots.len() != w.groups.len() {
                        return Err("wrong number of initial commitments");
                    }
                    roots
                } else {
                    w.groups
                        .iter()
                        .map(|g| g.commit(&run.advice).map(|c| c.root))
                        .collect::<Result<Vec<_>>>()?
                };
                for root in window {
                    t.append_bytes(&root);
                    roots.push(root);
                }
            }
            Ok(())
        })?;
        let advice = &run.advice;
        let mut m = Messages::default();
        let mut io = Channel::Send(&mut t, &mut m, advice);
        let _span = tracing::info_span!("atlas reduce").entered();
        let mut reverse = Reverse::new(self, run, stmt.target, bounds, &mut io)?;
        let mut roots_after = Vec::with_capacity(plan.windows.len());
        let mut append = |io: &mut Channel<'_, '_>, (proof, root)| {
            if let Channel::Send(_, m, _) = io {
                m.2.push(proof);
            }
            roots_after.push(root);
        };
        let plan = &plan;
        let lookup = |j| lookup_window(plan, advice, j);
        let chain_finished = AtomicBool::new(false);
        let mut open = |j| open_window(plan, advice, &roots, &mut file, &chain_finished, j);
        if plan.windows.len() > 1 && can_overlap() {
            std::thread::scope(|s| -> Result<()> {
                let (submit, jobs) = mpsc::sync_channel(1);
                let (provide, ready) = mpsc::sync_channel::<Result<Prepared>>(0);
                let (send, done) = mpsc::channel();
                s.spawn(move || {
                    for j in jobs {
                        if provide.send(lookup(j)).is_err() {
                            break;
                        }
                    }
                });
                s.spawn(move || {
                    for p in ready {
                        let result = p.and_then(&mut open);
                        let fail = result.is_err();
                        if send.send(result).is_err() || fail {
                            break;
                        }
                    }
                });
                for i in 0..plan.windows.len() {
                    let job = reverse.window(&mut io, plan, i)?;
                    if i + 1 == plan.windows.len() {
                        chain_finished.store(true, Ordering::Relaxed);
                    }
                    for result in done.try_iter() {
                        append(&mut io, result?);
                    }
                    if tracing::info_span!("atlas pipeline backpressure")
                        .in_scope(|| submit.send(job))
                        .is_err()
                    {
                        return Err(done
                            .recv()
                            .ok()
                            .and_then(Result::err)
                            .unwrap_or("Lookup worker stopped"));
                    }
                }
                drop(submit);
                for result in done {
                    append(&mut io, result?);
                }
                Ok(())
            })?;
        } else {
            for i in 0..plan.windows.len() {
                let job = reverse.window(&mut io, plan, i)?;
                append(&mut io, open(lookup(job)?)?);
            }
        }
        drop(_span);
        if roots_after.len() != plan.windows.len() {
            return Err("incomplete opening pipeline");
        }
        for root in roots_after {
            io.append(&root);
        }
        file.end(&Header {
            widths,
            messages: m,
            transcript: t.narg_string().to_vec(),
            roots,
        })
    }
    pub(crate) fn verify(&self, stmt: Statement<'_>, file: impl Read + Seek) -> Result<()> {
        let mut run = self.forward(stmt.ids, stmt.segments, false)?;
        let bounds = match stmt.target {
            Target::Top(cfg, out) => self.top(cfg)?.record(&mut run.advice, out, None)?,
            _ => Vec::new(),
        };
        let (header, mut proofs) = footer(file, &mut run.advice)?;
        let plan = Plan::new(&run.advice)?;
        if header.roots.len() != plan.roots {
            return Err("invalid number of commitments");
        }
        let tag = protocol_tag(TRANSFORMER);
        let mut t = verifier_transcript::<Keccak>(&tag, b"", &header.transcript);
        stmt.append(&mut t, &self.key, &header.widths);
        for root in &header.roots {
            t.append_bytes(root);
        }
        let messages = &header.messages;
        let mut io = Channel::Check(&mut t, messages.0.cursor(&messages.1, &messages.2));
        let mut reverse = Reverse::new(self, &run, stmt.target, &bounds, &mut io)?;
        let mut after = Vec::with_capacity(plan.windows.len());
        let lookup = protocol_tag(LOOKUP);
        let pcs = protocol_tag(OPENING);
        for (i, window) in plan.windows.iter().enumerate() {
            let (_, key, reads, mut requests) = reverse.window(&mut io, &plan, i)?;
            let Channel::Check(_, (_, _, _, ws)) = &mut io else {
                unreachable!()
            };
            let WindowProof(tape, forks, bytes, bitz) = &take(ws, 1)?[0];
            let mut l = verifier_transcript::<Keccak>(&lookup, &key, bytes);
            let mut child = Channel::Check(&mut l, tape.cursor(forks, &[]));
            finish_reads(&mut child, reads, &mut requests)?;
            child.used()?;
            let key = l.verifier_message_as(32, digest);
            l.check_eof().map_err(|_| "extra Lookup transcript")?;
            let mut p = verifier_transcript::<Keccak>(&pcs, &key, bitz);
            let roots = &header.roots[window.roots.clone()];
            for ((g, &root), q) in window
                .groups
                .iter()
                .zip(roots)
                .zip(plan.group(i, requests)?)
            {
                g.verify(root, q, decode(&mut proofs)?, &mut p)?;
            }
            after.push(p.verifier_message_as(32, digest));
            p.check_eof().map_err(|_| "extra BitZ transcript")?;
        }
        for r in after {
            io.append(&r);
        }
        io.used()?;
        if proofs.limit() != 0 {
            return Err("extra opening proofs");
        }
        t.check_eof().map_err(|_| "extra proof transcript")
    }
}

#[cfg(feature = "safetensors-weights")]
pub(crate) mod gpt2;

#[cfg(feature = "safetensors-weights")]
pub(crate) mod bert;

#[cfg(feature = "safetensors-weights")]
pub(crate) mod qwen2;

#[cfg(feature = "safetensors-weights")]
pub(crate) mod qwen3;

#[cfg(feature = "safetensors-weights")]
mod definitions {
    use super::*;
    #[derive(Copy, Clone, PartialEq, Eq)]
    pub(crate) enum Family {
        Gpt,
        Bert,
        Qwen2,
        Qwen3,
    }

    pub(crate) struct Names {
        pub(crate) prefix: &'static str,
        pub(crate) embeddings: [&'static str; 3],
        pub(crate) head: &'static str,
        pub(crate) blocks: &'static str,
        pub(crate) qkv: [&'static str; 3],
        pub(crate) output: &'static str,
        pub(crate) feed: [&'static str; 2],
        pub(crate) norm: [&'static str; 2],
    }

    pub(crate) struct Definition {
        pub(crate) family: Family,
        pub(crate) names: Names,
        pub(crate) activation: &'static str,
        pub(crate) epsilon_key: &'static str,
        pub(crate) normalization: NormalizationKind,
        pub(crate) mask: SoftmaxMask,
        pub(crate) encoder: bool,
        pub(crate) gated: bool,
        pub(crate) head_normalization: bool,
    }
}
#[cfg(feature = "safetensors-weights")]
pub(crate) use definitions::*;
