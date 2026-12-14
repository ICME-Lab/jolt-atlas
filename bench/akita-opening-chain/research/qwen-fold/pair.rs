//! Two separate application reductions, one Akita opening. Each reader
//! only receives their own local view and the sibling branch (I0106).
use super::*;
use akita_error::AkitaError;
use akita_transcript::{ChallengeCodec, ProtocolContextRecord};
use spongefish::{Encoding, FromNarg};
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, Sender};

const SESSION: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/aligned-pair/v1";
const PIN: &str = "bd2faec61cfc3e74dd72ba76e2954f0266489c5d9fd2ed91ae9abb3adad832fc";
const BUNDLE: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/bundle/v1";
const BUNDLE_PIN: &str = "1e2ec9507c6b0e5f2e9a518ae671a3e1597f6848440dd91b8026cb8560a9c8f9";
const PATH_BYTES: usize = 25 * 32;
const DUO: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/duo/v1";
const DUO_PIN: &str = "7cd716e05dc4713c2b88a982c748b2fdfe3e2a010feff5fa1bf2a3103e156336";
fn side_bytes(width: usize) -> usize {
    PATH_BYTES + (10 + width) * 16
}
type Hash = [u8; 32];
type Wire = (Sender<Hash>, Receiver<Hash>);
type A<T> = std::result::Result<T, AkitaError>;

fn invalid() -> AkitaError {
    AkitaError::InvalidProof
}

// Each branch has 24 roots taken AFTER an adaptive message, and one
// final seal for all local messages including the independent tail.
// Slot, stage and order are explicit. A verifier never trusts a supplied
// local evaluation, a supplied prefix, or a supplied challenge.
struct Linked<C> {
    local: C,
    session: &'static [u8],
    slot: usize,
    site: Hash,
    last: Hash,
    i: usize,
    wire: Option<Wire>,
    path: Vec<u8>,
}
impl<C: ProofChannel> Linked<C> {
    fn new(session: &'static [u8], local: C, slot: usize, wire: Option<Wire>, path: Vec<u8>) -> Self {
        Self {
            local,
            session,
            slot,
            site: [0; 32],
            last: [0; 32],
            i: 0,
            wire,
            path,
        }
    }
    fn join(&mut self) -> A<Hash> {
        let expected = match self.i {
            0..10 => site(4, self.i + 2),
            10..24 => site(1, self.i - 10),
            24 => site(5, 0),
            _ => return Err(invalid()),
        };
        if self.site != expected.to_bytes() {
            return Err(invalid());
        }
        let seal: Hash = self
            .local
            .challenge_message(32, |s| s.try_into().map_err(|_| invalid()))?;
        let mine = digest(&[self.session, b"leaf", &[self.slot as u8], &self.site, &seal]);
        let peer: Hash = if let Some((tx, rx)) = &self.wire {
            tx.send(mine).map_err(|_| invalid())?;
            let sibling = rx.recv().map_err(|_| invalid())?;
            self.path.extend(sibling);
            sibling
        } else {
            self.path
                .get(self.i * 32..self.i * 32 + 32)
                .ok_or_else(invalid)?
                .try_into()
                .unwrap()
        };
        let (l, r) = if self.slot == 0 {
            (mine, peer)
        } else {
            (peer, mine)
        };
        self.last = digest(&[self.session, b"node", &self.last, &self.site, &l, &r]);
        self.local.public(&self.last);
        self.i += 1;
        Ok(self.last)
    }
    fn finish(&mut self) -> A<Hash> {
        if self.i != 24 {
            return Err(invalid());
        }
        self.site = site(5, 0).to_bytes();
        let root = self.join()?;
        if self.path.len() != PATH_BYTES {
            return Err(invalid());
        }
        Ok(root)
    }
}
impl<C: ProofChannel> ProofChannel for Linked<C> {
    fn context(&mut self, record: ProtocolContextRecord) {
        self.site = record.site_id;
        self.local.context(record)
    }
    fn public(&mut self, s: &[u8]) {
        self.local.public(s)
    }
    fn exchange<T: Encoding + FromNarg + Copy>(&mut self, v: &mut [T]) -> A<()> {
        self.local.exchange(v)
    }
    fn challenges<X: ChallengeCodec>(&mut self, n: usize) -> A<Vec<X>> {
        if (2..12).any(|j| self.site == site(4, j).to_bytes())
            || (0..14).any(|j| self.site == site(1, j).to_bytes())
        {
            if n != 1 {
                return Err(invalid());
            }
            let root = self.join()?;
            let mut common = new_prover_channel(SESSION);
            common.public(&root);
            self.local.guard(common.challenges(n))
        } else {
            self.local.challenges(n)
        }
    }
    fn challenge_message<T>(&mut self, len: usize, f: impl FnOnce(&[u8]) -> A<T>) -> A<T> {
        self.local.challenge_message(len, f)
    }
    fn guard<T>(&mut self, r: A<T>) -> A<T> {
        self.local.guard(r)
    }
}

fn append_peer(nw: usize, branch: &mut Vec<u8>, other: &Evaluations) {
    for x in other[nw].0[14..].iter().chain(other[nw..].iter().map(|(_, y)| y)) {
        for c in &x.coeffs {
            branch.extend(c.to_canonical_u64().to_le_bytes())
        }
    }
}
fn statement(
    nw: usize,
    width: usize,
    slot: usize,
    mut local: Evaluations,
    branch: &[u8],
) -> Result<Evaluations> {
    if branch.len() != side_bytes(width) || local.len() != nw + width {
        return Err("pair shape".into());
    }
    let tail = branch[PATH_BYTES..].as_chunks::<8>().0;
    let coords: Vec<_> = tail.iter().map(|&b| u64::from_le_bytes(b)).collect();
    if coords.iter().any(|&x| x >= u64::MAX - 58) {
        return Err("noncanonical peer coordinate".into());
    }
    let values: Vec<_> = coords
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[a, b]| E::new(F::from_u64(a), F::from_u64(b)))
        .collect();
    let u = &local[nw].0;
    if local[nw..].iter().any(|(x, _)| x != u) {
        return Err("inconsistent local points".into());
    }
    let peer = [&u[..14], &values[..10]].concat();
    let peer_claims = values[10..].iter().map(|v| (peer.clone(), *v));
    let start = if slot == 0 { nw + width } else { nw };
    local.splice(start..start, peer_claims);
    for (i, (p, _)) in local.iter_mut().enumerate() {
        *p = aligned::permute(i, p, nw + 2 * width);
    }
    Ok(local)
}

// Each evaluation vector uses the public order of its committed columns.
fn group_points(v: Evaluations, nw: usize, width: usize) -> Result<Vec<(Vec<E>, Vec<E>)>> {
    if v.len() != nw + 2 * width {
        return Err("paired evaluations".into());
    }
    if nw == columns::NW {
        Ok(vec![
            columns::claims(&v[..nw])?,
            columns::claims(&v[nw..nw + width])?,
            columns::claims(&v[nw + width..])?,
        ])
    } else {
        Ok(v.into_iter().map(|(p, y)| (p, vec![y])).collect())
    }
}

struct View {
    root: Hash,
    path: Vec<u8>,
    red: Vec<u8>,
    ends: Evaluations,
}
struct Client {
    req: Vec<u8>,
    hints: Vec<u8>,
    cells: Vec<Arc<Slab>>,
}

pub(super) fn run(kind: Mode) -> Result<()> {
    let compact = matches!(kind, Mode::Bundle | Mode::Duo);
    let width = kind.width();
    let (session, pin, catalog_file, nw, anchors) = if kind.paired() {
        (DUO, columns::pick(true, DUO_PIN)?, "bundle.akita", columns::NW, 1)
    } else if compact {
        (BUNDLE, BUNDLE_PIN, "bundle.akita", columns::NW, 1)
    } else {
        (SESSION, PIN, "pair.akita", SHARDS, SHARDS)
    };
    let total = nw + 2 * width;
    let bind = |slot: usize, req: &[u8], hints: &[u8], bits: &[u8]| {
        digest(&[session, pin.as_bytes(), &[slot as u8], req, hints, bits])
    };
    let args: Vec<_> = std::env::args().collect();
    if args[1] == "plan" {
        return if compact {
            columns::make(true, width)
        } else {
            plan(14, catalog_file)
        };
    }
    let cat = fs::read(catalog_file)?;
    let model = fs::read("model")?;
    let reg = fs::read("registered")?;
    if fingerprint(session, &cat, &model, &reg) != pin {
        return Err("wrong pair registration".into());
    }
    let scheme =
        AkitaCommitmentScheme::<Cfg>::new(TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&cat, CHUNKS)?);
    let row = scheme.schedules().rows().next().ok_or("schedule")?;
    let profiles = row.profiles();
    let setup = scheme.setup_prover(VARS, total)?;
    if args.len() != 5 {
        return Err("expected prove pair DIR0 DIR1 or verify pair REQUEST SLOT".into());
    }
    if args[1] == "verify" {
        let slot = match args[4].as_str() {
            "0" => 0,
            "1" => 1,
            _ => return Err("expected slot 0 or 1".into()),
        };
        let req = fs::read(&args[3])?;
        let bits = fs::read("bits")?;
        let groups = parse_groups(&reg, &bits, profiles, anchors)?;
        let hints = fs::read("hints")?;
        let red = fs::read("reduction")?;
        let branch = fs::read("branch")?;
        if branch.len() != side_bytes(width) {
            return Err("branch length".into());
        }
        let mut ch = Linked::new(
            session,
            new_verifier_channel(session, &red),
            slot,
            None,
            branch[..PATH_BYTES].to_vec(),
        );
        let local = reduce_all(
            &mut ch,
            &bind(slot, &req, &hints, &bits),
            &model,
            &req,
            &hints,
            kind,
            None,
        )?;
        let root = ch.finish()?;
        ch.local.check_eof()?;
        let claims = group_points(statement(nw, width, slot, local, &branch)?, nw, width)?
            .into_iter()
            .zip(&groups)
            .map(|((p, y), g)| PolynomialGroupClaims::new(p, y, g))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
        let v = scheme.verifier(scheme.setup_verifier(&setup)?)?;
        v.batched_verify(
            &fs::read("opening")?,
            &root,
            st,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )?;
        let n = u32::from_le_bytes(req[4..8].try_into()?);
        println!(
            "slot {slot} verified {n} predictions through first EOS, 28 layers, {} Akita groups",
            groups.len()
        );
        return Ok(());
    }
    if args[1] != "prove" {
        return Err("expected plan, prove or verify".into());
    }
    if std::env::var_os("AKITA_PROBE_DIR").is_some() {
        return Err("pair does not export single-request snapshots".into());
    }
    let cache = aligned::Cache::new(true, total)?.ok_or("expected aligned cache")?;
    if cache.resident.is_none() {
        return Err("two-client proving uses AKITA_RESIDENT=1".into());
    }
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let wc = TrustedScheduleCatalog::<W>::from_artifact_bytes(&fs::read("matrix.akita")?, CHUNKS)?;
    let dc = TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&fs::read("digit.akita")?, CHUNKS)?;
    let mut groups = vec![];
    let mut handles = vec![];
    let mut registered = vec![];
    if compact {
        let src = columns::weights(&backend, Some(&cache))?;
        let com = backend.commit(&wc, &src, GroupContext::explicit(&profiles.precommitteds[0]))?;
        registered.extend(coeff(&com.committed_group));
        groups.push(com.committed_group);
        handles.push(com.private_handle);
    } else {
        rows::load(&mut |i, w| {
            let src = aligned::import_weight(&backend, aligned::weights(w), i, Some(&cache))?;
            let com = backend.commit(&wc, &src, GroupContext::explicit(&profiles.precommitteds[i]))?;
            registered.extend(coeff(&com.committed_group));
            groups.push(com.committed_group);
            handles.push(com.private_handle);
            Ok(())
        })?;
    }
    if registered != reg {
        return Err("weights differ from registration".into());
    }
    let mut bits = vec![];
    let mut clients = vec![];
    let mut clock = columns::Clock::start();
    for (slot, dir) in args[3..].iter().enumerate() {
        let dir = Path::new(dir);
        let mut input = fs::File::open(dir.join("digits.i8"))?;
        let cells = (0..width)
            .map(|_| Slab::load(&mut input, false))
            .collect::<Result<Vec<_>>>()?;
        let count = if compact { 1 } else { 7 };
        for (j, cell) in cells.iter().enumerate().take(count) {
            let k = anchors + slot * count + j;
            let (catalog, profile) = if k == profiles.precommitteds.len() {
                (scheme.schedules(), &profiles.final_group)
            } else {
                (&dc, &profiles.precommitteds[k])
            };
            let src = if compact {
                columns::digits(&backend, Some(&cache), &cells, width * slot, total)?
            } else {
                let poly = aligned::digit(k, total, cell.clone())?;
                aligned::import(&backend, poly, k, Some(&cache))?
            };
            let com = backend.commit(catalog, &src, GroupContext::explicit(profile))?;
            bits.extend(coeff(&com.committed_group));
            groups.push(com.committed_group);
            handles.push(com.private_handle);
        }
        if input.read(&mut [0])? != 0 {
            return Err("trailing digit source".into());
        }
        clients.push(Client {
            req: fs::read(dir.join("request"))?,
            hints: fs::read(dir.join("hints"))?,
            cells,
        });
    }
    clock.step("both_inputs", 0);
    let shared = rows::Shared::new(compact);
    let reduce = |slot: usize, wire: Wire| -> Result<View> {
        let c = &clients[slot];
        let mut ch = Linked::new(session, new_prover_channel(session), slot, Some(wire), vec![]);
        let raw = Raw {
            retained: hold::Retained::default(),
            ready: true,
            cells: &c.cells,
            cache: Some(&cache),
            shared: Some(&shared),
            offset: slot * width,
            retain: &mut |_, _| Err("unexpected second registration".into()),
        };
        let ends = reduce_all(
            &mut ch,
            &bind(slot, &c.req, &c.hints, &bits),
            &model,
            &c.req,
            &c.hints,
            kind,
            Some(raw),
        )?;
        let root = ch.finish()?;
        Ok(View {
            root,
            path: ch.path,
            red: ch.local.narg_string().to_vec(),
            ends,
        })
    };
    let (a, b) = channel();
    let (c, d) = channel();
    // Dropping either wire disconnects the peer on every error path.
    let (x, y) = std::thread::scope(|s| {
        let second = s.spawn(|| reduce(1, (c, b)).map_err(|e| e.to_string()));
        let first = reduce(0, (a, d));
        (first, second.join())
    });
    drop(shared);
    let (mut x, mut y) = (x?, y.map_err(|_| "peer failed")??);
    if x.root != y.root || x.ends[..nw] != y.ends[..nw] {
        return Err("shared weights or root disagree".into());
    }
    clock.step("both_applications", 0);
    append_peer(nw, &mut x.path, &y.ends);
    append_peer(nw, &mut y.path, &x.ends);
    let evals = statement(nw, width, 0, x.ends, &x.path)?;
    if evals != statement(nw, width, 1, y.ends, &y.path)? {
        return Err("pair views disagree".into());
    }
    let claims = group_points(evals, nw, width)?
        .into_iter()
        .zip(groups)
        .map(|((p, y), g)| PolynomialGroupClaims::new(p, y, g))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let sel = SelectedProverOpeningData::from_committed_claims::<Cfg>(
        OpeningClaims::from_groups(claims)?,
        handles,
        scheme.schedules(),
    )?;
    clock.step("claims", 0);
    let pcs = scheme.batched_prove(&setup, sel, &backend, &x.root, BasisMode::Lagrange)?;
    cache.finish()?;
    clock.step("opening", 0);
    for (slot, (path, red)) in [(x.path, x.red), (y.path, y.red)].into_iter().enumerate() {
        let dir = Path::new(if slot == 0 { "left" } else { "right" });
        fs::create_dir_all(dir)?;
        let client = &clients[slot];
        for (k, s) in [
            ("model", &model),
            ("registered", &reg),
            (catalog_file, &cat),
            ("request", &client.req),
            ("hints", &client.hints),
            ("bits", &bits),
            ("reduction", &red),
            ("branch", &path),
            ("opening", &pcs),
        ] {
            fs::write(dir.join(k), s)?
        }
        let core = bits.len() + red.len() + path.len() + pcs.len();
        println!("slot {slot} both commitments {} reduction {} branch {} opening {} core {core} bridges {} proof bytes {}",
          bits.len(),red.len(),path.len(),pcs.len(),client.hints.len(),core+client.hints.len());
    }
    clock.step("write", 0);
    Ok(())
}
