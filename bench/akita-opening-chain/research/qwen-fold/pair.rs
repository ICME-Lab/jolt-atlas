//! Two separate application reductions, one Akita opening. Each reader
//! only receives their own local view and the sibling branch (I106).
use super::*;
use akita_error::AkitaError;
use akita_transcript::{ChallengeCodec, ProtocolContextRecord};
use spongefish::{Encoding, FromNarg};
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, Sender};

const SESSION: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/aligned-pair/v1";
const PIN: &str = "bd2faec61cfc3e74dd72ba76e2954f0266489c5d9fd2ed91ae9abb3adad832fc";
const GROUPS: usize = SHARDS + 14;
const PATH_BYTES: usize = 25 * 32;
const SIDE_BYTES: usize = PATH_BYTES + 17 * 16;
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
    slot: usize,
    site: Hash,
    last: Hash,
    i: usize,
    wire: Option<Wire>,
    path: Vec<u8>,
}
impl<C: ProofChannel> Linked<C> {
    fn new(local: C, slot: usize, wire: Option<Wire>, path: Vec<u8>) -> Self {
        Self {
            local,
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
        let mine = digest(&[SESSION, b"leaf", &[self.slot as u8], &self.site, &seal]);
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
        self.last = digest(&[SESSION, b"node", &self.last, &self.site, &l, &r]);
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

fn bind(slot: usize, req: &[u8], hints: &[u8], bits: &[u8]) -> Hash {
    digest(&[SESSION, PIN.as_bytes(), &[slot as u8], req, hints, bits])
}
fn append_peer(branch: &mut Vec<u8>, other: &Evaluations) {
    for x in other[SHARDS].0[14..]
        .iter()
        .chain(other[SHARDS..].iter().map(|(_, y)| y))
    {
        for c in &x.coeffs {
            branch.extend(c.to_canonical_u64().to_le_bytes())
        }
    }
}
fn statement(slot: usize, mut local: Evaluations, branch: &[u8]) -> Result<Evaluations> {
    if branch.len() != SIDE_BYTES || local.len() != SHARDS + 7 {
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
    let u = &local[SHARDS].0;
    if local[SHARDS..].iter().any(|(x, _)| x != u) {
        return Err("inconsistent local points".into());
    }
    let peer = [&u[..14], &values[..10]].concat();
    let peer_claims = values[10..].iter().map(|v| (peer.clone(), *v));
    let start = if slot == 0 { SHARDS + 7 } else { SHARDS };
    local.splice(start..start, peer_claims);
    for (i, (p, _)) in local.iter_mut().enumerate() {
        *p = aligned::permute(i, p, GROUPS);
    }
    Ok(local)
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

pub(super) fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args[1] == "plan" {
        return plan(14, "pair.akita");
    }
    let cat = fs::read("pair.akita")?;
    let model = fs::read("model")?;
    let reg = fs::read("registered")?;
    if fingerprint(SESSION, &cat, &model, &reg) != PIN {
        return Err("wrong pair registration".into());
    }
    let scheme =
        AkitaCommitmentScheme::<Cfg>::new(TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&cat, CHUNKS)?);
    let row = scheme.schedules().rows().next().ok_or("schedule")?;
    let profiles = row.profiles();
    let setup = scheme.setup_prover(VARS, GROUPS)?;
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
        let groups = parse_groups(&reg, &bits, profiles)?;
        let hints = fs::read("hints")?;
        let red = fs::read("reduction")?;
        let branch = fs::read("branch")?;
        if branch.len() != SIDE_BYTES {
            return Err("branch length".into());
        }
        let mut ch = Linked::new(
            new_verifier_channel(SESSION, &red),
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
            Mode::Pair,
            None,
        )?;
        let root = ch.finish()?;
        ch.local.check_eof()?;
        let claims = statement(slot, local, &branch)?
            .into_iter()
            .zip(&groups)
            .map(|((p, y), g)| PolynomialGroupClaims::new(p, vec![y], g))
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
        println!("slot {slot} verified {n} predictions through first EOS, 28 layers, 52 Akita groups");
        return Ok(());
    }
    if args[1] != "prove" {
        return Err("expected plan, prove or verify".into());
    }
    if std::env::var_os("AKITA_PROBE_DIR").is_some() {
        return Err("pair does not export single-request snapshots".into());
    }
    let cache = aligned::Cache::new(true, GROUPS)?.ok_or("expected aligned cache")?;
    if cache.resident.is_none() {
        return Err("pair proving uses AKITA_RESIDENT=1".into());
    }
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let wc = TrustedScheduleCatalog::<W>::from_artifact_bytes(&fs::read("matrix.akita")?, CHUNKS)?;
    let dc = TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&fs::read("digit.akita")?, CHUNKS)?;
    let mut groups = vec![];
    let mut handles = vec![];
    let mut registered = vec![];
    rows::load(&mut |i, w| {
        let src = aligned::import_weight(&backend, aligned::weights(w), i, Some(&cache))?;
        let com = backend.commit(&wc, &src, GroupContext::explicit(&profiles.precommitteds[i]))?;
        registered.extend(coeff(&com.committed_group));
        groups.push(com.committed_group);
        handles.push(com.private_handle);
        Ok(())
    })?;
    if registered != reg {
        return Err("weights differ from registration".into());
    }
    let mut bits = vec![];
    let mut clients = vec![];
    for (slot, dir) in args[3..].iter().enumerate() {
        let dir = Path::new(dir);
        let mut input = fs::File::open(dir.join("digits.i8"))?;
        let mut cells = vec![];
        for j in 0..7 {
            let i = SHARDS + 7 * slot + j;
            let slab = Slab::load(&mut input, false)?;
            let (catalog, profile) = if i + 1 == GROUPS {
                (scheme.schedules(), &profiles.final_group)
            } else {
                (&dc, &profiles.precommitteds[i])
            };
            let poly = aligned::digit(i, GROUPS, slab.clone())?;
            let src = aligned::import(&backend, poly, i, Some(&cache))?;
            let com = backend.commit(catalog, &src, GroupContext::explicit(profile))?;
            bits.extend(coeff(&com.committed_group));
            cells.push(slab);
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
    let shared = rows::Shared::new();
    let reduce = |slot: usize, wire: Wire| -> Result<View> {
        let c = &clients[slot];
        let mut ch = Linked::new(new_prover_channel(SESSION), slot, Some(wire), vec![]);
        let raw = Raw {
            ready: true,
            cells: &c.cells,
            cache: Some(&cache),
            shared: Some(&shared),
            offset: slot * 7,
            retain: &mut |_, _| Err("unexpected second registration".into()),
        };
        let ends = reduce_all(
            &mut ch,
            &bind(slot, &c.req, &c.hints, &bits),
            &model,
            &c.req,
            &c.hints,
            Mode::Pair,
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
    if x.root != y.root || x.ends[..SHARDS] != y.ends[..SHARDS] {
        return Err("shared weights or root disagree".into());
    }
    append_peer(&mut x.path, &y.ends);
    append_peer(&mut y.path, &x.ends);
    let evals = statement(0, x.ends, &x.path)?;
    if evals != statement(1, y.ends, &y.path)? {
        return Err("pair views disagree".into());
    }
    let claims = evals
        .into_iter()
        .zip(groups)
        .map(|((p, y), g)| PolynomialGroupClaims::new(p, vec![y], g))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let sel = SelectedProverOpeningData::from_committed_claims::<Cfg>(
        OpeningClaims::from_groups(claims)?,
        handles,
        scheme.schedules(),
    )?;
    let pcs = scheme.batched_prove(&setup, sel, &backend, &x.root, BasisMode::Lagrange)?;
    cache.finish()?;
    for (slot, (path, red)) in [(x.path, x.red), (y.path, y.red)].into_iter().enumerate() {
        let dir = Path::new(if slot == 0 { "left" } else { "right" });
        fs::create_dir_all(dir)?;
        let client = &clients[slot];
        for (k, s) in [
            ("model", &model),
            ("registered", &reg),
            ("pair.akita", &cat),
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
    Ok(())
}
