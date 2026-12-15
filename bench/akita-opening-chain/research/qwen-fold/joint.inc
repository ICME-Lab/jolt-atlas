// I0171. The only admissible batches keep independent public commitments
// in the order [weights, digits,] attention, high corrections, [late table,] state.
const JOINT_TAG: &[u8] = b"atlas/qwen3-q10/grouped-root/v1";
type Host = Arc<CpuBackend<F, E>>;
type Produced = akita_cpu_backend::CommitOutput<F, E>;
type Openings<T> = Vec<(T, SlotPoint)>;
pub(super) struct Batch {
    judge: AkitaCommitmentScheme<Coef>,
    setup: Material,
    host: Option<Host>,
    stamp: [u8; 32],
    pub(super) all: bool,
    late: bool,
}
impl Batch {
    pub(super) fn load(prove: bool, model: &CommittedGroupBatchProfile) -> Result<Option<Self>> {
        let mode = std::env::var("AKITA_QA");
        let (all, late) = match mode.as_deref() {
            Ok("batched") => (false, false),
            Ok("single") => (true, false),
            Ok(
                "late" | "split" | "wide" | "cut" | "window" | "compact" | "stage" | "scores" | "linear"
                | "paired" | "chunked",
            ) => (false, true),
            Ok(
                "lateall" | "joined" | "wideall" | "cutall" | "windowall" | "compactall" | "stageall"
                | "scoresall" | "linearall",
            ) => (true, true),
            _ => return Ok(None),
        };
        let bits = (columns::layout().positions.next_power_of_two() * K).ilog2() as usize;
        let key = match (all, late) {
            (false, false) => "state".into(),
            (false, true) if mode.as_deref() == Ok("chunked") && bits == 20 => "chunked".into(),
            (false, true) if matches!(mode.as_deref(), Ok("paired" | "chunked")) => "paired".into(),
            (false, true) if quarter_slots() => "window".into(),
            (true, true) if quarter_slots() => format!("window-{}", std::env::var("AKITA_PANELS")?),
            (false, true) => "late".into(),
            (true, false) => std::env::var("AKITA_PANELS")?,
            (true, true) => format!("late-{}", std::env::var("AKITA_PANELS")?),
        };
        let pin = match (key.as_str(), bits) {
            ("state", 16) => "b9c6c65a7b528106e7390f48d93d2fef81b542c0584a9968cdfe6b2efb9aeb8c",
            ("state", 18) => "7748bf0d00cd25e8298c3d71e48e7983f7d1bbff63d0de7e3b8a23b68c2be75f",
            ("state", 20) => "bd7da0c5b653164a47159307220ee8dae4763c0813a6f87d7e5c2c09c7eb6585",
            ("chunked", 20) => "339878999cdbf234765b09c4ae85b7ed5dd7b29a4fd78a4a6c55f1d0218da468",
            ("paired", 16) => "ceea1a3096d721bf8cec70f4d82f98b3523a189500acc3d0feeb15ff3207a5fb",
            ("paired", 18) => "1e48e3524f50e25666715043ea757ad5b194a874fa39a21569c9af4de91dd718",
            ("paired", 20) => "f71f49d7b0adc75357c6ed5a8df5981d41f89fcb8cb18af652d0b743b6904811",
            ("late", 16) => "007e2b146b6d7dd5ae113e0f608950015a4c5b03b3be8917496afc9cbbd08771",
            ("late", 18) => "7a4c4aab9e1ea57dc24e1bb7c4f73176300e9e33938615f2b51633f79cc0286c",
            ("late", 20) => "d7aaa52df2fdf62b82b385b3608e05291d44397638058089b0e859f2c4ef9368",
            ("1024", 20) => "b4233b312de4629aa10b9952150ac9790d1a15d2a6886883328f9c9cf840226c",
            ("216", 18) => "7b9490fdb011b22dc1a7a855aa076b937b28bd0d9775c4cd8152a39770ebae92",
            ("54", 16) => "7cd9babbee0f936e635fd6a7cb12764fccdf643bf65721b8fc136b59bbd12c3e",
            ("cover", 20) => "fef04acd25c8195aa73c0ee4bc2bbc54db46df983b3babe3b50b60414f90d3eb",
            ("next", 20) => "d8abd42696933cccece949661a8ee9cd380ec24df28d9aebb3e4d3cb80a9a2a7",
            ("prefix", 20) => "aa71f4b64e4539a19f644ffdf6024a6fa615cb6d52c1777dae0ce2fe9e149723",
            ("late-1024", 20) => "52caa2770fbd8c580b6987774bc89e7392fa60b70a26e90d8039ccafb64bcd92",
            ("late-216", 18) => "4b8d901f817ecccc61c7daa6a46f3b5dfac60438d7499736a2ec630253b0d4c9",
            ("late-54", 16) => "f496d47f9265e83cbe51ee9304f02171eaf45c0377b9aebb6a71418b9564580c",
            ("late-cover", 20) => "7406a7ff5c9357cfc19a9e248c3a0ca937d9316a28865b25c522f73aa58ec976",
            ("late-next", 20) => "0677f8f473aec75f1bd43e1fe4f5d92c07f3436935fe42a668c493bc4660c79e",
            ("late-prefix", 20) => "4092a1b609753fc9dabd0975edb6196f41fffe162bbdc90eb451c8dd048f73fd",
            ("window", 16) => "a4a476a6926ef6771f122bcdc4a5d5a782eadfbdcf884a552c5136686a3b8277",
            ("window", 18) => "d473e81df201d2a19449b6e9df64a60958867da7222c927cec2a84389138fd74",
            ("window", 20) => "e4f791713836f191eb67321587bce7546779e5b2044412cc87df46a9bf4e3a53",
            ("window-54", 16) => "235d0013a3660fecffa628a5d8770c1999bb59c58b0778ad610f1bf8ca33181c",
            ("window-216", 18) => "287c6153b77e34a7c3a9cba8321e2011a404b62899a28155e72260826f943268",
            ("window-1024", 20) => "0f8eafb6b698e47a089be4814a714519f13ea675cf59b9b87c93884d24c7f3b2",
            ("window-cover", 20) => "066708ba8004927ab19ce2c16711f1a3829a432f8d83bf90a370728425e2dd67",
            ("window-next", 20) => "627bf36e857c285af67e697905226efa6f375c94995b48bf4ca0ba37e84c64d9",
            ("window-prefix", 20) => "0022c70becd8332a345b0878883cf7636ee9081e22bc448f501b24fb78e47659",
            _ => return Err("unsupported grouped catalog".into()),
        };
        let bytes = bounded(Path::new(&format!("state-{bits}.akita")), 1 << 18)?;
        if catalog_pin(JOINT_TAG, &bytes) != pin {
            return Err("grouped catalog pin".into());
        }
        let judge = AkitaCommitmentScheme::<Coef>::from_schedule_artifact(&bytes, CHUNKS)?;
        let p = judge
            .schedules()
            .rows()
            .next()
            .ok_or("grouped schedule")?
            .profiles();
        if p.precommitteds.len() != 2 + 2 * usize::from(all) + usize::from(late)
            || (all
                && (p.precommitteds[0] != model.precommitteds[0] || p.precommitteds[1] != model.final_group))
        {
            return Err("grouped commitment profiles".into());
        }
        let width = p
            .precommitteds
            .iter()
            .chain([&p.final_group])
            .map(|f| f.group.num_polynomials())
            .sum();
        let setup = Material::new(&judge, prove, if all { VARS } else { bits }, width)?;
        let host = if prove {
            Some(Arc::new(CpuBackend::new(setup.prover()?.expanded.clone())?))
        } else {
            None
        };
        Ok(Some(Self {
            judge,
            setup,
            host,
            stamp: digest(&[JOINT_TAG, &bytes]),
            all,
            late,
        }))
    }
    pub(super) fn host(&self) -> Result<Host> {
        self.host.clone().ok_or_else(|| "missing grouped backend".into())
    }
}
fn host_for(b: Option<&Batch>, setup: &Material) -> Result<Host> {
    match b {
        Some(p) => p.host(),
        None => Ok(Arc::new(CpuBackend::new(setup.prover()?.expanded.clone())?)),
    }
}
impl State {
    fn opening_domain(&self, anchor: &[u8], red: &[u8]) -> [u8; 32] {
        let leaf = digest(&[self.tag(), anchor, red]);
        match self.batch {
            Some(key) => digest(&[JOINT_TAG, &key, &leaf]),
            None => leaf,
        }
    }
}
fn omitted(dir: &Path, name: &str) -> Result<()> {
    if dir.join(name).try_exists()? {
        return Err(format!("unexpected standalone {name}").into());
    }
    Ok(())
}

// The optional weight prefix contains zero or two groups. Before
// adding the high commitment the tail is empty, [QA], or [QA, late].
fn place_high<T>(prefix: &mut Openings<T>, high: (T, SlotPoint)) {
    let tail = usize::from(matches!(prefix.len(), 2 | 4));
    prefix.insert(prefix.len() - tail, high);
}

// I0173. Construct only the public prefix of a direct Check schedule.
// No prover-supplied seed, prefix registry or matrix is accepted.
#[derive(Clone)]
pub(super) struct Material {
    n: usize,
    count: usize,
    full: Option<akita_cpu_backend::AkitaProverSetup<F>>,
}
impl Material {
    pub(super) fn new<C: CommitmentConfig<Field = F, ExtField = E> + 'static>(
        scheme: &AkitaCommitmentScheme<C>,
        prove: bool,
        n: usize,
        count: usize,
    ) -> Result<Self> {
        let load = if prove {
            true
        } else {
            match std::env::var("AKITA_PUBLIC_SETUP").as_deref() {
                Ok("prefix" | "compare") => false,
                Ok("full") | Err(std::env::VarError::NotPresent) => true,
                _ => return Err("unknown public setup".into()),
            }
        };
        let full = if load {
            Some(scheme.setup_prover(n, count)?)
        } else {
            None
        };
        Ok(Self { n, count, full })
    }
    pub(super) fn prover(&self) -> Result<&akita_cpu_backend::AkitaProverSetup<F>> {
        self.full.as_ref().ok_or_else(|| "missing proving setup".into())
    }
    pub(super) fn verifier<C: CommitmentConfig<Field = F, ExtField = E> + 'static>(
        &self,
        scheme: &AkitaCommitmentScheme<C>,
    ) -> Result<akita_types::AkitaVerifierSetup<F>> {
        if let Some(a) = &self.full {
            return Ok(scheme.setup_verifier(a)?);
        }
        let timer = Instant::now();
        let cat = scheme.schedules();
        let mut rows = cat.rows();
        let row = rows.next().ok_or("missing pinned setup row")?;
        let schedule = row.schedule();
        let layout = row.profiles().opening_layout()?;
        let req = akita_config::SetupRequirements::from_catalog::<C>(cat, self.n, self.count)?;
        if rows.next().is_some()
            || !req.prefix_slot_ids().is_empty()
            || schedule
                .recursive_folds
                .iter()
                .any(|f| f.params.setup_prefix().is_some())
        {
            return Err("direct verifier needs one row without offload".into());
        }
        let full = req.matrix_capacity().num_field_elements;
        let used = akita_params::verifier_setup_matrix_capacity_for_schedule(
            schedule,
            &layout,
            akita_params::SetupMode::Check,
        )?
        .num_field_elements;
        if used == 0 || used > full {
            return Err("verifier capacity".into());
        }
        let seed = akita_types::sample_akita_setup_seed();
        let matrix = akita_types::derive_public_matrix_prefix::<F>(used, &seed);
        let descriptor = akita_types::AkitaSetupDescriptor {
            max_num_vars: self.n,
            max_num_batched_polys: self.count,
            num_field_elements: used,
            setup_seed: seed.clone(),
        };
        let direct = akita_types::AkitaVerifierSetup::from_parts(
            Arc::new(akita_types::AkitaExpandedSetup {
                descriptor,
                shared_matrix: matrix,
            }),
            akita_types::SetupPrefixVerifierRegistry::new(seed),
        )?;
        let elapsed = timer.elapsed().as_nanos();
        let check = std::env::var("AKITA_PUBLIC_SETUP").as_deref() == Ok("compare");
        if check {
            let old = scheme.setup_prover(self.n, self.count)?;
            let reference = scheme.setup_verifier_for_schedule(&old, schedule, &layout)?;
            if direct != reference {
                return Err("wrong schedule-specific verifier setup".into());
            }
        }
        eprintln!(
            "direct setup {} {} {} {} {} {}",
            row.profiles().precommitteds.len() + 1,
            self.n,
            full,
            used,
            elapsed,
            usize::from(check)
        );
        columns::footprint("direct_setup", self.n);
        Ok(direct)
    }
}
