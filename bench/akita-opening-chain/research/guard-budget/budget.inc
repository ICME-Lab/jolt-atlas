// I0207. Replay a fixed public request shape. Bind the entire work
// table before any message. The two large comparisons pay at their
// existing sites. The application caller still owns the proof bytes.
use akita_error::AkitaError;
use akita_transcript::{ChallengeCodec, ProtocolContextRecord, ProtocolMessageKind};
use spongefish::{Encoding, FromNarg};

pub(super) struct Budget<C> {
    raw: C,
    schedule: ShiftWork,
    left: &'static [u8],
    pending: bool,
    valid: bool,
}

impl<C: ShiftChannel> Budget<C> {
    pub(super) fn start(mut raw: C, section: u32) -> Result<Self> {
        let schedule = ShiftWork::read()?.ok_or("missing application price")?;
        if !schedule.joint
            || std::env::var("AKITA_PANELS").as_deref() != Ok("prefix")
            || std::env::var("AKITA_QA").as_deref() != Ok("scoresall")
            || std::env::var("AKITA_TREE_EDGE").as_deref() != Ok("reduced")
            || std::env::var_os("AKITA_TREE_SUFFIX").is_some()
            || std::env::var_os("AKITA_COVER").is_some()
        {
            return Err("price table requires reduced full vocabulary".into());
        }
        let plans: [&'static [u8]; 3] = [
            include_bytes!("reduction.bin"),
            include_bytes!("qa-products.bin"),
            include_bytes!("products.bin"),
        ];
        let bind = digest(&[
            b"atlas/conditional-application/prices/v1",
            &section.to_le_bytes(),
            &schedule.bits.to_le_bytes(),
            plans[0],
            plans[1],
            plans[2],
        ]);
        raw.public(&bind);
        Ok(Self {
            raw,
            schedule,
            left: plans[section as usize],
            pending: false,
            valid: true,
        })
    }

    pub(super) fn end(self) -> Result<C> {
        if !self.left.is_empty() || self.pending || !self.valid {
            return Err("application work schedule incomplete".into());
        }
        Ok(self.raw)
    }

    fn tick(&mut self, e: &ProtocolContextRecord) -> Result<()> {
        let slot = self.left.get(..16).ok_or("unexpected application draw")?;
        let words = slot.as_chunks::<4>().0;
        let [stage, round, elements, d] = std::array::from_fn(|i| u32::from_le_bytes(words[i]));
        let cost = self.schedule.difficulty(d.max(1) as usize)?;
        let explicit = matches!(d, 254803968 | 234946560);
        if self.pending != explicit
            || e.site_id[12..16] != stage.to_le_bytes()
            || e.site_id[16..20] != round.to_le_bytes()
            || Some(e.challenge_bytes as usize) != E::challenge_bytes(elements as usize)
        {
            return Err("unexpected application shape".into());
        }
        self.left = &self.left[16..];
        self.pending = false;
        if d != 0 && !explicit && cost != 0 {
            let timer = Instant::now();
            self.raw.work(cost)?;
            if std::env::var_os("AKITA_PHASES").is_some() {
                eprintln!(
                    "extra work {stage} {round} {d} {cost} {}",
                    timer.elapsed().as_nanos()
                );
            }
        }
        Ok(())
    }
}

impl<C: ShiftChannel> ShiftChannel for Budget<C> {
    fn work(&mut self, difficulty: u32) -> Result<()> {
        let d = u32::from_le_bytes(self.left.get(12..16).ok_or("work after end")?.try_into()?);
        if self.pending
            || !matches!(d, 254803968 | 234946560)
            || difficulty != self.schedule.difficulty(d as usize)?
        {
            return Err("unexpected application comparison".into());
        }
        self.pending = true;
        self.raw.work(difficulty)
    }
}

impl<C: ShiftChannel> ProofChannel for Budget<C> {
    fn context(&mut self, record: ProtocolContextRecord) {
        if record.kind == ProtocolMessageKind::Challenge as u32 && self.tick(&record).is_err() {
            self.valid = false;
        }
        self.raw.context(record)
    }

    fn public(&mut self, bytes: &[u8]) {
        self.raw.public(bytes)
    }

    fn exchange<T: Encoding + FromNarg + Copy>(
        &mut self,
        messages: &mut [T],
    ) -> std::result::Result<(), AkitaError> {
        self.raw.exchange(messages)
    }

    fn challenges<T: ChallengeCodec>(
        &mut self,
        len: usize,
    ) -> std::result::Result<Vec<T>, AkitaError> {
        if !self.valid {
            return self.raw.guard(Err(AkitaError::InvalidProof));
        }
        self.raw.challenges(len)
    }

    fn challenge_message<T>(
        &mut self,
        _: usize,
        _: impl FnOnce(&[u8]) -> std::result::Result<T, AkitaError>,
    ) -> std::result::Result<T, AkitaError> {
        self.valid = false;
        self.raw.guard(Err(AkitaError::InvalidProof))
    }

    fn guard<T>(
        &mut self,
        result: std::result::Result<T, AkitaError>,
    ) -> std::result::Result<T, AkitaError> {
        self.raw.guard(result)
    }
}
