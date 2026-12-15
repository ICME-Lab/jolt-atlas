// I0202. Only the application comparisons are priced here. Do not
// alter the PCS policy or count this as a whole-proof security level.
#[derive(Clone, Copy, Debug)]
struct ShiftWork {
    joint: bool,
    bits: u32,
}

trait ShiftChannel: ProofChannel {
    fn work(&mut self, difficulty: u32) -> Result<()>;
}

impl ShiftChannel for akita_transcript::ProverChannel {
    fn work(&mut self, difficulty: u32) -> Result<()> {
        jolt_transcript::ProverTranscript::grind(self, difficulty).map_err(|_| "shift work exhausted".into())
    }
}

impl ShiftChannel for akita_transcript::VerifierChannel<'_> {
    fn work(&mut self, difficulty: u32) -> Result<()> {
        jolt_transcript::VerifierTranscript::check_grind(self, difficulty).map_err(|_| "invalid shift work".into())
    }
}

impl ShiftWork {
    fn read() -> Result<Option<Self>> {
        let Some(raw) = std::env::var_os("AKITA_SHIFT_WORK") else {
            return Ok(None);
        };
        let s = raw.to_str().ok_or("shift schedule encoding")?;
        let (policy, target) = s.split_once('-').ok_or("shift schedule")?;
        let bits = target.parse::<u32>()?;
        if !block_scores() || !(100..=128).contains(&bits) || target != bits.to_string() {
            return Err("unsupported shift schedule".into());
        }
        let joint = match policy {
            "joint" => true,
            "split" => false,
            _ => return Err("unknown shift schedule".into()),
        };
        Ok(Some(Self { joint, bits }))
    }

    fn difficulty(self, loss: usize) -> Result<u32> {
        let q = jolt_transcript::ChallengeSetSize::field_order((1u128 << 64) - 59, 2)
            .map_err(|_| "shift field order")?;
        jolt_transcript::grind_bits_for_loss(loss.try_into()?, q, self.bits)
            .map_err(|_| "shift work difficulty".into())
    }

    fn charge(self, ch: &mut impl ShiftChannel, label: &str, loss: usize) -> Result<()> {
        let bits = self.difficulty(loss)?;
        let start = Instant::now();
        ch.work(bits)?;
        if std::env::var_os("AKITA_PHASES").is_some() {
            eprintln!("shift work {label} {loss} {bits} {}", start.elapsed().as_nanos());
        }
        Ok(())
    }

    fn early(self, ch: &mut impl ShiftChannel, t: usize, blocks: usize, slots: usize) -> Result<(Vec<E>, Option<[E; 2]>)> {
        if !matches!((t, blocks), (64 | 256, 1) | (1024, 4)) {
            return Err("unexpected histogram layout".into());
        }
        let a = BODY / blocks * (200 * 128 * t + 8 * t * t) + 12 * K * t;
        let loss = if self.joint { a.max(STAGES * 4 * K * t).max(slots) } else { a };
        self.charge(ch, if self.joint { "early" } else { "attention" }, loss)?;
        let mut roots = ext_challenges::<E, _>(ch, site(0, 1), blocks + 2 * usize::from(self.joint))?;
        let extra = if self.joint {
            Some([roots[blocks], roots[blocks + 1]])
        } else {
            None
        };
        roots.truncate(blocks);
        Ok((roots, extra))
    }
}

#[test]
fn guarded_shifts() -> Result<()> {
    let tag = b"test/shift-work/prefix";
    for bits in 100..=128 {
        let w = ShiftWork { joint: true, bits };
        for (d, base) in [(254803968, 100), (239075328, 100), (1 << 24, 103), (234946560, 100),
                          (28, 123), (2, 126), (1, 127)] {
            assert_eq!(w.difficulty(d)?, bits.saturating_sub(base));
        }
    }
    for joint in [true, false] {
        for bits in [100, 104, 112] {
            for (t, blocks, slots) in [(64, 1, 1 << 19), (256, 1, 1 << 21), (1024, 4, 1 << 24)] {
                let w = ShiftWork { joint, bits };
                let mut p = new_prover_channel(tag);
                let got = w.early(&mut p, t, blocks, slots)?;
                assert_eq!(got.0.len(), blocks);
                assert_eq!(got.1.is_some(), joint);
                let bytes = p.narg_string();
                assert_eq!(bytes.is_empty(), bits == 100);
                let mut r = new_verifier_channel(tag, bytes);
                assert_eq!(w.early(&mut r, t, blocks, slots)?, got);
                r.check_eof()?;
                if !bytes.is_empty() {
                    let mut r = new_verifier_channel(tag, &bytes[..bytes.len() - 1]);
                    assert!(w.early(&mut r, t, blocks, slots).is_err());
                    let mut invalid = bytes.to_vec();
                    *invalid.last_mut().unwrap() |= 128;
                    invalid.push(0);
                    let mut r = new_verifier_channel(tag, &invalid);
                    assert!(w.early(&mut r, t, blocks, slots).is_err());
                }
            }
        }
    }
    Ok(())
}
