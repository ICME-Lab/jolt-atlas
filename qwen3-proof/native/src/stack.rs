//! Offline device setup. No proof input is needed here.
use super::*;
use akita_config::transcript_instance_descriptor;
use akita_params::{GrindingSite, OpeningClaimsLayout};
use akita_serialization::{AkitaSerialize, Compress};
use jolt_transcript::{BytesMsg, Shake128};
use spongefish::Encoding;
use std::io::Write;

impl Group {
    pub fn stacks() -> Result<Vec<u8>> {
        let mut bytes = vec![];
        for n in 23..=32 {
            let data = Self::plan(n, 1)?.to_artifact_bytes()?;
            for k in [n, 1, data.len()] {
                bytes.extend(u32::try_from(k)?.to_le_bytes())
            }
            bytes.extend(data);
        }
        Ok(bytes)
    }

    pub fn device_setup(&self, mut out: impl Write) -> Result<()> {
        let n = self.params.group.num_vars();
        let layout = OpeningClaimsLayout::new(n, 1)?;
        let row = self
            .scheme
            .schedules()
            .rows()
            .next()
            .ok_or("missing profile")?;
        let (grinding, descriptor) = transcript_instance_descriptor::<F, Word>(
            &self.setup.expanded.descriptor,
            &layout,
            row.selection(),
            row.schedule(),
            BasisMode::Lagrange,
            None,
        )?;
        let mut counts = [0usize; 4];
        for r in grinding.runs() {
            if let GrindingSite::SumcheckRound {
                protocol, stage, ..
            } = r.site()
            {
                let i = protocol.tag() as usize;
                check(
                    stage == 0
                        && i < 4
                        && r.grind_bits() == [2, 3, 3, 2][i]
                        && r.nonce_bits() == r.grind_bits() + 7,
                    "unexpected round work",
                )?;
                counts[i] += 1;
            }
        }
        let session = [0u8; 32];
        let session_id =
            spongefish::derive_session_id::<Shake128>(&akita_transcript::STANDALONE_SESSION_TAG);
        let mut preamble = session_id.as_bytes().to_vec();
        let binding = preamble.len() + 8;
        preamble.extend_from_slice(BytesMsg(session).encode().as_ref());
        preamble.extend_from_slice(&akita_transcript::PROTOCOL_TAG);
        preamble.extend_from_slice(BytesMsg(descriptor).encode().as_ref());
        check(
            preamble.len().is_multiple_of(8) && binding.is_multiple_of(8),
            "unaligned frame",
        )?;
        let blank = vec![0u8; self.bytes()?];
        let root = self.parse(&blank)?;
        let mut prefix = Vec::from(akita_transcript::COMMITMENT_DIGEST_TAG);
        root.serialize_with_mode(&mut prefix, Compress::No)?;
        let prefix = prefix
            .strip_suffix(blank.as_slice())
            .ok_or("digest framing")?;
        let matrix = self.setup.expanded.shared_matrix().as_field_slice();
        eprintln!("setup {n} rounds {counts:?} matrix {} preamble {} binding {binding} prefix {} commitment {}",
            matrix.len(),preamble.len(),prefix.len(),blank.len());
        out.write_all(b"Q3STACK1")?;
        for x in [
            n,
            matrix.len(),
            preamble.len(),
            binding,
            prefix.len(),
            blank.len(),
        ] {
            out.write_all(&(x as u64).to_le_bytes())?;
        }
        for f in matrix {
            out.write_all(&f.to_canonical_u64().to_le_bytes())?;
        }
        out.write_all(&preamble)?;
        out.write_all(prefix)?;
        out.flush()?;
        Ok(())
    }
}
