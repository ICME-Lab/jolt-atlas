//! The private-message seam of Akita's proof channel.
//!
//! Extension seam: zero knowledge (akita#120). A zero-knowledge opening masks every
//! witness-dependent message of its masked levels. Protocol code sends those
//! messages through [`PrivateProofChannel`] instead of
//! [`ProofChannel::exchange`], so a clear channel sends them as they are and a
//! masking channel can mask them; messages that are public in both modes go
//! through [`PrivateProofChannel::exchange_public`]. The clear prover and
//! verifier channels are the only implementations here.

use super::{
    encode_atoms, group_record, prover_context, receive_atoms, send_atoms, verifier_context,
    ExtensionAtom, FieldAtom, ProofChannel, ProtocolMessageKind, ProtocolSiteId,
};
use akita_error::AkitaError;
use jolt_field::{CanonicalEncoding, ExtField, Field};
use spongefish::{Encoding, FromNarg};

use crate::{ProverChannel, VerifierChannel};

/// One end of the proof channel with private messages over the base field
/// `F`.
pub trait PrivateProofChannel<F: Field + CanonicalEncoding>: ProofChannel {
    /// Exchanges one group of witness-dependent extension values at `site`,
    /// as [`exchange_extension_group`] does on a clear channel.
    ///
    /// # Errors
    ///
    /// The channel's error on a malformed message.
    fn exchange_private_extension_group<E: ExtField<F>>(
        &mut self,
        site: ProtocolSiteId,
        values: &mut [E],
    ) -> Result<(), AkitaError>;

    /// Exchanges a message that is public in both modes, unmasked.
    ///
    /// # Errors
    ///
    /// As [`ProofChannel::exchange`].
    fn exchange_public<T: Encoding + FromNarg + Copy>(
        &mut self,
        messages: &mut [T],
    ) -> Result<(), AkitaError>;

    /// Whether this channel masks its private messages.
    fn is_masked(&self) -> bool;
}

macro_rules! clear_private_channel {
    ($($channel:tt)*) => {
        impl<F: Field + CanonicalEncoding> PrivateProofChannel<F> for $($channel)* {
            fn exchange_private_extension_group<E: ExtField<F>>(
                &mut self,
                site: ProtocolSiteId,
                values: &mut [E],
            ) -> Result<(), AkitaError> {
                exchange_extension_group::<F, E, _>(self, site, values)
            }

            fn exchange_public<T: Encoding + FromNarg + Copy>(
                &mut self,
                messages: &mut [T],
            ) -> Result<(), AkitaError> {
                self.exchange(messages)
            }

            fn is_masked(&self) -> bool {
                false
            }
        }
    };
}

clear_private_channel!(ProverChannel);
clear_private_channel!(VerifierChannel<'_>);

/// [`exchange_extension_group`] for a message that is public in both modes:
/// the same atoms, sent unmasked on any channel.
///
/// # Errors
///
/// As [`exchange_extension_group`].
pub fn exchange_public_extension_group<F, E, S>(
    state: &mut S,
    site: ProtocolSiteId,
    values: &mut [E],
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    S: PrivateProofChannel<F>,
{
    exchange_extension_atoms::<F, E, S>(state, site, values, |state, atoms| {
        state.exchange_public(atoms)
    })
}

/// Absorb a fixed-count group of public extension-field values.
pub fn public_extensions<F, E, S>(
    state: &mut S,
    site: ProtocolSiteId,
    values: &[E],
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    S: ProofChannel,
{
    let record = group_record(
        site,
        ProtocolMessageKind::PublicValue,
        values.len().checked_mul(E::DEGREE),
        F::NUM_BYTES,
    );
    let record = state.guard(record)?;
    state.context(record);
    state.public(&encode_atoms(
        values
            .iter()
            .map(|&value| ExtensionAtom::<F, E>::new(value)),
    ));
    Ok(())
}

/// Emit a fixed-count group of canonical base-field proof atoms.
pub fn send_field_group<F: CanonicalEncoding>(
    state: &mut ProverChannel,
    site: ProtocolSiteId,
    values: &[F],
) -> Result<(), AkitaError> {
    prover_context(
        state,
        group_record(
            site,
            ProtocolMessageKind::ProofAtoms,
            Some(values.len()),
            F::NUM_BYTES,
        )?,
    );
    send_atoms(state, values.iter().map(|&value| FieldAtom::new(value)));
    Ok(())
}

/// Receive a schedule-fixed group of canonical base-field proof atoms.
pub fn receive_field_group<F: CanonicalEncoding>(
    state: &mut VerifierChannel<'_>,
    site: ProtocolSiteId,
    value_count: usize,
) -> Result<Vec<F>, AkitaError> {
    let record = group_record(
        site,
        ProtocolMessageKind::ProofAtoms,
        Some(value_count),
        F::NUM_BYTES,
    );
    let record = state.guard(record)?;
    verifier_context(state, record);
    let atoms = receive_atoms::<FieldAtom<F>>(state, value_count)?;
    Ok(atoms.into_iter().map(FieldAtom::into_inner).collect())
}

/// Allocate `count` zeroed extension slots for an in-place exchange.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidProof`] when the allocation cannot be
/// reserved; a verifier transcript is rejected.
pub fn extension_slots<E: Field, S: ProofChannel>(
    state: &mut S,
    count: usize,
) -> Result<Vec<E>, AkitaError> {
    let mut values = Vec::new();
    let reserved = values
        .try_reserve_exact(count)
        .map_err(|_| AkitaError::InvalidProof);
    state.guard(reserved)?;
    values.resize(count, E::zero());
    Ok(values)
}

/// Exchange a schedule-fixed group of extension-field proof values in place.
///
/// The prover emits `values`; the verifier overwrites them with the received
/// atoms. The group length is public and comes from the schedule.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] when the group record size overflows,
/// or [`AkitaError::InvalidProof`] when the verifier cannot decode an atom.
pub fn exchange_extension_group<F, E, S>(
    state: &mut S,
    site: ProtocolSiteId,
    values: &mut [E],
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    S: ProofChannel,
{
    exchange_extension_atoms::<F, E, S>(state, site, values, |state, atoms| state.exchange(atoms))
}

/// One group of extension atoms, exchanged by `exchange`: the shared body of
/// [`exchange_extension_group`] and [`exchange_public_extension_group`].
fn exchange_extension_atoms<F, E, S>(
    state: &mut S,
    site: ProtocolSiteId,
    values: &mut [E],
    exchange: impl FnOnce(&mut S, &mut [ExtensionAtom<F, E>]) -> Result<(), AkitaError>,
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    S: ProofChannel,
{
    let record = group_record(
        site,
        ProtocolMessageKind::ProofAtoms,
        values.len().checked_mul(E::DEGREE),
        F::NUM_BYTES,
    );
    let record = state.guard(record)?;
    state.context(record);
    let mut atoms = Vec::new();
    let reserved = atoms
        .try_reserve_exact(values.len())
        .map_err(|_| AkitaError::InvalidProof);
    state.guard(reserved)?;
    atoms.extend(values.iter().copied().map(ExtensionAtom::new));
    exchange(state, &mut atoms)?;
    for (value, atom) in values.iter_mut().zip(atoms) {
        *value = atom.into_inner();
    }
    Ok(())
}
