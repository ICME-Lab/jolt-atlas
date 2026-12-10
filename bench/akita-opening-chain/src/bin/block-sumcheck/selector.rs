use super::*;

const DOMAIN: &[u8] = b"atlas/qwen3/shout-selector/fp64-ext2/v1";

fn bind(
    channel: &mut impl ProofChannel,
    binding: &[u8; 32],
    name: &str,
    address: &[E],
    cell: &[E],
    claim: E,
) -> Result<()> {
    public_bytes(channel, site(0, 0), binding)?;
    public_bytes(channel, site(0, 1), name.as_bytes())?;
    let values: Vec<_> = address.iter().chain(cell).copied().chain([claim]).collect();
    public_bytes(channel, site(0, 2), &digest(&values))?;
    Ok(())
}

// The relation has one equality factor and one affine factor per address bit.
// Use integer samples, omit the endpoint fixed by the incoming claim, and share
// the interpolation rule between the prover and the verifier.
fn round(
    channel: &mut impl ProofChannel,
    round_index: usize,
    samples: &mut [E],
    claim: &mut E,
    inverse_factorials: &[E],
) -> Result<E> {
    let tag = site(2, round_index);
    let mut compressed = Vec::with_capacity(samples.len() - 1);
    compressed.push(samples[0]);
    compressed.extend_from_slice(&samples[2..]);
    exchange_extension_group::<F, E, _>(channel, tag, &mut compressed)?;
    samples[0] = compressed[0];
    samples[2..].copy_from_slice(&compressed[1..]);
    samples[1] = *claim - samples[0];
    let r = ext_challenge(channel, tag)?;
    let degree = samples.len() - 1;
    let mut differences = samples.to_vec();
    let mut product = E::one();
    *claim = differences[0];
    for order in 1..=degree {
        for i in 0..=degree - order {
            differences[i] = differences[i + 1] - differences[i];
        }
        product *= r - lift((order - 1) as i64);
        *claim += differences[0] * product * inverse_factorials[order];
    }
    Ok(r)
}

// On a Boolean row this is the multilinear equality of the sampled address
// and that row's committed address bits. The Shout proof constrains the
// resulting selector's Booleanity and row sum across its whole domain.
fn factors(address: &[E], bits: impl Iterator<Item = E>) -> E {
    address.iter().zip(bits).fold(E::one(), |acc, (&a, bit)| {
        acc * (E::one() - a + (a + a - E::one()) * bit)
    })
}

pub(super) fn prove(
    name: &str,
    indices: &[usize],
    address: &[E],
    cell: &[E],
    claimed_selector: E,
    links: &mut attention::Links,
) -> Result<usize> {
    let mut factorial = E::one();
    let inverse_factorials = (1..=address.len() + 1)
        .map(|i| {
            factorial *= lift(i as i64);
            factorial.inverse().ok_or("singular selector interpolant")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let inverse_factorials: Vec<_> = std::iter::once(E::one())
        .chain(inverse_factorials)
        .collect();
    let mut columns: Vec<Vec<E>> = (0..address.len())
        .map(|j| {
            indices
                .iter()
                .map(|i| lift(((i >> j) & 1) as i64))
                .collect()
        })
        .collect();
    let mut equality = SplitEquality::new(cell, E::one());
    let mut prover = new_prover_channel(DOMAIN);
    bind(
        &mut prover,
        &links.binding,
        name,
        address,
        cell,
        claimed_selector,
    )?;
    let mut claim = claimed_selector;
    for j in 0..cell.len() {
        let samples: Vec<_> = (0..address.len() + 2)
            .map(|sample| {
                let t = lift(sample as i64);
                (0..indices.len() >> (j + 1))
                    .map(|i| {
                        equality.weight(i)
                            * factors(
                                address,
                                columns
                                    .iter()
                                    .map(|col| col[2 * i] + (col[2 * i + 1] - col[2 * i]) * t),
                            )
                    })
                    .fold(E::zero(), |a, b| a + b)
                    * (equality.scale * ((E::one() - cell[j]) * (E::one() - t) + cell[j] * t))
            })
            .collect();
        let mut samples = samples;
        if samples[0] + samples[1] != claim {
            return Err("Shout selector binding endpoints differ".into());
        }
        let r = round(
            &mut prover,
            j,
            &mut samples,
            &mut claim,
            &inverse_factorials,
        )?;
        let context = E::precompute(r);
        for col in &mut columns {
            fold_column(col, &context);
        }
        equality.bind(r);
    }
    let mut values: Vec<_> = columns.iter().map(|col| col[0]).collect();
    exchange_extension_group::<F, E, _>(&mut prover, site(3, 0), &mut values)?;
    let proof = prover.narg_string();
    let mut verifier = new_verifier_channel(DOMAIN, proof);
    bind(
        &mut verifier,
        &links.binding,
        name,
        address,
        cell,
        claimed_selector,
    )?;
    let mut expected = claimed_selector;
    let mut point = Vec::with_capacity(cell.len());
    let mut samples = vec![E::zero(); address.len() + 2];
    for j in 0..cell.len() {
        point.push(round(
            &mut verifier,
            j,
            &mut samples,
            &mut expected,
            &inverse_factorials,
        )?);
    }
    values.fill(E::zero());
    exchange_extension_group::<F, E, _>(&mut verifier, site(3, 0), &mut values)?;
    verifier.check_eof()?;
    if expected != eq_at(&point, cell) * factors(address, values.iter().copied()) {
        return Err("Shout selector binding terminal identity".into());
    }
    for (j, value) in values.into_iter().enumerate() {
        if !links.accept(name, j + 2, &point, value)? {
            return Err("missing Shout address-bit commitment".into());
        }
    }
    Ok(proof.len())
}
