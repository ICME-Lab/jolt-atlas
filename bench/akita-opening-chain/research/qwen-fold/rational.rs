//! Use local rational points only inside the third prover round.
//! For D the polynomial has degree at most eight before the equality
//! factor. For H the combined degree is at most nine.
use super::*;

const TIMES_TWELVE: [i64; 10] = [0, 12, 6, 4, 8, -12, 24, 3, 9, -6];

#[cfg(feature = "metal")]
pub(super) fn mode(h: bool) -> Result<(bool, bool)> {
    Ok(match std::env::var("AKITA_GRID").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("stock") => (false, false),
        Ok("d") => (!h, false),
        Ok("h") => (h, false),
        Ok("both") => (true, false),
        Ok("check") => (true, true),
        _ => return Err("AKITA_GRID expects stock, d, h, both or check".into()),
    })
}

pub(super) fn interpolate<const M: usize>(values: &[E; M], first_is_one: bool) -> [E; 9] {
    assert!(M == 9 || M == 10);
    let mut dest = samples();
    if first_is_one {
        dest[0] = E::one()
    }
    let mut result = [E::zero(); 9];
    for (i, x) in values.iter().enumerate() {
        let mut den = E::one();
        let mut num = [E::one(); 9];
        for (j, &z) in TIMES_TWELVE[..M].iter().enumerate() {
            if j != i {
                den *= ext(scalar(TIMES_TWELVE[i] - z));
                for (v, &t) in num.iter_mut().zip(&dest) {
                    *v *= t * ext(scalar(12)) - ext(scalar(z))
                }
            }
        }
        let w = *x * den.inverse().expect("distinct rational nodes");
        for (v, y) in result.iter_mut().zip(num) {
            *v += w * y
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grid_basis() {
        let step = ext(scalar(12)).inverse().unwrap();
        for d in 0..10 {
            let poly = |t: E| (0..d).fold(E::new(F::from_u64(19), F::from_u64(91)), |a, _| a * t);
            let v = TIMES_TWELVE.map(|x| poly(ext(scalar(x)) * step));
            let mut want = samples().map(poly);
            assert_eq!(interpolate(&v, false), want);
            if d < 9 {
                let nine: [E; 9] = v[..9].try_into().unwrap();
                assert_eq!(interpolate(&nine, false), want);
                want[0] = poly(E::one());
                assert_eq!(interpolate(&nine, true), want);
            }
        }
    }
}
