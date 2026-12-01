use super::{message, Bytes, Compressed, RootFold, Witness, ERROR_LEN};
use crate::{
    transcript::{append_nonce, Transcript},
    Field,
};
use std::ffi::{c_char, c_void};

extern "C" {
    fn akita_metal_range(
        metal: *mut c_void,
        source: *mut c_void,
        inputs: *const Bytes,
        shape: *const u32,
        work: *const u32,
        records: *mut u8,
        values: *mut u8,
        state: *mut u64,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

pub struct Stage1Schedule<'a> {
    pub basis: usize,
    pub ring_bits: usize,
    pub row_variables: usize,
    pub switch_work: [u32; 3],
    pub round_work: &'a [&'a [u32]],
    pub interstage_work: &'a [u32],
}

pub struct Stage1 {
    pub alpha: Field,
    pub row_point: Vec<Field>,
    pub point: Vec<Field>,
    pub value: Field,
}

pub struct CommittedWitness<'a> {
    pub(super) source: &'a Witness<'a>,
    pub(super) commitment: Compressed,
}

impl CommittedWitness<'_> {
    pub fn root(&self) -> &[u8; 256] {
        self.commitment.root()
    }

    /// Absorb the compressed successor before deriving the root ring-switch and range points.
    pub fn stage1(
        &self,
        fold: &mut RootFold<'_>,
        schedule: &Stage1Schedule<'_>,
    ) -> Result<Stage1, String> {
        let n = self.source.padded.ilog2() as usize;
        let arities: &[usize] = match schedule.basis {
            4 | 8 => &[],
            16 => &[2],
            32 => &[4],
            64 => &[2, 4],
            _ => return Err("unsupported Akita digit basis".into()),
        };
        let columns: usize = arities.iter().product();
        if n == 0
            || self
                .source
                .padded
                .checked_mul(columns)
                .is_none_or(|count| count > u32::MAX as usize)
            || schedule.ring_bits > n
            || schedule.interstage_work.len() != arities.len()
            || schedule.round_work.len() != arities.len() + 1
            || schedule
                .round_work
                .iter()
                .any(|work| work.len() != n || work.iter().any(|&bits| bits > 57))
        {
            return Err("invalid Akita Stage 1 schedule".into());
        }
        let mut transcript = fold.transcript.clone();
        let mut proof = self.root().to_vec();
        transcript.absorb(&proof);
        let mut challenge = |bits, count| -> Result<Vec<Field>, String> {
            transcript.work(bits, &mut proof)?;
            transcript.field_challenges(count)
        };
        let alpha = challenge(schedule.switch_work[0], 1)?[0];
        let mut point = challenge(schedule.switch_work[1], n)?;
        point.rotate_right(schedule.ring_bits);
        let row_point = challenge(schedule.switch_work[2], schedule.row_variables)?;
        let mut weights = vec![Field::ONE];
        let mut claim = Field::ZERO;
        let roots = schedule.basis / 2;
        for (stage, &degree) in arities.iter().enumerate() {
            let columns = weights.len() * degree;
            let stride = roots / columns;
            let tables: Vec<_> = (0..columns)
                .flat_map(|child| {
                    (0..256).map(move |i| {
                        let x = image(i);
                        (child * stride..(child + 1) * stride)
                            .fold(Field::ONE, |p, k| p * (x - root(k)))
                    })
                })
                .collect();
            let (next_point, final_claim, values) = self.run(
                &mut transcript,
                &mut proof,
                &point,
                claim,
                schedule.round_work[stage],
                &tables,
                &weights,
                degree,
                roots,
            )?;
            let expected = values
                .chunks_exact(degree)
                .zip(&weights)
                .fold(Field::ZERO, |sum, (terms, &w)| {
                    sum + terms.iter().fold(w, |product, &x| product * x)
                });
            if expected != final_claim {
                return Err("Akita Stage 1 product identity failed".into());
            }
            send(&mut transcript, &mut proof, &values);
            transcript.work(schedule.interstage_work[stage], &mut proof)?;
            let gamma = transcript.field_challenges(1)?[0];
            weights = (0..values.len())
                .scan(Field::ONE, |power, _| {
                    let weight = *power;
                    *power = *power * gamma;
                    Some(weight)
                })
                .collect();
            claim = values
                .iter()
                .zip(&weights)
                .fold(Field::ZERO, |sum, (&x, &w)| sum + x * w);
            point = next_point;
        }
        let degree = roots.min(4);
        let mut polynomial = vec![Field::ZERO; degree + 1];
        for (leaf, &weight) in weights.iter().enumerate() {
            let mut term = vec![Field::ZERO; degree + 1];
            term[0] = weight;
            for j in 0..degree {
                let r = root(leaf * degree + j);
                for k in (1..=j + 1).rev() {
                    term[k] = term[k - 1] - term[k] * r;
                }
                term[0] = Field::ZERO - term[0] * r;
            }
            for (dst, src) in polynomial.iter_mut().zip(term) {
                *dst = *dst + src;
            }
        }
        let table: Vec<_> = (0..256).map(image).collect();
        let (point, final_claim, values) = self.run(
            &mut transcript,
            &mut proof,
            &point,
            claim,
            schedule.round_work[arities.len()],
            &table,
            &polynomial,
            degree,
            roots,
        )?;
        let value = values[0];
        if polynomial
            .iter()
            .rev()
            .fold(Field::ZERO, |v, &c| v * value + c)
            != final_claim
        {
            return Err("Akita Stage 1 leaf identity failed".into());
        }
        send(&mut transcript, &mut proof, &values);
        fold.transcript = transcript;
        fold.argument.extend(proof);
        Ok(Stage1 {
            alpha,
            row_point,
            point,
            value,
        })
    }

    fn run(
        &self,
        transcript: &mut Transcript,
        proof: &mut Vec<u8>,
        equality: &[Field],
        mut claim: Field,
        work: &[u32],
        tables: &[Field],
        weights: &[Field],
        degree: usize,
        classes: usize,
    ) -> Result<(Vec<Field>, Field, Vec<Field>), String> {
        transcript.absorb(&claim.to_bytes());
        let device = self.source.setup.owner;
        let n = equality.len();
        let columns = tables.len() / 256;
        let (low, high) = equality.split_at(n / 2);
        let mut factors = Vec::new();
        suffixes(low, &mut factors);
        suffixes(high, &mut factors);
        let lookup: Vec<_> = tables.iter().map(|&x| x.to_bytes()).collect();
        let pairs = first_pairs(tables, weights, degree, classes);
        let weights: Vec<_> = weights.iter().map(|&x| x.to_bytes()).collect();
        let inputs = [
            Bytes::new(&factors),
            Bytes::new(&lookup),
            Bytes::new(&weights),
            Bytes::new(&pairs),
        ];
        let shape = [
            n as u32,
            classes as u32,
            columns as u32,
            degree as u32,
            self.source.live as u32,
        ];
        let mut records = vec![[0u8; 96]; n];
        let mut values = vec![[0u8; 16]; columns];
        let mut words = transcript.device_words();
        let mut error = [0; ERROR_LEN];
        if !unsafe {
            akita_metal_range(
                device.0 .0.as_ptr(),
                self.source.buffer.0.as_ptr(),
                inputs.as_ptr(),
                shape.as_ptr(),
                work.as_ptr(),
                records.as_mut_ptr().cast(),
                values.as_mut_ptr().cast(),
                words.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        } {
            return Err(message(&error));
        }
        transcript.set_device_words(words);
        let read =
            |bytes: [u8; 16]| Field::from_bytes(bytes).ok_or("noncanonical Stage 1 field value");
        let mut point = Vec::with_capacity(n);
        for (record, (&tau, &bits)) in records.iter().zip(equality.iter().zip(work)) {
            let coefficients = &record[..16 * degree];
            let poly = coefficients
                .chunks_exact(16)
                .map(|v| read(v.try_into().unwrap()))
                .collect::<Result<Vec<_>, _>>()?;
            let coin = read(record[64..80].try_into().unwrap())?;
            proof.extend(coefficients);
            if bits != 0 {
                append_nonce(
                    proof,
                    u64::from_le_bytes(record[80..88].try_into().unwrap()),
                );
            }
            claim = advance(claim, tau, &poly, coin);
            point.push(coin);
        }
        Ok((
            point,
            claim,
            values.into_iter().map(read).collect::<Result<_, _>>()?,
        ))
    }
}

fn first_pairs(
    tables: &[Field],
    weights: &[Field],
    degree: usize,
    classes: usize,
) -> Vec<[[u8; 16]; 4]> {
    let columns = tables.len() / 256;
    let mut pairs = Vec::with_capacity(classes * classes);
    for x in 0..classes {
        for y in 0..classes {
            let mut coefficients = [Field::ZERO; 5];
            if columns == 1 {
                let a = tables[x];
                let d = tables[y] - a;
                for &weight in weights.iter().rev() {
                    for j in (1..=degree).rev() {
                        coefficients[j] = coefficients[j] * a + coefficients[j - 1] * d;
                    }
                    coefficients[0] = coefficients[0] * a + weight;
                }
            } else {
                for (parent, &weight) in weights.iter().enumerate() {
                    let mut product = [Field::ZERO; 5];
                    product[0] = weight;
                    for j in 0..degree {
                        let column = 256 * (parent * degree + j);
                        let a = tables[column + x];
                        let d = tables[column + y] - a;
                        for k in (1..=j + 1).rev() {
                            product[k] = product[k] * a + product[k - 1] * d;
                        }
                        product[0] = product[0] * a;
                    }
                    for j in 1..=degree {
                        coefficients[j] = coefficients[j] + product[j];
                    }
                }
            }
            pairs.push(std::array::from_fn(|j| coefficients[j + 1].to_bytes()));
        }
    }
    pairs
}

fn advance(claim: Field, tau: Field, coefficients: &[Field], coin: Field) -> Field {
    let sum = coefficients.iter().fold(Field::ZERO, |v, &x| v + x);
    let evaluation = coefficients
        .iter()
        .rev()
        .fold(Field::ZERO, |v, &x| v * coin + x)
        * coin;
    claim - tau * sum + evaluation
}

fn send(transcript: &mut Transcript, proof: &mut Vec<u8>, values: &[Field]) {
    for &value in values {
        let wire = value.to_bytes();
        transcript.absorb(&wire);
        proof.extend(wire);
    }
}

fn image(byte: usize) -> Field {
    let x = i32::from(byte as u8 as i8);
    Field::from_u128((x * (x + 1)) as u128)
}

fn root(k: usize) -> Field {
    Field::from_u128((k * (k + 1)) as u128)
}

fn suffixes(point: &[Field], table: &mut Vec<[u8; 16]>) {
    table.push([0; 16]);
    table.push(Field::ONE.to_bytes());
    let mut values = vec![Field::ONE];
    for &x in point.iter().rev() {
        values = values
            .iter()
            .flat_map(|&v| [v * (Field::ONE - x), v * x])
            .collect();
        table.extend(values.iter().map(|&v| v.to_bytes()));
    }
}
