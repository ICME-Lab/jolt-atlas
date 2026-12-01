use super::*;

fn elem(value: u128) -> Field {
    Field::from_u128(value)
}

fn field_integer(value: Field) -> u128 {
    u128::from_le_bytes(value.to_bytes())
}

#[test]
fn field_products_match_double_and_add() {
    fn add(a: u128, b: u128) -> u128 {
        if a >= MODULUS - b {
            a - (MODULUS - b)
        } else {
            a + b
        }
    }
    fn reference(mut a: u128, mut b: u128) -> u128 {
        let mut out = 0;
        while b != 0 {
            if b & 1 != 0 {
                out = add(out, a);
            }
            a = add(a, a);
            b >>= 1;
        }
        out
    }
    assert!(Field::from_bytes(MODULUS.to_le_bytes()).is_none());
    assert_eq!(
        Field::from_bytes((MODULUS - 1).to_le_bytes()),
        Some(elem(MODULUS - 1))
    );
    let mut state = 0x8792_bf9a_52aa_e2c8_5254_46bb_a07a_a215u128;
    for i in 0..2048 {
        state ^= state << 17;
        state ^= state >> 29;
        state ^= state << 43;
        let a = if i % 3 == 0 {
            MODULUS - 1 - i
        } else {
            state % MODULUS
        };
        let b = if i % 5 == 0 {
            MODULUS - 1
        } else {
            state.rotate_left(53) % MODULUS
        };
        assert_eq!(field_integer(elem(a) + elem(b)), add(a, b));
        assert_eq!(field_integer(elem(a) * elem(b)), reference(a, b));
        assert_eq!((elem(a) - elem(b)) + elem(b), elem(a));
    }
}

#[test]
fn sha3_matches_short_and_multi_block_known_answers() {
    fn hex(bytes: [u8; 32]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }
    assert_eq!(
        hex(Sha3::default().finish()),
        "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
    );
    let mut hash = Sha3::default();
    let data: Vec<u8> = (0..200).collect();
    for slice in data.chunks(17) {
        hash.write(slice);
    }
    assert_eq!(
        hex(hash.finish()),
        "5f728f63bf5ee48c77f453c0490398fa645b8d4c4e56be9a41cfec344d6ca899"
    );
}

fn basis(point: &[Field], row: usize) -> Field {
    point
        .iter()
        .rev()
        .enumerate()
        .fold(Field::ONE, |acc, (bit, &r)| {
            acc * if row >> bit & 1 == 0 {
                Field::ONE - r
            } else {
                r
            }
        })
}

fn read(column: &[Field], point: &[Field]) -> Field {
    column
        .iter()
        .enumerate()
        .fold(Field::ZERO, |out, (row, &x)| out + x * basis(point, row))
}

/// A dense scalar oracle for tests. Production receives the round records
/// emitted by a device, so the verifier never has these columns.
fn dense_records(batch: &Batch<'_>, table: &[Vec<Field>]) -> (Vec<Round>, Vec<Field>) {
    let seed = bind_batch(batch);
    let alpha = scalar(&digest(b"segment/mix/v1", &[&seed]));
    let mut state = digest(b"segment/sumcheck/v1", &[&seed]);
    let mut columns = table.to_vec();
    let mut weights = vec![vec![Field::ZERO; 1 << batch.variables]; batch.columns];
    let mut power = Field::ONE;
    for request in batch.requests {
        for (row, entry) in weights[request.column].iter_mut().enumerate() {
            *entry = *entry + power * basis(request.point, row);
        }
        power = power * alpha;
    }

    let mut rounds = Vec::new();
    for step in 0..batch.variables {
        let half = 1 << (batch.variables - step - 1);
        let mut coefficients = [Field::ZERO; 3];
        for (column, weight) in columns.iter().zip(&weights) {
            for row in 0..half {
                let x = column[row];
                let dx = column[row + half] - x;
                let y = weight[row];
                let dy = weight[row + half] - y;
                coefficients[0] = coefficients[0] + x * y;
                coefficients[1] = coefficients[1] + x * dy + dx * y;
                coefficients[2] = coefficients[2] + dx * dy;
            }
        }
        let mut round = Round {
            coefficients,
            nonce: 0,
        };
        let next = loop {
            let hash = round_digest(state, step, &round);
            if hash[16] & 3 == 0 {
                break hash;
            }
            round.nonce += 1;
        };
        state = next;
        let r = scalar(&state);
        for column in columns.iter_mut().chain(&mut weights) {
            for row in 0..half {
                column[row] = column[row] * (Field::ONE - r) + column[row + half] * r;
            }
            column.truncate(half);
        }
        rounds.push(round);
    }
    (rounds, columns.iter().map(|column| column[0]).collect())
}

#[test]
fn two_segments_reduce_shared_and_interior_points_to_one_opening() {
    let table = vec![
        (0..8).map(|i| elem(5 + i * i)).collect::<Vec<_>>(),
        (0..8).map(|i| elem(MODULUS - 1 - 7 * i)).collect(),
        (0..8).map(|i| elem(3 + 2 * i * i * i)).collect(),
    ];
    let left = [elem(7), elem(11), elem(37)];
    let right = [elem(13), elem(0), elem(17)];
    let lookup = [elem(17), elem(23), elem(1)];
    let points = [
        (0, &left),
        (1, &left),
        (0, &right),
        (1, &right),
        (2, &lookup),
    ];
    let requests: Vec<_> = points
        .into_iter()
        .map(|(column, point)| Request {
            column,
            point,
            value: read(&table[column], point),
        })
        .collect();
    let batch = Batch {
        context: [46; 32],
        commitment: b"boundary-commitment",
        columns: table.len(),
        variables: 3,
        requests: &requests,
    };
    let (rounds, mut evaluations) = dense_records(&batch, &table);
    let mut calls = 0;
    let reduction = Reduction {
        rounds: &rounds,
        evaluations: &evaluations,
    };
    verify(&batch, &reduction, |opening| {
        calls += 1;
        opening.commitment == batch.commitment
            && opening.point.len() == batch.variables
            && table
                .iter()
                .map(|column| read(column, opening.point))
                .eq(opening.evaluations.iter().copied())
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(verify(&batch, &reduction, |_| false), Err(Error::Opening));
    let other = Batch {
        commitment: b"different-commitment",
        ..batch
    };
    assert!(verify(&other, &reduction, |_| panic!(
        "a changed root must invalidate the reduction"
    ))
    .is_err());

    evaluations[0] = evaluations[0] + Field::ONE;
    let changed = Reduction {
        rounds: &rounds,
        evaluations: &evaluations,
    };
    assert_eq!(
        verify(&batch, &changed, |_| panic!("invalid terminal")),
        Err(Error::Terminal)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn metal_reduces_a_resident_group_with_the_verifiers_transcript() {
    let device = metal::Metal::new().unwrap();
    for n in [0, 1, 3, 8, 9] {
        let width = 4;
        let table: Vec<Vec<Field>> = (0..width)
            .map(|j| {
                (0..1 << n)
                    .map(|i| {
                        let x = (i as u128 + 11) * (i as u128 + 17 * j as u128);
                        if (i + j) % 3 == 0 {
                            elem(MODULUS - 1 - x)
                        } else {
                            elem(x)
                        }
                    })
                    .collect()
            })
            .collect();
        let input: Vec<_> = table.iter().flatten().copied().collect();
        let columns = device.upload(width, n, &input).unwrap();
        for segment in [19u8, 20] {
            let dims: Vec<Vec<Field>> = (0..5)
                .map(|j| (0..n).map(|i| elem((i + 3 * j + 17) as u128)).collect())
                .collect();
            let requests: Vec<_> = [3, 1, 3, 0, 1]
                .into_iter()
                .zip(&dims)
                .map(|(column, point)| Request {
                    column,
                    point,
                    value: read(&table[column], point),
                })
                .collect();
            let batch = Batch {
                context: [segment; 32],
                commitment: b"same group kept on GPU",
                columns: width,
                variables: n,
                requests: &requests,
            };
            let record = device.reduce(&batch, &columns).unwrap();
            let actual = record.reduction();
            let (rounds, values) = dense_records(&batch, &table);
            assert_eq!(actual.evaluations, values);
            for (gpu, cpu) in actual.rounds.iter().zip(rounds) {
                assert_eq!(gpu.coefficients, cpu.coefficients);
                assert_eq!(gpu.nonce, cpu.nonce);
            }
            verify(&batch, &actual, |opening| {
                table
                    .iter()
                    .map(|column| read(column, opening.point))
                    .eq(opening.evaluations.iter().copied())
            })
            .unwrap();
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn akita_binary_compression_matches_ordinary_polynomial_products() {
    fn reference(source: &[Field], key: &[Field], dim: usize) -> Vec<Field> {
        let mut ordinary = vec![Field::ZERO; 2 * dim];
        for (position, digit) in (0..128)
            .flat_map(|bit| {
                source.iter().map(move |&value| {
                    let x = field_integer(value);
                    x != 0 && ((MODULUS - x) >> bit) & 1 != 0
                })
            })
            .enumerate()
        {
            if digit {
                let base = position / dim * dim;
                for j in 0..dim {
                    let k = position % dim + j;
                    ordinary[k] = ordinary[k] - key[base + j];
                }
            }
        }
        (0..dim).map(|i| ordinary[i] - ordinary[dim + i]).collect()
    }

    let metal = metal::Metal::new().unwrap();
    let mut state = 456u128;
    let mut next = || {
        state = state
            .wrapping_mul(0x12fa_3de6_daa9_a932_8dba_32d1_31eb_a397)
            .wrapping_add(1);
        elem(state)
    };
    for count in [32, 64, 512] {
        let source: Vec<_> = (0..count)
            .map(|i| match i % 7 {
                0 => Field::ZERO,
                1 => Field::ONE,
                2 => elem(MODULUS - 1),
                _ => next(),
            })
            .collect();
        let seed = [31; 32];
        let key = metal.setup(seed, 128 * count).unwrap();
        let mut prefix = vec![[0; 16]; 128 * count];
        setup_prefix(seed, &mut prefix);
        let prefix: Vec<_> = prefix
            .into_iter()
            .map(|b| Field::from_bytes(b).unwrap())
            .collect();
        let input = metal.upload(count, 0, &source).unwrap();
        let expected: Vec<_> = reference(&reference(&source, &prefix, 32), &prefix[..128 * 32], 16)
            .iter()
            .flat_map(|x| x.to_bytes())
            .collect();
        assert_eq!(
            metal.compress(&input, &key).unwrap().root().as_slice(),
            expected
        );
        if count == 512 {
            let mut times: Vec<_> = (0..5)
                .map(|_| {
                    let start = std::time::Instant::now();
                    std::hint::black_box(metal.compress(&input, &key).unwrap());
                    start.elapsed()
                })
                .collect();
            times.sort_unstable();
            eprintln!("Akita compression D32→D16, {count} inputs: {:?}", times[2]);
        }
    }
}

#[test]
fn akita_setup_matches_shake256_page_vectors() {
    let mut prefix = vec![[0; 16]; 8193];
    setup_prefix([31; 32], &mut prefix);
    assert_eq!(
        u128::from_le_bytes(prefix[0]),
        0x0d1d9873e4f6b1491cc9ebf9fb5e1bbe
    );
    assert_eq!(
        u128::from_le_bytes(prefix[8]),
        0x3ead95364fde3f8f43b633ed284b9a0e
    );
    assert_eq!(
        u128::from_le_bytes(prefix[9]),
        0x51dd2abedbebfabcede8fc0bbc6196f4
    );
    assert_eq!(
        u128::from_le_bytes(prefix[4095]),
        0x7de0ddc231b108bdd023e2134c9ccfe8
    );
    assert_eq!(
        u128::from_le_bytes(prefix[4096]),
        0xab181201996b971d8c75d92b6a81217d
    );
    assert_eq!(
        u128::from_le_bytes(prefix[8192]),
        0x8e27fce0d7150bce486651b4c798a330
    );
}

#[cfg(target_os = "macos")]
#[test]
fn seeded_akita_root_matches_external_vector() {
    let metal = metal::Metal::new().unwrap();
    let mut source = [Field::ZERO, Field::ONE, elem(MODULUS - 1)].repeat(170);
    source.extend([elem(123456789), elem(MODULUS / 2)]);
    let key = metal.setup([31; 32], 512 * 128).unwrap();
    let image = metal.upload(4, 7, &source).unwrap();
    let result = metal.compress(&image, &key).unwrap();
    let expected: [u128; 16] = [
        0x39cc7aa6125f2358a4aff0a47b11f92d,
        0x387ab5f2f5c55bb3f4c476f1190ff4e7,
        0x7f67df0a284dab8c0366f261c2b16a62,
        0xa4e51d613833fd4a508c638e8ba19be2,
        0x173adac7faf31efa4f55162f2c47bda5,
        0xf0bfed353b0997699a449f810df245c5,
        0x77730d93049209d1f10368cb6f50594f,
        0x0effcb292157f5cf4fbec51be28be19a,
        0xd8d7422eaff2e88111d4f4e9ae4c1d23,
        0x75efb8a3fc6428e9c91b5b77483fe854,
        0x5c1e8d53578040fcc711eb0145cbb6f5,
        0x9474ca51a0afe2d0bc63df5c4dfee9a0,
        0xdf2dde31fc0e88f9040e3ac5571db9eb,
        0x625ce9dfde01d26e5114f0de813006b3,
        0x84ac8126e95f29bf149faa9d77ed8b6a,
        0xa1329e9b0f39522a787832ab9f21cdb3,
    ];
    assert_eq!(
        result.root().as_slice(),
        expected
            .into_iter()
            .flat_map(u128::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let short_key = metal.setup([31; 32], 512 * 128 - 1).unwrap();
    assert!(metal.compress(&image, &short_key).is_err());
    let oversized = metal.upload(1024, 0, &[Field::ZERO; 1024]).unwrap();
    assert!(metal.compress(&oversized, &key).is_err());
}

#[cfg(target_os = "macos")]
fn product(out: &mut [Field], key: &[Field], shift: usize, digit: Field) {
    let dim = out.len();
    for (j, &entry) in key.iter().enumerate() {
        let k = j + shift;
        if k < dim {
            out[k] = out[k] + entry * digit;
        } else {
            out[k - dim] = out[k - dim] - entry * digit;
        }
    }
}
#[cfg(target_os = "macos")]
fn pack_field(x: Field, bits: usize, levels: usize) -> impl Iterator<Item = Field> {
    let base = 1u128 << bits;
    let threshold = if bits * levels == 128 {
        (MODULUS / 2).min((base / 2 - 1) * (u128::MAX / (base - 1)))
    } else {
        MODULUS / 2
    };
    let n = field_integer(x);
    let (mut low, mut high) = if n > threshold {
        let u = n.wrapping_sub(MODULUS);
        (u, u128::MAX)
    } else {
        (n, 0)
    };
    (0..levels).map(move |_| {
        let digit = (low % base) as i128;
        let digit = if digit >= base as i128 / 2 {
            digit - base as i128
        } else {
            digit
        };
        if digit < 0 {
            let (next, carry) = low.overflowing_add((-digit) as u128);
            low = next;
            high = high.wrapping_add(u128::from(carry));
        } else {
            low -= digit as u128;
        }
        low = (low >> bits) | (high << (128 - bits));
        high = ((high as i128) >> bits) as u128;
        if digit < 0 {
            Field::ZERO - elem((-digit) as u128)
        } else {
            elem(digit as u128)
        }
    })
}
#[cfg(target_os = "macos")]
fn compress(values: &[Field], prefix: &[Field], d: usize) -> Vec<Field> {
    let mut result = vec![Field::ZERO; d];
    for (k, x) in (0..128)
        .flat_map(|bit| {
            values
                .iter()
                .map(move |&x| (field_integer(Field::ZERO - x) >> bit) & 1)
        })
        .enumerate()
    {
        if x == 1 {
            product(
                &mut result,
                &prefix[k / d * d..k / d * d + d],
                k % d,
                Field::ZERO - Field::ONE,
            );
        }
    }
    result
}

#[cfg(target_os = "macos")]
#[test]
fn k16_commitment_matches_scalar_two_tier_ajtai() {
    let metal = metal::Metal::new().unwrap();
    for (da, db, p, bits, depth, slices) in [(128, 64, 8, 4, 32, 2), (512, 128, 4, 3, 43, 2)] {
        let (columns, rows, ra, rb) = (3usize, 777usize, 2usize, 2usize);
        let layout = metal::K16Layout {
            inner_dimension: da as u32,
            inner_positions: p as u32,
            inner_rank: ra as u32,
            outer_dimension: db as u32,
            outer_rank: rb as u32,
            slices: slices as u32,
            digit_bits: bits as u32,
            digits: depth as u32,
        };
        let entries: Vec<_> = (0..rows * columns)
            .map(|i| {
                if i % 13 == 0 {
                    255
                } else {
                    ((i * i + i / 101) % 16) as u8
                }
            })
            .collect();
        let size = layout
            .setup_coefficients(columns as u32, rows as u32)
            .unwrap();
        let mut bytes = vec![[0; 16]; size];
        let seed = [45; 32];
        setup_prefix(seed, &mut bytes);
        let prefix: Vec<_> = bytes
            .into_iter()
            .map(|x| Field::from_bytes(x).unwrap())
            .collect();
        let prepared = metal.setup(seed, size).unwrap();
        let key = metal
            .prepare_k16(&prepared, &layout, columns as u32, rows as u32)
            .unwrap();
        let source = metal
            .selectors(columns as u32, rows as u32, &entries)
            .unwrap();
        assert!(metal.selectors(1, 1, &[16]).is_err());
        let root = metal.commit_k16(&source, &key).unwrap();
        let block_indices = da * p / 16;
        let blocks = rows.div_ceil(block_indices);
        let mut inner = vec![vec![Field::ZERO; da]; columns * blocks * ra];
        for (c, column) in entries.chunks(rows).enumerate() {
            for (i, &entry) in column
                .iter()
                .enumerate()
                .filter(|&(_, &entry)| entry != 255)
            {
                let index = (i % block_indices) * 16 + usize::from(entry);
                let (position, rotation) = (index / da, index % da);
                for a in 0..ra {
                    let matrix = (a * p + position) * da;
                    product(
                        &mut inner[(c * blocks + i / block_indices) * ra + a],
                        &prefix[matrix..matrix + da],
                        rotation,
                        Field::ONE,
                    );
                }
            }
        }
        let capacity = blocks.div_ceil(slices);
        let width = columns * capacity * ra * (da / db) * depth;
        let mut outer = vec![vec![Field::ZERO; db]; slices * rb];
        for (s, out) in outer.chunks_mut(rb).enumerate() {
            let (start, end) = (s * blocks / slices, (s + 1) * blocks / slices);
            for c in 0..columns {
                for b in start..end {
                    for a in 0..ra {
                        for (subring, coefficients) in
                            inner[(c * blocks + b) * ra + a].chunks(db).enumerate()
                        {
                            let col = (((c * capacity + b - start) * ra + a) * (da / db) + subring)
                                * depth;
                            for (j, &x) in coefficients.iter().enumerate() {
                                for (k, digit) in pack_field(x, bits, depth).enumerate() {
                                    for (row, target) in out.iter_mut().enumerate() {
                                        let at = (row * width + col + k) * db;
                                        product(target, &prefix[at..at + db], j, digit);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let final_image = compress(&compress(&outer.concat(), &prefix, 32), &prefix, 16);
        let bytes: Vec<_> = final_image.into_iter().flat_map(Field::to_bytes).collect();
        assert_eq!(root.root().as_slice(), bytes);
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "timing for a resident 47-column commitment"]
fn benchmark_k16_root() {
    let (columns, indices) = (47, 65536);
    let layout = metal::K16Layout {
        inner_dimension: 128,
        inner_positions: 128,
        inner_rank: 1,
        outer_dimension: 64,
        outer_rank: 1,
        slices: 4,
        digit_bits: 4,
        digits: 33,
    };
    let opening_layout = metal::OpeningLayout {
        chunks: 8,
        retained_dimension: 64,
        matrix_dimension: 64,
        matrix_rank: 1,
        digit_bits: 4,
        digits: 33,
    };
    let metal = metal::Metal::new().unwrap();
    let before_setup = std::time::Instant::now();
    let setup = metal
        .setup(
            [19; 32],
            layout
                .opening_setup_coefficients(columns, indices, &opening_layout)
                .unwrap(),
        )
        .unwrap();
    let key = metal
        .prepare_k16(&setup, &layout, columns, indices)
        .unwrap();
    eprintln!("K16 setup and transform: {:?}", before_setup.elapsed());
    let entries: Vec<_> = (0..columns * indices)
        .map(|i| ((i + i / 91) % 16) as u8)
        .collect();
    let source = metal.selectors(columns, indices, &entries).unwrap();
    let root = metal.commit_k16(&source, &key).unwrap();
    let opening_key = root.opening_key(&opening_layout).unwrap();
    let mut times = Vec::new();
    for _ in 0..5 {
        let start = std::time::Instant::now();
        let actual = metal.commit_k16(&source, &key).unwrap();
        times.push(start.elapsed());
        assert_eq!(actual.root(), root.root());
    }
    times.sort_unstable();
    eprintln!(
        "K16 {columns} × {indices} selectors, complete root: {:?}",
        times[2]
    );
    let points: Vec<_> = (0..columns)
        .map(|column| {
            let row = 12345;
            let index = 16 * row + u32::from(entries[(column * indices + row) as usize]);
            (0..20)
                .rev()
                .map(|bit| elem(u128::from((index >> bit) & 1)))
                .collect::<Vec<_>>()
        })
        .collect();
    let requests: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(column, point)| Request {
            column,
            point,
            value: Field::ONE,
        })
        .collect();
    let context = [18; 32];
    let mut combined = Vec::new();
    let mut reduction = Vec::new();
    let mut preparation = Vec::new();
    let mut folds = Vec::new();
    let mut witnesses = Vec::new();
    let mut successors = Vec::new();
    let mut root_handoff = Vec::new();
    let mut range_times = Vec::new();
    let mut successor_key = None;
    let successor_layout = metal::K16Layout {
        inner_dimension: 64,
        inner_positions: 128,
        inner_rank: 1,
        outer_dimension: 64,
        outer_rank: 1,
        slices: 4,
        digit_bits: 4,
        digits: 33,
    };
    let schedule = metal::RootSchedule {
        descriptor: &[77; 48],
        commitment_header: &[39; 96],
        evaluation_work: 2,
        fold_work: 5,
        response_attempts: 4,
        family: metal::SparseFamily { ones: 8, twos: 8 },
    };
    let fold_layout = metal::FoldLayout {
        chunks: 8,
        digit_bits: 4,
        digits: 4,
        coefficient_bound: 32767,
    };
    for trial in 0..6 {
        let start = std::time::Instant::now();
        let group = metal.commit_k16(&source, &key).unwrap();
        let pivot = std::time::Instant::now();
        let records = group.reduce(context, &requests).unwrap();
        let done = std::time::Instant::now();
        if trial != 0 {
            combined.push(done - start);
            reduction.push(done - pivot);
        }
        verify(
            &group.batch(context, &requests),
            &records.reduction(),
            |opening| {
                let start_opening = std::time::Instant::now();
                let prepared = group.prepare_opening(opening, &opening_key).unwrap();
                let fold = std::time::Instant::now();
                let mut folded = prepared.fold_root(&fold_layout, &schedule).unwrap();
                let end = std::time::Instant::now();
                let proof = folded.response.witness(4, 33, 4096).unwrap();
                let complete = std::time::Instant::now();
                if successor_key.is_none() {
                    eprintln!(
                        "K16 successor witness: {} live coefficients",
                        proof.live_len()
                    );
                    successor_key = Some(
                        metal::SuccessorKey::prepare(
                            &setup,
                            proof.live_len(),
                            &successor_layout,
                            4,
                            2,
                        )
                        .unwrap(),
                    );
                }
                let start_commit = std::time::Instant::now();
                let committed = proof.commit(successor_key.as_ref().unwrap()).unwrap();
                if trial != 0 {
                    let now = std::time::Instant::now();
                    successors.push(now - start_commit);
                    root_handoff.push(now - start);
                }
                if trial != 0 {
                    preparation.push(fold - start_opening);
                    folds.push(end - fold);
                    witnesses.push(complete - end);
                }
                let work = vec![2; proof.padded_len().ilog2() as usize];
                let stage = metal::Stage1Schedule {
                    basis: 16,
                    ring_bits: 6,
                    row_variables: 5,
                    switch_work: [2; 3],
                    round_work: &[&work, &work],
                    interstage_work: &[2],
                };
                let start = std::time::Instant::now();
                std::hint::black_box(committed.stage1(&mut folded, &stage).unwrap());
                if trial != 0 {
                    range_times.push(start.elapsed());
                }
                true
            },
        )
        .unwrap();
    }
    combined.sort_unstable();
    reduction.sort_unstable();
    eprintln!(
        "K16 root and reduction: {:?}, reduction alone: {:?}",
        combined[2], reduction[2]
    );
    preparation.sort_unstable();
    eprintln!("K16 packed opening through D/H: {:?}", preparation[2]);
    folds.sort_unstable();
    eprintln!(
        "K16 eight-chunk Z plus packing and A quotients (B/D formed earlier): {:?}",
        folds[2]
    );
    witnesses.sort_unstable();
    eprintln!(
        "K16 eight-chunk successor witness assembly: {:?}",
        witnesses[2]
    );
    successors.sort_unstable();
    eprintln!("K16 recursive successor root: {:?}", successors[2]);
    root_handoff.sort_unstable();
    eprintln!(
        "K16 arithmetic from root through successor root: {:?}",
        root_handoff[2]
    );
    range_times.sort_unstable();
    eprintln!("K16 basis-16 root Stage 1: {:?}", range_times[2]);
}

#[cfg(target_os = "macos")]
#[test]
fn qwen_checkpoint_projection_digits_use_one_committed_source() {
    fn tensor(name: &str) -> Vec<i64> {
        let file = include_bytes!("../../../models/qwen3-tiny/model.safetensors");
        let end = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let text = std::str::from_utf8(&file[8..end]).unwrap();
        let name = format!("\"{name}\"");
        let record = text.split_once(&name).unwrap().1.split_once('}').unwrap().0;
        let offsets = record.split_once("\"data_offsets\"").unwrap().1;
        let (start, stop) = offsets
            .split_once('[')
            .unwrap()
            .1
            .split_once(']')
            .unwrap()
            .0
            .split_once(',')
            .unwrap();
        let start = start.trim().parse::<usize>().unwrap();
        let stop = stop.trim().parse::<usize>().unwrap();
        file[end + start..end + stop]
            .chunks_exact(4)
            .map(|word| {
                (f64::from(f32::from_le_bytes(word.try_into().unwrap())) * 16384.0).round() as i64
            })
            .collect()
    }
    let embeddings = tensor("model.embed_tokens.weight");
    let query = tensor("model.layers.0.self_attn.q_proj.weight");
    assert_eq!(query.len(), 64 * 64);
    let mut selectors: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
    for token in [4, 7, 11, 17, 31] {
        let input = &embeddings[64 * token..64 * (token + 1)];
        for weights in query.chunks_exact(64) {
            let product: i64 = weights.iter().zip(input).map(|(w, x)| w * x).sum();
            let rounded = product.signum() * ((product.abs() + 8192) / 16384);
            let key = 2 * (product - 16384 * rounded) + 16383 + rounded.signum();
            assert!((0..32767).contains(&key));
            for (digit, column) in selectors.iter_mut().enumerate() {
                column.push(((key >> (4 * digit)) & 15) as u8);
            }
        }
    }

    let metal = metal::Metal::new().unwrap();
    let layout = metal::K16Layout {
        inner_dimension: 128,
        inner_positions: 8,
        inner_rank: 2,
        outer_dimension: 64,
        outer_rank: 1,
        slices: 1,
        digit_bits: 4,
        digits: 33,
    };
    let layouts =
        [(64, 1), (128, 1), (64, 8)].map(|(retained_dimension, chunks)| metal::OpeningLayout {
            chunks,
            retained_dimension,
            matrix_dimension: 64,
            matrix_rank: 2,
            digit_bits: 4,
            digits: 33,
        });
    let size = layouts
        .iter()
        .map(|d| layout.opening_setup_coefficients(4, 320, d).unwrap())
        .max()
        .unwrap();
    let seed = [74; 32];
    let setup = metal.setup(seed, size).unwrap();
    let mut prefix = vec![[0; 16]; size];
    setup_prefix(seed, &mut prefix);
    let prefix: Vec<_> = prefix
        .into_iter()
        .map(|b| Field::from_bytes(b).unwrap())
        .collect();
    for rows in [1usize, 2, 7, 320] {
        let mut inputs = selectors
            .iter()
            .map(|col| col[..rows].to_vec())
            .collect::<Vec<_>>();
        if rows > 2 {
            inputs[0][1] = 255;
        }
        let columns = inputs.len();
        let key = metal
            .prepare_k16(&setup, &layout, columns as u32, rows as u32)
            .unwrap();
        let source = metal
            .selectors(columns as u32, rows as u32, &inputs.concat())
            .unwrap();
        let committed = metal.commit_k16(&source, &key).unwrap();
        let n = rows.next_power_of_two().ilog2() as usize + 4;
        let table = inputs
            .iter()
            .map(|values| {
                let mut table = vec![Field::ZERO; 1 << n];
                for (i, &value) in values.iter().enumerate().filter(|&(_, &x)| x < 16) {
                    table[16 * i + value as usize] = Field::ONE;
                }
                table
            })
            .collect::<Vec<_>>();
        let points: Vec<_> = (0..5)
            .map(|j| {
                (0..n)
                    .map(|i| elem((17 + i + 23 * j) as u128))
                    .collect::<Vec<_>>()
            })
            .collect();
        let requests: Vec<_> = points
            .iter()
            .enumerate()
            .map(|(j, point)| {
                let column = j % columns;
                Request {
                    column,
                    point,
                    value: read(&table[column], point),
                }
            })
            .collect();
        let context = [29; 32];
        let batch = committed.batch(context, &requests);
        let gpu = committed.reduce(context, &requests).unwrap();
        let actual = gpu.reduction();
        let (rounds, expected) = dense_records(&batch, &table);
        assert_eq!(actual.evaluations, expected);
        for (gpu, cpu) in actual.rounds.iter().zip(rounds) {
            assert_eq!(gpu.coefficients, cpu.coefficients);
            assert_eq!(gpu.nonce, cpu.nonce);
        }
        verify(&batch, &actual, |opening| {
            assert!(table
                .iter()
                .map(|column| read(column, opening.point))
                .eq(opening.evaluations.iter().copied()));
            for layout in &layouts {
                if layout.chunks > 1 && rows < 320 {
                    continue;
                }
                let retained = layout.retained_dimension as usize;
                let key = committed.opening_key(layout).unwrap();
                let claim = Opening { ..opening };
                let prepared = committed.prepare_opening(claim, &key).unwrap();
                assert_eq!(prepared.session(), &opening.session);
                assert_eq!(prepared.evaluations(), opening.evaluations);
                // Independently form E, expand balanced digits, apply D by ordinary
                // polynomial products, and perform the two binary compression maps.
                let d = 64;
                let depth = 33;
                let positions = 8;
                let ring = 128;
                let block_stride = ring * positions;
                let blocks = (rows * 16).div_ceil(block_stride);
                let pack = ring / retained;
                let pack_bits = pack.ilog2() as usize;
                let mut padded =
                    vec![Field::ZERO; block_stride.ilog2().saturating_sub(n as u32) as usize];
                padded.extend(opening.point);
                let start = padded.len() - block_stride.ilog2() as usize;
                let positions_point = &padded[start..start + positions.ilog2() as usize];
                let pack_point = &padded[padded.len() - pack_bits..];
                let mut partials = vec![Field::ZERO; columns * blocks * retained];
                for (column, source) in inputs.iter().enumerate() {
                    for (row, &digit) in source.iter().enumerate().filter(|&(_, &digit)| digit < 16)
                    {
                        let index = 16 * row + digit as usize;
                        let block = index / block_stride;
                        let position = index / ring % positions;
                        let coefficient = index % ring;
                        let slot = (column * blocks + block) * retained + coefficient / pack;
                        partials[slot] = partials[slot]
                            + basis(positions_point, position)
                                * basis(pack_point, coefficient % pack);
                    }
                }
                let d_input =
                    chunk_order(&partials, columns, blocks, retained, layout.chunks as usize);
                let width = d_input.len() / d * depth;
                let mut image = vec![Field::ZERO; 2 * d];
                for (ring_index, coefficients) in d_input.chunks_exact(d).enumerate() {
                    for (j, &x) in coefficients
                        .iter()
                        .enumerate()
                        .filter(|&(_, &x)| x != Field::ZERO)
                    {
                        for (digit, value) in pack_field(x, 4, depth).enumerate() {
                            for (row, target) in image.chunks_mut(d).enumerate() {
                                let base = (row * width + ring_index * depth + digit) * d;
                                product(target, &prefix[base..base + d], j, value);
                            }
                        }
                    }
                }
                let expected: Vec<_> = compress(&compress(&image, &prefix, 32), &prefix, 16)
                    .into_iter()
                    .flat_map(Field::to_bytes)
                    .collect();
                assert_eq!(prepared.payload().as_slice(), expected);
                if rows == 320 && retained == 64 {
                    check_packed_fold(
                        &metal,
                        &prepared,
                        &inputs,
                        &partials,
                        &prefix,
                        layout.chunks as usize,
                        &setup,
                    );
                }
                let mut wrong = opening.evaluations.to_vec();
                wrong[0] = wrong[0] + Field::ONE;
                let claim = Opening {
                    evaluations: &wrong,
                    ..opening
                };
                assert!(committed.prepare_opening(claim, &key).is_err());
            }
            true
        })
        .unwrap();
        let different_root = Batch {
            commitment: &[0; 256],
            ..batch
        };
        assert!(verify(&different_root, &actual, |_| panic!("changed root")).is_err());
    }
}

#[cfg(target_os = "macos")]
fn check_packed_fold(
    metal: &metal::Metal,
    opening: &metal::PreparedOpening<'_>,
    selectors: &[Vec<u8>],
    partials: &[Field],
    prefix: &[Field],
    chunks: usize,
    setup: &metal::Setup<'_>,
) {
    struct Term {
        exponent: u16,
        coefficient: i8,
    }
    let (ring, retained, positions, blocks) = (128, 64, 8, 5);
    let terms: Vec<_> = (0..selectors.len() * blocks)
        .map(|i| {
            [
                Term {
                    exponent: 0,
                    coefficient: -2,
                },
                Term {
                    exponent: (1 + i % 20) as u16,
                    coefficient: 1,
                },
                Term {
                    exponent: (retained - 1 - i % 20) as u16,
                    coefficient: -1,
                },
            ]
        })
        .collect();
    let family = metal::SparseFamily { ones: 2, twos: 1 };
    let mut message = vec![0; family.message_len(retained, terms.len()).unwrap()];
    for (slot, terms) in terms.iter().enumerate() {
        let a = usize::from(terms[1].exponent);
        let b = usize::from(terms[2].exponent);
        let rank = a + b * (b - 1) / 2; // The magnitude-two entry is coordinate zero.
        let slot_bits = (rank << 3) | 6; // Signs in magnitude order: +, -, -.
        for bit in 0..19 {
            let at = slot * 19 + bit;
            message[at / 8] |= (((slot_bits >> bit) & 1) as u8) << (at % 8);
        }
    }
    let mut quotient = vec![Field::ZERO; retained];
    for (partial, terms) in partials.chunks_exact(retained).zip(&terms) {
        for term in terms {
            let magnitude = elem(term.coefficient.unsigned_abs() as u128);
            for (j, &x) in partial.iter().enumerate() {
                let k = j + term.exponent as usize;
                if k >= retained {
                    let value = if term.coefficient < 0 {
                        Field::ZERO - magnitude * x
                    } else {
                        magnitude * x
                    };
                    quotient[k - retained] = quotient[k - retained] + value;
                }
            }
        }
    }
    let ranks = 2;
    let a_width = positions * ring;
    let mut inner = vec![Field::ZERO; selectors.len() * blocks * ranks * ring];
    for (column, source) in selectors.iter().enumerate() {
        for (i, &digit) in source.iter().enumerate().filter(|&(_, &digit)| digit < 16) {
            let at = 16 * i + digit as usize;
            let block = at / a_width;
            let position = at / ring % positions;
            for rank in 0..ranks {
                let matrix = (rank * positions + position) * ring;
                let index = ((column * blocks + block) * ranks + rank) * ring;
                product(
                    &mut inner[index..index + ring],
                    &prefix[matrix..matrix + ring],
                    at % ring,
                    Field::ONE,
                );
            }
        }
    }
    let signed = |value: i32| {
        let abs = elem(value.unsigned_abs() as u128);
        if value < 0 {
            Field::ZERO - abs
        } else {
            abs
        }
    };
    let mut folded_inner = vec![Field::ZERO; ranks * ring];
    for (pair, rows) in inner.chunks_exact(ranks * ring).enumerate() {
        for (row, values) in rows.chunks_exact(ring).enumerate() {
            for t in &terms[pair] {
                let shift = usize::from(t.exponent) * (ring / retained);
                for (j, &value) in values.iter().enumerate() {
                    if shift + j >= ring {
                        let i = row * ring + shift + j - ring;
                        folded_inner[i] =
                            folded_inner[i] + signed(i32::from(t.coefficient)) * value;
                    }
                }
            }
        }
    }
    let matrix_products = |values: &[Field], rank: usize| {
        let dim = 64;
        let depth = 33;
        let width = values.len() / dim * depth;
        let mut high = vec![Field::ZERO; rank * dim];
        let mut image = high.clone();
        for (ring, coefficients) in values.chunks_exact(dim).enumerate() {
            for (shift, &value) in coefficients
                .iter()
                .enumerate()
                .filter(|&(_, &value)| value != Field::ZERO)
            {
                for (digit, value) in pack_field(value, 4, depth).enumerate() {
                    for (row, output) in high.chunks_exact_mut(dim).enumerate() {
                        let key = (row * width + ring * depth + digit) * dim;
                        product(
                            &mut image[row * dim..(row + 1) * dim],
                            &prefix[key..key + dim],
                            shift,
                            value,
                        );
                        for j in dim - shift..dim {
                            output[shift + j - dim] =
                                output[shift + j - dim] + prefix[key + j] * value;
                        }
                    }
                }
            }
        }
        (image, high)
    };
    let (b_image, b_quotient) = matrix_products(&inner, 1);
    let d_input = chunk_order(partials, selectors.len(), blocks, retained, chunks);
    let (d_image, d_quotient) = matrix_products(&d_input, 2);
    {
        let mut z = vec![0i32; chunks * ring * positions];
        for (chunk, target) in z.chunks_exact_mut(ring * positions).enumerate() {
            let start = chunk * blocks / chunks;
            let end = (chunk + 1) * blocks / chunks;
            for (column, source) in selectors.iter().enumerate() {
                for (i, &digit) in source.iter().enumerate().filter(|&(_, &digit)| digit < 16) {
                    let at = 16 * i + digit as usize;
                    let block = at / (positions * ring);
                    if !(start..end).contains(&block) {
                        continue;
                    }
                    let position = at / ring % positions;
                    for term in &terms[column * blocks + block] {
                        let shift = term.exponent as usize * (ring / retained);
                        let k = at % ring + shift;
                        let coeff = i32::from(term.coefficient);
                        target[position * ring + k % ring] +=
                            if k >= ring { -coeff } else { coeff };
                    }
                }
            }
        }
        let bound = z.iter().map(|value| value.unsigned_abs()).max().unwrap();
        assert!(bound > 0);
        let config = metal::FoldLayout {
            chunks: chunks as u32,
            digit_bits: 4,
            digits: 3,
            coefficient_bound: bound,
        };
        let folded = opening.fold_message(&config, family, &message).unwrap();
        let mut digits = vec![0i8; z.len() * 3];
        let mut q = vec![[0u8; 16]; retained + ranks * ring + b_quotient.len() + d_quotient.len()];
        folded.bytes(metal, &mut digits, &mut q);
        let reconstructed: Vec<_> = (0..z.len())
            .map(|i| {
                let base = (i / ring) * 3 * ring + i % ring;
                i32::from(digits[base])
                    + 16 * i32::from(digits[base + ring])
                    + 256 * i32::from(digits[base + 2 * ring])
            })
            .collect();
        assert_eq!(reconstructed, z);
        let mut expected = quotient.clone();
        let mut inner_q = folded_inner.clone();
        for (chunk, entries) in z.chunks_exact(a_width).enumerate() {
            assert!(chunk < chunks);
            for (position, values) in entries.chunks_exact(ring).enumerate() {
                for (shift, &value) in values.iter().enumerate().filter(|&(_, &value)| value != 0) {
                    for rank in 0..ranks {
                        let start = (rank * positions + position) * ring;
                        for j in ring - shift..ring {
                            let at = rank * ring + shift + j - ring;
                            inner_q[at] = inner_q[at] - signed(value) * prefix[start + j];
                        }
                    }
                }
            }
        }
        expected.extend(inner_q);
        expected.extend(&b_quotient);
        expected.extend(&d_quotient);
        assert_eq!(
            q,
            expected
                .iter()
                .copied()
                .map(Field::to_bytes)
                .collect::<Vec<_>>()
        );
        {
            let successor_block = 4096;
            let witness = folded.witness(4, 33, successor_block).unwrap();
            let mut value = Vec::new();
            let z_size = digits.len() / chunks;
            for (chunk, z) in digits.chunks_exact(z_size).enumerate() {
                let first = chunk * blocks / chunks;
                let last = (chunk + 1) * blocks / chunks;
                value.extend(z);
                for (entries, count) in [(partials, retained), (&inner[..], ranks * ring)] {
                    for column in 0..selectors.len() {
                        let offset = column * blocks;
                        append_balanced(
                            &mut value,
                            &entries[(offset + first) * count..(offset + last) * count],
                            64,
                        );
                    }
                }
                if chunks > 1 {
                    value.resize(value.len().next_multiple_of(successor_block as usize), 0);
                }
            }
            let mut tail = 0;
            for (count, dimension) in [retained, ranks * ring, b_quotient.len(), d_quotient.len()]
                .into_iter()
                .zip([retained, ring, 64, 64])
            {
                append_balanced(&mut value, &expected[tail..tail + count], dimension);
                tail += count;
            }
            value.resize(value.len().next_multiple_of(64), 0);
            let mut images = [b_image.clone(), d_image.clone()];
            for dim in [32usize, 16] {
                value.resize(value.len().next_multiple_of(dim), 0);
                let mut quotients = Vec::new();
                for image in &mut images {
                    let mut high = vec![Field::ZERO; dim];
                    let mut remainder = high.clone();
                    for bit in 0..128 {
                        for (coefficient, &field) in image.iter().enumerate() {
                            let set = (field_integer(Field::ZERO - field) >> bit) & 1 != 0;
                            value.push(if set { -1 } else { 0 });
                            if !set {
                                continue;
                            }
                            let at = bit * image.len() + coefficient;
                            let shift = at % dim;
                            let base = at / dim * dim;
                            product(
                                &mut remainder,
                                &prefix[base..base + dim],
                                shift,
                                Field::ZERO - Field::ONE,
                            );
                            for j in dim - shift..dim {
                                high[shift + j - dim] = high[shift + j - dim] - prefix[base + j];
                            }
                        }
                    }
                    *image = remainder;
                    quotients.push(high);
                }
                for quotient in quotients {
                    append_balanced(&mut value, &quotient, dim);
                }
            }
            value.resize(value.len().next_multiple_of(64), 0);
            assert_eq!(witness.live_len(), value.len());
            value.resize(value.len().next_power_of_two(), 0);
            assert_eq!(witness.padded_len(), value.len());
            assert_eq!(witness.bytes(metal), value);
            if chunks == 8 {
                let layout = metal::K16Layout {
                    inner_dimension: 64,
                    inner_positions: 128,
                    inner_rank: 1,
                    outer_dimension: 64,
                    outer_rank: 2,
                    slices: 2,
                    digit_bits: 4,
                    digits: 33,
                };
                let key =
                    metal::SuccessorKey::prepare(setup, witness.live_len(), &layout, 4, 2).unwrap();
                let root = witness.commit(&key).unwrap();
                let expected = successor_reference(&value[..witness.live_len()], prefix);
                assert_eq!(root.root().as_slice(), expected);
                let narrow =
                    metal::SuccessorKey::prepare(setup, witness.live_len(), &layout, 2, 1).unwrap();
                assert!(witness.commit(&narrow).is_err());
                let schedule = metal::RootSchedule {
                    descriptor: &[18; 32],
                    commitment_header: &[11; 64],
                    evaluation_work: 1,
                    fold_work: 2,
                    response_attempts: 3,
                    family,
                };
                let mut root = opening
                    .fold_root(
                        &metal::FoldLayout {
                            coefficient_bound: 4095,
                            ..config
                        },
                        &schedule,
                    )
                    .unwrap();
                let source = root.response.witness(4, 33, successor_block).unwrap();
                let expected = source.bytes(metal);
                let committed = source.commit(&key).unwrap();
                let before = root.transcript.clone();
                let offset = root.argument.len();
                let n = source.padded_len().ilog2() as usize;
                let work = vec![1; n];
                let plan = metal::Stage1Schedule {
                    basis: 16,
                    ring_bits: 6,
                    row_variables: 5,
                    switch_work: [1, 2, 1],
                    round_work: &[&work, &work],
                    interstage_work: &[1],
                };
                let actual = committed.stage1(&mut root, &plan).unwrap();
                let proof = &root.argument[offset..];
                let checked = replay_quartic_pair(before.clone(), proof, &expected).unwrap();
                assert_eq!(actual.alpha, checked.alpha);
                assert_eq!(actual.row_point, checked.row_point);
                assert_eq!(actual.point, checked.point);
                assert_eq!(actual.value, checked.value);
                let mut bad = proof.to_vec();
                *bad.last_mut().unwrap() ^= 1;
                assert!(replay_quartic_pair(before, &bad, &expected).is_none());
            }
        }
        assert!(opening
            .fold_message(
                &metal::FoldLayout {
                    coefficient_bound: bound - 1,
                    ..config
                },
                family,
                &message
            )
            .is_err());
    }
}

#[cfg(target_os = "macos")]
fn append_balanced(output: &mut Vec<i8>, values: &[Field], dim: usize) {
    assert_eq!(values.len() % dim, 0);
    for row in values.chunks_exact(dim) {
        let lanes = row
            .iter()
            .map(|&x| {
                pack_field(x, 4, 33)
                    .map(|digit| {
                        let raw = field_integer(digit);
                        if raw > MODULUS / 2 {
                            -((MODULUS - raw) as i8)
                        } else {
                            raw as i8
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for depth in 0..33 {
            output.extend(lanes.iter().map(|x| x[depth]));
        }
    }
}

#[cfg(target_os = "macos")]
fn chunk_order(
    values: &[Field],
    columns: usize,
    blocks: usize,
    dim: usize,
    chunks: usize,
) -> Vec<Field> {
    let mut output = Vec::new();
    for chunk in 0..chunks {
        let first = chunk * blocks / chunks;
        let last = (chunk + 1) * blocks / chunks;
        for column in 0..columns {
            let base = column * blocks;
            output.extend_from_slice(&values[(base + first) * dim..(base + last) * dim]);
        }
    }
    output
}

#[cfg(target_os = "macos")]
fn successor_reference(witness: &[i8], prefix: &[Field]) -> Vec<u8> {
    let dim = 64;
    let positions = 128;
    let mut inner = Vec::new();
    for block in witness.chunks(dim * positions) {
        let mut image = vec![Field::ZERO; dim];
        for (j, &value) in block.iter().enumerate().filter(|&(_, &value)| value != 0) {
            let raw = elem(value.unsigned_abs() as u128);
            let value = if value < 0 { Field::ZERO - raw } else { raw };
            for (digit, value) in pack_field(value, 4, 2)
                .enumerate()
                .filter(|&(_, v)| v != Field::ZERO)
            {
                let column = (2 * (j / dim) + digit) * dim;
                product(&mut image, &prefix[column..column + dim], j % dim, value);
            }
        }
        inner.push(image);
    }
    let depth = 33;
    let width = inner.len().div_ceil(2) * depth;
    let mut b = Vec::new();
    for slice in 0..2 {
        let start = slice * inner.len() / 2;
        let end = (slice + 1) * inner.len() / 2;
        for row in 0..2 {
            let mut image = vec![Field::ZERO; dim];
            for (block, values) in inner[start..end].iter().enumerate() {
                for (j, &value) in values.iter().enumerate() {
                    for (digit, value) in pack_field(value, 4, depth).enumerate() {
                        let base = (row * width + block * depth + digit) * dim;
                        product(&mut image, &prefix[base..base + dim], j, value);
                    }
                }
            }
            b.extend(image);
        }
    }
    compress(&compress(&b, prefix, 32), prefix, 16)
        .into_iter()
        .flat_map(Field::to_bytes)
        .collect()
}

#[cfg(target_os = "macos")]
fn replay_quartic_pair(
    mut transcript: crate::transcript::Transcript,
    mut bytes: &[u8],
    digits: &[i8],
) -> Option<metal::Stage1> {
    fn fields(
        t: &mut crate::transcript::Transcript,
        input: &mut &[u8],
        n: usize,
    ) -> Option<Vec<Field>> {
        let (read, rest) = input.split_at_checked(n * 16)?;
        let values = read
            .chunks_exact(16)
            .map(|b| Field::from_bytes(b.try_into().ok()?))
            .collect::<Option<Vec<_>>>()?;
        t.absorb(read);
        *input = rest;
        Some(values)
    }
    fn draw(
        t: &mut crate::transcript::Transcript,
        input: &mut &[u8],
        work: u32,
        n: usize,
    ) -> Option<Vec<Field>> {
        let mut wire = Vec::new();
        t.work(work, &mut wire).ok()?;
        *input = input.strip_prefix(wire.as_slice())?;
        t.field_challenges(n).ok()
    }
    fn rounds(
        t: &mut crate::transcript::Transcript,
        input: &mut &[u8],
        eq: &[Field],
        degree: usize,
        mut claim: Field,
    ) -> Option<(Vec<Field>, Field)> {
        let mut point = Vec::new();
        t.absorb(&claim.to_bytes());
        for &tau in eq {
            let coefficients = fields(t, input, degree)?;
            let coin = draw(t, input, 1, 1)?[0];
            let mut power = coin;
            for c in coefficients {
                claim = claim + (power - tau) * c;
                power = power * coin;
            }
            point.push(coin);
        }
        Some((point, claim))
    }
    fn base_value(digit: i8) -> Field {
        let d = i32::from(digit);
        elem((d * (d + 1)) as u128)
    }
    fn leaf(x: Field, index: usize) -> Field {
        (index * 4..index * 4 + 4)
            .fold(Field::ONE, |acc, k| acc * (x - elem((k * (k + 1)) as u128)))
    }
    let (root, rest) = bytes.split_at_checked(256)?;
    bytes = rest;
    transcript.absorb(root);
    let n = digits.len().ilog2() as usize;
    let alpha = draw(&mut transcript, &mut bytes, 1, 1)?[0];
    let mut eq = draw(&mut transcript, &mut bytes, 2, n)?;
    let row_point = draw(&mut transcript, &mut bytes, 1, 5)?;
    let ring = eq.split_off(n - 6);
    eq.splice(..0, ring);
    let (first, claim) = rounds(&mut transcript, &mut bytes, &eq, 2, Field::ZERO)?;
    let children = fields(&mut transcript, &mut bytes, 2)?;
    if children[0] * children[1] != claim {
        return None;
    }
    let weights = |point: &[Field]| {
        let mut values = vec![Field::ONE];
        for &c in point {
            let mut next = values
                .iter()
                .map(|&x| x * (Field::ONE - c))
                .collect::<Vec<_>>();
            next.extend(values.iter().map(|&x| x * c));
            values = next;
        }
        values
    };
    let first_weights = weights(&first);
    for (j, &expected) in children.iter().enumerate() {
        let actual = digits
            .iter()
            .zip(&first_weights)
            .fold(Field::ZERO, |sum, (&d, &w)| {
                sum + leaf(base_value(d), j) * w
            });
        if actual != expected {
            return None;
        }
    }
    let gamma = draw(&mut transcript, &mut bytes, 1, 1)?[0];
    let (point, claim) = rounds(
        &mut transcript,
        &mut bytes,
        &first,
        4,
        children[0] + gamma * children[1],
    )?;
    let value = fields(&mut transcript, &mut bytes, 1)?[0];
    let actual = digits
        .iter()
        .zip(weights(&point))
        .fold(Field::ZERO, |sum, (&d, w)| sum + base_value(d) * w);
    if value != actual || leaf(value, 0) + gamma * leaf(value, 1) != claim || !bytes.is_empty() {
        return None;
    }
    Some(metal::Stage1 {
        alpha,
        row_point,
        point,
        value,
    })
}
