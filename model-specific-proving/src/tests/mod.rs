use super::*;
use crypto_primitives::LiftElement;

#[test]
fn fp119_matches_world_bitz() {
    let mut state = 42u128;
    let mut draw = || {
        state = state
            .wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(1);
        state ^ (state >> 61)
    };
    let edge = [
        0,
        1,
        68,
        69,
        1 << 55,
        1 << 64,
        MODULUS - 1,
        MODULUS,
        u128::MAX,
    ];
    let check = |x: u128, y: u128| {
        let (a, b) = (F::from_u128(x), F::from_u128(y));
        let (c, d) = (Scalar::from(x), Scalar::from(y));
        assert_eq!((a + b).0, (c + d).lift());
        assert_eq!((a - b).0, (c - d).lift());
        assert_eq!((a * b).0, (c * d).lift());
        let integer = i128::from(y as i64);
        assert_eq!(a.times(integer), a * F::from_i128(integer));
    };
    for x in edge {
        for y in edge {
            check(x, y);
        }
    }
    for _ in 0..2000 {
        check(draw(), draw());
    }
}

#[test]
fn parallel_work_selects_the_first_jolt_nonce() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let tag = protocol_tag(b"fp119 work parity");
            for bits in [14, 15, 17] {
                let mut reference = prover_transcript::<Keccak>(&tag, b"");
                let mut parallel = prover_transcript::<Keccak>(&tag, b"");
                reference.grind(bits).unwrap();
                parallel.work(bits).unwrap();
                assert_eq!(reference.narg_string(), parallel.narg_string());
                let expected: Vec<F> = reference.challenge_vector(4).unwrap();
                let actual: Vec<F> = parallel.challenge_vector(4).unwrap();
                assert_eq!(actual, expected);
            }
        });
}

#[test]
fn packed_digits_commit_like_materialized_digits() {
    let shape = Shape::new(8, 8).unwrap();
    let mut a = Advice::new(true).unwrap();
    let mut b = Advice::new(true).unwrap();
    let code = a.pack(shape, 6, |i| i as i128).unwrap();
    for shift in [0, 3] {
        a.digit(shape, code, shift, 3);
        b.column(shape, Width::Unsigned(8), |i| 1 << ((i >> shift) & 7))
            .unwrap();
    }
    a.seal().unwrap();
    b.seal().unwrap();
    let root = |advice: &Advice| {
        Group::new(advice, vec![0, 1])
            .unwrap()
            .commit(advice)
            .unwrap()
            .root
    };
    assert_eq!(root(&a), root(&b));
}

#[test]
fn signed_and_unsigned_openings_keep_their_offsets() {
    let shape = Shape::new(2, 2).unwrap();
    let x = [-5, 8, 4, -1];
    let y = [0, 7, 3, 2];
    let mut a = Advice::new(true).unwrap();
    let x_slot = a.column(shape, Width::Signed(5), |i| x[i].into()).unwrap();
    let y_slot = a
        .column(shape, Width::Unsigned(3), |i| y[i].into())
        .unwrap();
    a.seal().unwrap();
    let group = Group::new(&a, vec![0, 1]).unwrap();
    let root = group.commit(&a).unwrap().root;
    let queries = || {
        let mut requests = Vec::new();
        for (key, v, point) in [(x_slot, x, [3, 5]), (y_slot, y, [7, 11])] {
            let p = point.map(F::from_u64);
            ask(&mut requests, key, &p, shape.eval(&v, &p));
        }
        requests
    };
    let tag = protocol_tag(b"BitZ integer parity");
    let mut prover = prover_transcript::<Keccak>(&tag, &root);
    let proof = group
        .prove(&a, root, queries(), &mut prover)
        .unwrap()
        .finish(&mut Cache::new())
        .unwrap();
    let mut checker = verifier_transcript::<Keccak>(&tag, &root, prover.narg_string());
    group.verify(root, queries(), proof, &mut checker).unwrap();
    checker.check_eof().unwrap();
}

#[test]
fn branch_output_order_is_checked() {
    let tag = protocol_tag(b"branch order parent");
    let domain = b"branch order child";
    let a = Advice::new(false).unwrap();
    let run = |i, io: &mut Channel<'_, '_>| {
        let [answer] = io.values(|| [F::from_u64(i as u64)])?;
        if answer != F::from_u64(i as u64) {
            return Err("incorrect branch output");
        }
        Ok(answer)
    };
    let mut prover = prover_transcript::<Keccak>(&tag, b"");
    let mut messages = Messages::default();
    let expected = Channel::Send(&mut prover, &mut messages, &a)
        .fork(domain, 2, run)
        .unwrap();
    let read = |m: &Messages| -> Result<Vec<F>> {
        let mut t = verifier_transcript::<Keccak>(&tag, b"", prover.narg_string());
        let mut io = Channel::Check(&mut t, m.0.cursor(&m.1, &m.2));
        let outputs = io.fork(domain, 2, run)?;
        io.used()?;
        Ok(outputs)
    };
    assert_eq!(read(&messages), Ok(expected));
    messages.1.swap(0, 1);
    assert!(read(&messages).is_err());
}

#[test]
fn projection_combines_distinct_column_points_at_a_shared_row() {
    let shape = Shape::new(3, 2).unwrap();
    let x = [3, -2, 5, 1, -2, -3];
    let p = Projection {
        weights: &[4, 1, -3, 5],
        bias: &[0, 2],
    };
    let q = Projection {
        weights: &[1, -3, 5, 2],
        bias: &[-1, 0],
    };
    let mut advice = Advice::new(true).unwrap();
    let p_witness = Rounded::apply(&mut advice, shape, 3, p, Some(&x), true).unwrap();
    let q_witness = Rounded::apply(&mut advice, shape, 3, q, Some(&x), true).unwrap();
    advice.seal().unwrap();
    let target = |w: &Rounded, col| {
        let point = [7, 9, col].map(F::from_u64);
        at(&point, shape.eval(w.values().unwrap(), &point))
    };
    let left = target(&p_witness, 11);
    let right = target(&q_witness, 13);
    let tag = protocol_tag(b"shared projection input");
    let mut prover = prover_transcript::<Keccak>(&tag, b"");
    let mut messages = Messages::default();
    let mut io = Channel::Send(&mut prover, &mut messages, &advice);
    let batch = vec![(&p_witness, p, left), (&q_witness, q, right)];
    let claims = projections(&mut io, &mut Vec::new(), shape, 3, &batch, Some(&x)).unwrap();
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].value, shape.eval(&x, &claims[0].point));
}

#[test]
fn normalization_preserves_pending_input_claims() {
    let shape = Shape::new(3, 3).unwrap();
    let x = [21, -12, 4, -16, 13, 11, 4, -14, 3];
    for kind in [NormalizationKind::Layer, NormalizationKind::Rms] {
        let p = NormalizationParameters {
            kind,
            gain: &[16; 3],
            bias: &[0; 3],
            epsilon_variance_units: 5,
        };
        let mut a = Advice::new(true).unwrap();
        let w = Normalized::record(&mut a, shape, 4, p, Some(&x)).unwrap();
        let claim = |v: &[i32], n| {
            let point: Vec<_> = (n..n + 4).map(F::from_u64).collect();
            at(&point, shape.eval(v, &point))
        };
        let claims = [
            claim(w.values().unwrap(), 7),
            claim(w.values().unwrap(), 13),
        ];
        let carry = [claim(&x, 19)];
        let tag = protocol_tag(b"normalization carry");
        let mut t = prover_transcript::<Keccak>(&tag, b"");
        let mut messages = Messages::default();
        let mut io = Channel::Send(&mut t, &mut messages, &a);
        let result = w
            .reverse(&mut io, &mut Vec::new(), p, Some(&x), &claims, &carry)
            .unwrap();
        assert_eq!(shape.eval(&x, &result.point), result.value);
    }
}

#[test]
fn rejects_unsafe_custom_tables() {
    assert!(ActivationTable::new(Activation {
        lower: -2,
        correction: &[0, 0, 0, 1],
    })
    .is_err());
    assert!(ActivationTable::new(Activation {
        lower: i32::MAX - 2,
        correction: &[0, 0, 1, 0],
    })
    .is_err());
    assert!(ActivationTable::new(Activation {
        lower: -2,
        correction: &[1, 2, 3, 0],
    })
    .is_ok());
    assert!(Softmax::new(
        2,
        SoftmaxMask::Full,
        SoftmaxTables {
            probabilities: &[4, 3, 2, 1],
            sums: &[4, 3, 2, 1],
            limit: 8,
        }
    )
    .is_err());
}

#[test]
fn lookup_identity_uses_table_contents() {
    let a = vec![1, 2, 3, 0];
    let b = a.clone();
    assert!(Table::Activation(&a).same(Table::Activation(&b)));
    assert!(!Table::Activation(&a).same(Table::Activation(&[1, 2, 2, 0])));
}

#[test]
fn independent_coefficient_separates_softmax_residual() {
    let z = F::zero();
    let o = F::one();
    // Output residual -7 and row residual +7 cancel at rho=1.
    let mut v = [z; 11];
    v[1] = o;
    v[2] = F::from_u64(7);
    v[8] = -F::from_u64(7);
    v[10] = o;
    let evaluate = |rho| softmax_relation(&v, &[z, z, z, rho], o, o, o, z, z);
    assert_eq!(evaluate(o), z);
    assert_ne!(evaluate(F::from_u64(2)), z);
    assert_ne!(evaluate(F::from_u64(2)), evaluate(F::from_u64(3)));
}

#[test]
fn rejects_footer_width_count_before_decoding() {
    let mut proof = Vec::from(MAGIC);
    proof.extend_from_slice(&16u64.to_le_bytes());
    proof.extend_from_slice(&u64::MAX.to_le_bytes());
    let mut advice = Advice::new(false).unwrap();
    assert!(footer(std::io::Cursor::new(proof), &mut advice).is_err());
}

#[test]
fn activation_checks_only_reachable_entries() {
    assert!(ActivationTable::new(Activation {
        lower: i32::MAX,
        correction: &[0, 1, 0, 0],
    })
    .is_ok());
    assert!(ActivationTable::new(Activation {
        lower: 0,
        correction: &[0],
    })
    .is_err());
    assert!(ActivationTable::new(Activation {
        lower: i32::MAX - 1,
        correction: &[0, 2, 0, 0],
    })
    .is_err());
}

#[test]
fn footer_reads_metadata_once() {
    struct Once {
        file: std::io::Cursor<Vec<u8>>,
        seen: Vec<bool>,
    }
    impl Read for Once {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            let at = self.file.position() as usize;
            let n = self.file.read(out)?;
            if self.seen[at..at + n].iter().any(|&v| v) {
                return Err(std::io::Error::other("metadata reread"));
            }
            self.seen[at..at + n].fill(true);
            Ok(n)
        }
    }
    impl Seek for Once {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            self.file.seek(to)
        }
    }
    let mut file = std::io::Cursor::new(Vec::new());
    Archive::new(&mut file)
        .unwrap()
        .end(&Header {
            widths: vec![],
            messages: Messages::default(),
            transcript: vec![],
            roots: vec![],
        })
        .unwrap();
    let seen = vec![false; file.get_ref().len()];
    let mut advice = Advice::new(false).unwrap();
    advice.layers = vec![0, 0];
    assert!(footer(Once { file, seen }, &mut advice).is_ok());
}

#[test]
fn greedy_batch_matches_direct_integer_comparisons() {
    let shape = Shape::new(35, 3).unwrap();
    let weights = [4, -2, 3, 4, -2, 3, -1, 5, 2, 7, 1, -4, 0, 0, 0];
    let values = [3, -1, 2, -2, 5, 1, 4, 3, -7, 1, 1, 1, -4, 2, 3].repeat(7);
    let cfg = GreedyConfig { positions: 3..35 };
    let head = Greedy::new(&cfg, shape, &weights).unwrap();
    let winners: Vec<_> = values
        .chunks_exact(3)
        .map(|row| {
            let scores: Vec<i128> = weights
                .chunks_exact(3)
                .map(|w| {
                    row.iter()
                        .zip(w)
                        .map(|(&a, &b)| i128::from(a) * i128::from(b))
                        .sum()
                })
                .collect();
            (0..scores.len())
                .max_by_key(|&i| (scores[i], std::cmp::Reverse(i)))
                .unwrap()
        })
        .collect();
    let mut ids = vec![0];
    ids.extend_from_slice(&winners[..34]);
    let next = Some(winners[34]);
    let mut advice = Advice::new(true).unwrap();
    let margins = head.record(&mut advice, &ids, next, Some(&values)).unwrap();
    advice.cut();
    advice.seal().unwrap();
    let tag = protocol_tag(b"greedy batch regression");
    let mut prover = prover_transcript::<Keccak>(&tag, b"");
    let mut messages = Messages::default();
    let mut io = Channel::Send(&mut prover, &mut messages, &advice);
    let mut requests = Vec::new();
    let claims = head
        .reverse(&mut io, &mut requests, &margins, &ids, next, Some(&values))
        .unwrap();
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].value, shape.eval(&values, &claims[0].point));
    assert!(head
        .record(
            &mut Advice::new(true).unwrap(),
            &ids,
            Some((winners[34] + 1) % 5),
            Some(&values)
        )
        .is_err());
    let mut forged_reader = verifier_transcript::<Keccak>(&tag, b"", prover.narg_string());
    let mut forged = Channel::Check(
        &mut forged_reader,
        messages.0.cursor(&messages.1, &messages.2),
    );
    assert!(head
        .reverse(
            &mut forged,
            &mut Vec::new(),
            &margins,
            &ids,
            Some((winners[34] + 1) % 5),
            None
        )
        .is_err());
    let mut verifier = verifier_transcript::<Keccak>(&tag, b"", prover.narg_string());
    let mut io = Channel::Check(&mut verifier, messages.0.cursor(&messages.1, &messages.2));
    let checked = head
        .reverse(&mut io, &mut Vec::new(), &margins, &ids, next, None)
        .unwrap();
    assert_eq!(checked[0].point, claims[0].point);
    assert_eq!(checked[0].value, claims[0].value);
    io.used().unwrap();
}

#[test]
fn softmax_reconstructs_saturation_from_packed_witnesses() {
    for mask in [SoftmaxMask::Full, SoftmaxMask::Causal] {
        for saturated in [false, true] {
            let soft = Softmax::new(
                3,
                mask,
                SoftmaxTables {
                    probabilities: &[4, 2, 0, 0],
                    sums: &[4, 2, 0, 0],
                    limit: 5,
                },
            )
            .unwrap();
            let raw = |r, c| if saturated && r != c { -80i128 } else { 8 };
            let values = soft.eval(2, raw).unwrap();
            assert_eq!(values.excess.is_some(), saturated);
            let probabilities = values.p.clone();
            let mut a = Advice::new(true).unwrap();
            let w = soft.record(&mut a, 2, true, Some(values)).unwrap();
            a.seal().unwrap();
            let row = [F::from_u64(7), F::from_u64(11)];
            let v = [F::from_u64(2), F::from_u64(3), F::from_u64(5), F::zero()];
            let rw = basis(&row);
            let claim = (0..3)
                .flat_map(|r| (0..soft.columns(r)).map(move |c| (r, c)))
                .map(|(r, c)| rw[r] * F::from_i32(probabilities[r * 3 + c]) * v[c])
                .sum();
            let tag = protocol_tag(b"packed softmax overflow");
            let mut t = prover_transcript::<Keccak>(&tag, b"");
            let mut messages = Messages::default();
            let mut requests = Vec::new();
            let mut reads = Vec::new();
            let got = soft
                .reverse(
                    &mut Channel::Send(&mut t, &mut messages, &a),
                    &mut requests,
                    &mut reads,
                    &w,
                    claim,
                    &row,
                    Some(&v),
                    2,
                )
                .unwrap();
            let scores: Vec<i32> = (0..3)
                .flat_map(|r| {
                    (0..3).map(move |c| {
                        if mask == SoftmaxMask::Full || c <= r {
                            raw(r, c) as i32
                        } else {
                            0
                        }
                    })
                })
                .collect();
            assert_eq!(got.0.value, soft.shape.eval(&scores, &got.0.point));
            for q in &requests {
                let storage = &a.slots[q.id.0];
                let expected = storage.shape.eval_by(&q.evaluation.point, |r, c| {
                    a.read(q.id, r * storage.shape.stride() + c) as i128 - storage.width.offset()
                });
                assert_eq!(q.evaluation.value, expected);
            }
            let mut t = verifier_transcript::<Keccak>(&tag, b"", t.narg_string());
            let mut io = Channel::Check(&mut t, messages.0.cursor(&messages.1, &messages.2));
            let checked = soft
                .reverse(
                    &mut io,
                    &mut Vec::new(),
                    &mut Vec::new(),
                    &w,
                    claim,
                    &row,
                    None,
                    2,
                )
                .unwrap();
            assert_eq!(got.0.point, checked.0.point);
            assert_eq!(got.0.value, checked.0.value);
            io.used().unwrap();
        }
    }
}
