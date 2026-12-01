use super::*;

fn r(a: i64, d: i64) -> i32 {
    let q = (i128::from(a).abs() + i128::from(d) / 2) / i128::from(d);
    (q * i128::from(a.signum())) as i32
}

// Token-major scalar oracle. The Metal layout stores each feature's tokens together.
fn project(x: &[Vec<i32>], w: &[i32]) -> Vec<Vec<i32>> {
    x.iter()
        .map(|row| {
            w.chunks_exact(row.len())
                .map(|weight| {
                    let sum = row
                        .iter()
                        .zip(weight)
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum();
                    r(sum, i64::from(SCALE))
                })
                .collect()
        })
        .collect()
}

fn rms(x: &[Vec<i32>], w: &[i32], eps: u64) -> Vec<Vec<i32>> {
    x.iter()
        .map(|row| {
            row.chunks_exact(w.len())
                .flat_map(|part| {
                    let sum: u64 = part.iter().map(|&a| i64::from(a).pow(2) as u64).sum();
                    let n = w.len() as u64;
                    let divisor = ((sum + n / 2) / n + eps).isqrt().max(1) as i64;
                    part.iter()
                        .zip(w)
                        .map(move |(&a, &b)| r(i64::from(a) * i64::from(b), divisor))
                })
                .collect()
        })
        .collect()
}

fn apply_rope(x: &mut [Vec<i32>], d: usize, theta: f64) {
    for (t, row) in x.iter_mut().enumerate() {
        for head in row.chunks_exact_mut(d) {
            let (a, b) = head.split_at_mut(d / 2);
            for (j, (a, b)) in a.iter_mut().zip(b).enumerate() {
                let angle = t as f64 / theta.powf((2 * j) as f64 / d as f64);
                let c = (angle.cos() * f64::from(SCALE)).round() as i64;
                let s = (angle.sin() * f64::from(SCALE)).round() as i64;
                let (x, y) = (i64::from(*a), i64::from(*b));
                *a = r(x * c - y * s, i64::from(SCALE));
                *b = r(x * s + y * c, i64::from(SCALE));
            }
        }
    }
}

fn attention(q: &[Vec<i32>], k: &[Vec<i32>], v: &[Vec<i32>], c: &Config) -> Vec<Vec<i32>> {
    let d = c.head_dim;
    let ratio = c.num_attention_heads / c.num_key_value_heads;
    let scale = i64::from(SCALE);
    let factor = (f64::from(SCALE) / (d as f64).sqrt()).round() as i64;
    q.iter()
        .enumerate()
        .map(|(t, query)| {
            query
                .chunks_exact(d)
                .enumerate()
                .flat_map(|(h, query)| {
                    let start = h / ratio * d;
                    let scores: Vec<_> = k[..=t]
                        .iter()
                        .map(|key| {
                            let dot = query
                                .iter()
                                .zip(&key[start..start + d])
                                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                                .sum();
                            r(i64::from(r(dot, scale)) * factor, scale)
                        })
                        .collect();
                    let maximum = scores.iter().max().copied().unwrap();
                    let weights: Vec<_> = scores
                        .iter()
                        .map(|&score| {
                            let key = (maximum - score + 32) / 64;
                            if key >= 4096 {
                                0
                            } else {
                                (f64::from(1 << 24) * (-f64::from(key) / 256.).exp()).round() as i64
                            }
                        })
                        .collect();
                    let mass = weights.iter().sum();
                    (start..start + d).map(move |f| {
                        let dot = v[..=t]
                            .iter()
                            .zip(&weights)
                            .map(|(row, &w)| i64::from(row[f]) * w)
                            .sum();
                        r(dot, mass)
                    })
                })
                .collect()
        })
        .collect()
}

fn skip(x: &mut [Vec<i32>], residual: Vec<Vec<i32>>) {
    for (row, update) in x.iter_mut().zip(residual) {
        for (x, y) in row.iter_mut().zip(update) {
            *x += y;
        }
    }
}

fn oracle(checkpoint: &Checkpoint, tokens: &[u32], positions: &[u32]) -> Vec<(u32, i64)> {
    let c = &checkpoint.config;
    let scale = i64::from(SCALE);
    let eps = (c.rms_norm_eps * f64::from(SCALE).powi(2)).round().max(1.) as u64;
    let h = c.hidden_size;
    let mut residual: Vec<_> = tokens
        .iter()
        .map(|&t| {
            let t = t as usize;
            checkpoint.embedding[t * h..(t + 1) * h].to_vec()
        })
        .collect();
    for layer in &checkpoint.layers {
        let x = rms(&residual, &layer.input_norm, eps);
        let mut q = rms(&project(&x, &layer.q), &layer.q_norm, eps);
        let mut k = rms(&project(&x, &layer.k), &layer.k_norm, eps);
        let v = project(&x, &layer.v);
        apply_rope(&mut q, c.head_dim, c.rope_theta);
        apply_rope(&mut k, c.head_dim, c.rope_theta);
        let values = attention(&q, &k, &v, c);
        skip(&mut residual, project(&values, &layer.o));
        let x = rms(&residual, &layer.mlp_norm, eps);
        let mut gated = project(&x, &layer.gate);
        let up = project(&x, &layer.up);
        for (row, up) in gated.iter_mut().zip(up) {
            for (g, u) in row.iter_mut().zip(up) {
                let index = r(i64::from(*g), 64);
                let s = if index < -4096 {
                    0
                } else if index > 4096 {
                    *g
                } else {
                    let x = f64::from(index) / 256.;
                    (f64::from(SCALE) * x / (1. + (-x).exp())).round() as i32
                };
                *g = r(i64::from(s) * i64::from(u), scale);
            }
        }
        skip(&mut residual, project(&gated, &layer.down));
    }
    let normalized = rms(&residual, &checkpoint.norm, eps);
    let head = checkpoint.head.as_ref().unwrap_or(&checkpoint.embedding);
    positions
        .iter()
        .map(|&pos| {
            let row = &normalized[pos as usize];
            head.chunks_exact(h)
                .enumerate()
                .map(|(id, weights)| {
                    let raw: i64 = weights
                        .iter()
                        .zip(row)
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum();
                    (id as u32, i64::from(r(raw, scale)))
                })
                .max_by(|(i, a), (j, b)| a.cmp(b).then_with(|| j.cmp(i)))
                .unwrap()
        })
        .collect()
}

#[test]
fn tiny_checkpoint_runs_each_layer_and_matches_the_scalar_oracle() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3-tiny");
    let checkpoint = Checkpoint::load(&root).unwrap();
    let tokens = [17, 42, 29, 784, 3, 0, 1023];
    let positions = [0, 3, 6];
    let expected = oracle(&checkpoint, &tokens, &positions);
    let layers = checkpoint.layers.len();
    let gpu = Executor::new(checkpoint).unwrap();
    let mut observed = 0;
    let result = gpu
        .trace(&tokens, &positions, |segment| {
            assert_eq!(segment.layer, observed);
            assert_eq!(segment.tokens, tokens.len());
            assert_eq!(segment.input.len(), tokens.len() * 64);
            assert_eq!(segment.output.len(), segment.input.len());
            assert_eq!(segment.rounding.gate.len(), tokens.len() * 160);
            assert_eq!(segment.silu_address.len(), tokens.len() * 160);
            assert_eq!(segment.exponential_address.len(), tokens.len().pow(2) * 4);
            observed += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(observed, layers);
    assert_eq!(
        result
            .ids
            .into_iter()
            .zip(result.scores_q14)
            .collect::<Vec<_>>(),
        expected
    );
    assert!(gpu.infer(&tokens, &[7]).is_err());
    assert!(gpu.infer(&[1024], &[0]).is_err());
}
