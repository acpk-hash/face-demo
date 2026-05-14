use rand::Rng;
use crate::params::*;

pub fn normalize(features: &mut [f32]) {
    let norm: f32 = features.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-10 {
        for x in features.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn encrypt_glwe(features: &[f32], scale: f32) -> Vec<u64> {
    let mut rng = rand::thread_rng();
    let k_plus_1 = K + 1;
    let mut ct = vec![0u64; k_plus_1 * N];

    // Secret key (binary)
    let sk: Vec<u64> = (0..K * N).map(|_| rng.gen_range(0..2u64)).collect();

    // Encode message into body polynomial
    let delta = 1u64 << DELTA_LOG;
    for i in 0..N.min(features.len()) {
        let scaled = (features[i] * scale).round() as i64;
        ct[K * N + i] = (scaled as u64).wrapping_mul(delta);
    }

    // Generate mask polynomials (random)
    for i in 0..K * N {
        ct[i] = rng.gen::<u64>();
    }

    // body += sum(a_i * s_i) in negacyclic ring
    for ki in 0..K {
        for j in 0..N {
            for l in 0..N {
                let idx = (j + l) % N;
                let sign = if j + l >= N { u64::MAX } else { 1u64 };
                let prod = ct[ki * N + l].wrapping_mul(sk[ki * N + j]);
                if sign == u64::MAX {
                    ct[K * N + idx] = ct[K * N + idx].wrapping_sub(prod);
                } else {
                    ct[K * N + idx] = ct[K * N + idx].wrapping_add(prod);
                }
            }
        }
    }

    ct
}

pub fn decrypt_glwe(ct: &[u64], sk: &[u64]) -> Vec<i64> {
    let mut body = vec![0u64; N];
    body.copy_from_slice(&ct[K * N..(K + 1) * N]);

    for ki in 0..K {
        for j in 0..N {
            for l in 0..N {
                let idx = (j + l) % N;
                let sign = if j + l >= N { true } else { false };
                let prod = ct[ki * N + l].wrapping_mul(sk[ki * N + j]);
                if sign {
                    body[idx] = body[idx].wrapping_add(prod);
                } else {
                    body[idx] = body[idx].wrapping_sub(prod);
                }
            }
        }
    }

    let t = 1u64 << T_LOG;
    body.iter().map(|&v| {
        let shifted = v.wrapping_add(1u64 << (DELTA_LOG - 1)) >> DELTA_LOG;
        let modded = shifted & (t - 1);
        if modded >= t / 2 {
            modded as i64 - t as i64
        } else {
            modded as i64
        }
    }).collect()
}

pub fn encrypt_ggsw(features: &[f32], scale: f32) -> Vec<u64> {
    let mut rng = rand::thread_rng();
    let k_plus_1 = K + 1;
    let row_size = k_plus_1 * N;
    let level_size = k_plus_1 * row_size;
    let total = L * level_size;
    let mut data = vec![0u64; total];

    let delta = 1u64 << DELTA_LOG;

    for lev in 0..L {
        let shift = 64 - B * (lev + 1);
        for row in 0..k_plus_1 {
            let offset = lev * level_size + row * row_size;
            // Fill with random (mask)
            for i in 0..row_size {
                data[offset + i] = rng.gen::<u64>();
            }
            // Add scaled message to diagonal
            if row < K {
                // mask row: add -s_row * m * B^(lev+1)
                for i in 0..N.min(features.len()) {
                    let scaled = (features[i] * scale).round() as i64;
                    let val = (scaled as u64).wrapping_mul(delta).wrapping_shl(shift as u32);
                    data[offset + row * N + i] = data[offset + row * N + i].wrapping_add(val);
                }
            } else {
                // body row: add m * B^(lev+1)
                for i in 0..N.min(features.len()) {
                    let scaled = (features[i] * scale).round() as i64;
                    let val = (scaled as u64).wrapping_mul(delta).wrapping_shl(shift as u32);
                    data[offset + K * N + i] = data[offset + K * N + i].wrapping_add(val);
                }
            }
        }
    }

    data
}

pub fn build_cm_ggsw_from_templates(templates: &[Vec<f32>], scale: f32) -> Vec<u64> {
    let w = templates.len();
    let k_plus_1 = K + 1;
    let n_out = K + w;
    let row_size = n_out * N;
    let level_size = k_plus_1 * row_size;
    let total = L * level_size;
    let mut data = vec![0u64; total];

    let mut rng = rand::thread_rng();
    let delta = 1u64 << DELTA_LOG;

    // Normalize templates
    let norm_templates: Vec<Vec<f32>> = templates.iter().map(|t| {
        let mut v = t.clone();
        normalize(&mut v);
        v
    }).collect();

    for lev in 0..L {
        let shift = 64 - B * (lev + 1);
        for row in 0..k_plus_1 {
            let offset = lev * level_size + row * row_size;
            // Fill mask polynomials (shared across w templates)
            for r in 0..K {
                for i in 0..N {
                    data[offset + r * N + i] = rng.gen::<u64>();
                }
            }
            // Fill w body polynomials (one per template)
            for j in 0..w {
                for i in 0..N.min(norm_templates[j].len()) {
                    let scaled = (norm_templates[j][i] * scale).round() as i64;
                    let val = (scaled as u64).wrapping_mul(delta).wrapping_shl(shift as u32);
                    data[offset + (K + j) * N + i] = rng.gen::<u64>();
                    data[offset + (K + j) * N + i] =
                        data[offset + (K + j) * N + i].wrapping_add(val);
                }
            }
        }
    }

    data
}

pub fn get_ciphertext_hex(data: &[u64], max_bytes: usize) -> String {
    let bytes: Vec<u8> = data.iter()
        .take(max_bytes / 8)
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let hex: String = bytes.iter().map(|b| format!("{:02x}", b)).collect();
    if hex.len() > 64 {
        format!("0x{}...{}", &hex[..32], &hex[hex.len()-32..])
    } else {
        format!("0x{}", hex)
    }
}
