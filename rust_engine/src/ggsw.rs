use concrete_fft::c64;
use crate::params::*;
use crate::fft::NegacyclicFft;

pub fn signed_decompose_u64(mut v: u64, base_log: usize, levels: usize) -> Vec<u64> {
    let base = 1u64 << base_log;
    let half = base >> 1;
    let mut digits = vec![0u64; levels];
    for l in (1..=levels).rev() {
        let shift = 64 - base_log * l;
        let raw = (v >> shift) & (base - 1);
        let signed = if raw >= half { raw.wrapping_sub(base) } else { raw };
        digits[l - 1] = signed;
        v = v.wrapping_sub(signed.wrapping_shl(shift as u32));
    }
    digits
}

pub fn decompose_glwe(glwe: &[u64], k_plus_1: usize, n: usize, base_log: usize, levels: usize) -> Vec<Vec<u64>> {
    let mut result = vec![vec![0u64; k_plus_1 * n]; levels];
    for poly in 0..k_plus_1 {
        for coeff in 0..n {
            let digits = signed_decompose_u64(glwe[poly * n + coeff], base_log, levels);
            for (l, &d) in digits.iter().enumerate() {
                result[l][poly * n + coeff] = d;
            }
        }
    }
    result
}

pub struct FourierCmGgsw {
    pub data: Vec<c64>,
    pub k: usize,
    pub w: usize,
    pub n: usize,
    pub l: usize,
}

impl FourierCmGgsw {
    pub fn from_raw(data_u64: &[u64], fft: &mut NegacyclicFft) -> Self {
        let n2 = N / 2;
        let n_polys = K + W;
        let row_size_t = n_polys * N;
        let level_size_t = (K + 1) * row_size_t;
        let row_size_f = n_polys * n2;
        let level_size_f = (K + 1) * row_size_f;
        let mut data = vec![c64::default(); L * level_size_f];
        for lev in 0..L {
            for row in 0..=K {
                let src_off = lev * level_size_t + row * row_size_t;
                let dst_off = lev * level_size_f + row * row_size_f;
                for p in 0..n_polys {
                    fft.forward_integer(
                        &data_u64[src_off + p * N..src_off + p * N + N],
                        &mut data[dst_off + p * n2..dst_off + p * n2 + n2],
                    );
                }
            }
        }
        Self { data, k: K, w: W, n: N, l: L }
    }
}

pub fn cm_external_product(cm: &FourierCmGgsw, glwe: &[u64], fft: &mut NegacyclicFft) -> Vec<u64> {
    let n2 = cm.n / 2;
    let n_out = cm.k + cm.w;
    let decomp = decompose_glwe(glwe, cm.k + 1, cm.n, B, cm.l);
    let row_size_f = n_out * n2;
    let level_size_f = (cm.k + 1) * row_size_f;
    let mut acc = vec![c64::default(); n_out * n2];
    let mut first = true;
    for lev in 0..cm.l {
        for row in 0..=cm.k {
            let mut d_f = vec![c64::default(); n2];
            fft.forward_integer(&decomp[lev][row * cm.n..(row + 1) * cm.n], &mut d_f);
            let off = lev * level_size_f + row * row_size_f;
            for p in 0..n_out {
                let ggsw_p = &cm.data[off + p * n2..off + p * n2 + n2];
                let acc_p = &mut acc[p * n2..(p + 1) * n2];
                if first && p == 0 {
                    for (a, (d, g)) in acc_p.iter_mut().zip(d_f.iter().zip(ggsw_p)) {
                        *a = d * g;
                    }
                } else {
                    for (a, (d, g)) in acc_p.iter_mut().zip(d_f.iter().zip(ggsw_p)) {
                        *a = *a + d * g;
                    }
                }
            }
            first = false;
        }
    }
    let mut out = vec![0u64; n_out * cm.n];
    for p in 0..n_out {
        fft.add_backward_torus(
            &mut acc[p * n2..(p + 1) * n2],
            &mut out[p * cm.n..(p + 1) * cm.n],
        );
    }
    out
}

pub fn extract_scores(cm_out: &[u64], k: usize, w: usize, n: usize, scale: f32) -> Vec<f64> {
    let t = 1u64 << T_LOG;
    (0..w).map(|j| {
        let body_start = (k + j) * n;
        let raw = cm_out[body_start] as i64;
        let shifted = ((raw as u64).wrapping_add(1u64 << (DELTA_LOG - 1))) >> DELTA_LOG;
        let signed = if shifted >= (t / 2) {
            shifted as i64 - t as i64
        } else {
            shifted as i64
        };
        signed as f64 / (scale as f64 * scale as f64)
    }).collect()
}
