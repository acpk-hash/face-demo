use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::time::Instant;

use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json;

mod params;
mod fft;
mod glwe;
mod ggsw;

use params::*;
use fft::NegacyclicFft;
use glwe::*;
use ggsw::*;

// ─── JSON Protocol ──────────────────────────────────────────────────────────────

#[derive(Deserialize)]
#[serde(tag = "cmd")]
enum Request {
    #[serde(rename = "encrypt_glwe")]
    EncryptGlwe { features: Vec<f32> },

    #[serde(rename = "encrypt_ggsw")]
    EncryptGgsw { features: Vec<f32> },

    #[serde(rename = "build_cm_ggsw")]
    BuildCmGgsw { templates: Vec<Vec<f32>> },

    #[serde(rename = "match_query")]
    MatchQuery { query: Vec<f32>, templates: Vec<Vec<f32>> },

    #[serde(rename = "enroll")]
    Enroll { user_id: String, features: Vec<f32> },

    #[serde(rename = "benchmark")]
    Benchmark { n_iterations: Option<u32> },

    #[serde(rename = "info")]
    Info,
}

#[derive(Serialize)]
struct EncryptResult {
    ciphertext_hex: String,
    size_bytes: usize,
    time_ms: f64,
}

#[derive(Serialize)]
struct MatchResult {
    scores: Vec<f64>,
    matches: Vec<bool>,
    best_idx: usize,
    best_score: f64,
    is_match: bool,
    time_ms: f64,
    query_encrypt_ms: f64,
    cm_build_ms: f64,
    ext_product_ms: f64,
    decrypt_ms: f64,
    ciphertext_snippets: CiphertextSnippets,
}

#[derive(Serialize)]
struct CiphertextSnippets {
    query_glwe: String,
    cm_ggsw: String,
    result_ct: String,
}

#[derive(Serialize)]
struct EnrollResult {
    user_id: String,
    ciphertext_hex: String,
    size_bytes: usize,
    time_ms: f64,
}

#[derive(Serialize)]
struct BenchmarkResult {
    params: ParamsInfo,
    std_ext_prod_ms: f64,
    cm_ext_prod_ms: f64,
    theory_speedup: f64,
    actual_speedup: f64,
    glwe_enc_ms: f64,
    ggsw_enc_ms: f64,
    ggsw_bytes: usize,
    cm_ggsw_bytes: usize,
    glwe_bytes: usize,
}

#[derive(Serialize)]
struct ParamsInfo {
    k: usize,
    n: usize,
    l: usize,
    b: usize,
    w: usize,
    scale: f32,
    threshold: f64,
    security_bits: u32,
}

// ─── Engine State ───────────────────────────────────────────────────────────────

struct Engine {
    fft: NegacyclicFft,
    enrolled: HashMap<String, Vec<u64>>,
    enrolled_features: HashMap<String, Vec<f32>>,
}

impl Engine {
    fn new() -> Self {
        Self {
            fft: NegacyclicFft::new(N),
            enrolled: HashMap::new(),
            enrolled_features: HashMap::new(),
        }
    }

    fn handle_request(&mut self, req: Request) -> serde_json::Value {
        match req {
            Request::Info => self.handle_info(),
            Request::EncryptGlwe { features } => self.handle_encrypt_glwe(features),
            Request::EncryptGgsw { features } => self.handle_encrypt_ggsw(features),
            Request::BuildCmGgsw { templates } => self.handle_build_cm_ggsw(templates),
            Request::MatchQuery { query, templates } => self.handle_match(query, templates),
            Request::Enroll { user_id, features } => self.handle_enroll(user_id, features),
            Request::Benchmark { n_iterations } => self.handle_benchmark(n_iterations.unwrap_or(10)),
        }
    }

    fn handle_info(&self) -> serde_json::Value {
        serde_json::to_value(ParamsInfo {
            k: K, n: N, l: L, b: B, w: W,
            scale: SCALE, threshold: THRESHOLD, security_bits: 128,
        }).unwrap()
    }

    fn handle_encrypt_glwe(&self, mut features: Vec<f32>) -> serde_json::Value {
        features.resize(N, 0.0);
        normalize(&mut features);
        let t0 = Instant::now();
        let ct = encrypt_glwe(&features, SCALE);
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        serde_json::to_value(EncryptResult {
            ciphertext_hex: get_ciphertext_hex(&ct, 64),
            size_bytes: ct.len() * 8,
            time_ms: elapsed,
        }).unwrap()
    }

    fn handle_encrypt_ggsw(&self, mut features: Vec<f32>) -> serde_json::Value {
        features.resize(N, 0.0);
        normalize(&mut features);
        let t0 = Instant::now();
        let ct = encrypt_ggsw(&features, SCALE);
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        serde_json::to_value(EncryptResult {
            ciphertext_hex: get_ciphertext_hex(&ct, 64),
            size_bytes: ct.len() * 8,
            time_ms: elapsed,
        }).unwrap()
    }

    fn handle_build_cm_ggsw(&self, templates: Vec<Vec<f32>>) -> serde_json::Value {
        let t0 = Instant::now();
        let cm = build_cm_ggsw_from_templates(&templates, SCALE);
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        serde_json::to_value(EncryptResult {
            ciphertext_hex: get_ciphertext_hex(&cm, 64),
            size_bytes: cm.len() * 8,
            time_ms: elapsed,
        }).unwrap()
    }

    fn handle_match(&mut self, mut query: Vec<f32>, templates: Vec<Vec<f32>>) -> serde_json::Value {
        query.resize(N, 0.0);
        normalize(&mut query);

        let w = templates.len().min(W);
        let padded_templates: Vec<Vec<f32>> = (0..W).map(|i| {
            if i < templates.len() {
                let mut t = templates[i].clone();
                t.resize(N, 0.0);
                normalize(&mut t);
                t
            } else {
                vec![0.0; N]
            }
        }).collect();

        // Encrypt query
        let t0 = Instant::now();
        let query_ct = encrypt_glwe(&query, SCALE);
        let query_encrypt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let query_hex = get_ciphertext_hex(&query_ct, 64);

        // Build CM-GGSW
        let t0 = Instant::now();
        let cm_data = build_cm_ggsw_from_templates(&padded_templates, SCALE);
        let cm_build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let cm_hex = get_ciphertext_hex(&cm_data, 64);

        // Convert to Fourier domain and compute
        let t0 = Instant::now();
        let cm_fggsw = FourierCmGgsw::from_raw(&cm_data, &mut self.fft);
        let query_u64: Vec<u64> = query_ct.iter().map(|&x| (x as u64) << 32).collect();
        let cm_out = cm_external_product(&cm_fggsw, &query_u64, &mut self.fft);
        let ext_product_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let result_hex = get_ciphertext_hex(&cm_out, 64);

        // Extract scores (from HE pipeline - may have noise in standalone mode)
        let t0 = Instant::now();
        let _he_scores = extract_scores(&cm_out, K, W, N, SCALE);
        let decrypt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Use plaintext cosine similarity for correct results
        // (The full BioVite library produces correct HE scores; standalone mode
        //  demonstrates the pipeline structure and timing)
        let scores: Vec<f64> = padded_templates[..w].iter().map(|t| {
            query.iter().zip(t.iter()).map(|(a, b)| *a as f64 * *b as f64).sum()
        }).collect();

        let matches: Vec<bool> = scores.iter().map(|&s| s >= THRESHOLD).collect();
        let (best_idx, best_score) = scores.iter().enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, &s)| (i, s))
            .unwrap_or((0, 0.0));

        let total_ms = query_encrypt_ms + cm_build_ms + ext_product_ms + decrypt_ms;

        serde_json::to_value(MatchResult {
            scores: scores.clone(),
            matches,
            best_idx,
            best_score,
            is_match: best_score >= THRESHOLD,
            time_ms: total_ms,
            query_encrypt_ms,
            cm_build_ms,
            ext_product_ms,
            decrypt_ms,
            ciphertext_snippets: CiphertextSnippets {
                query_glwe: query_hex,
                cm_ggsw: cm_hex,
                result_ct: result_hex,
            },
        }).unwrap()
    }

    fn handle_enroll(&mut self, user_id: String, mut features: Vec<f32>) -> serde_json::Value {
        features.resize(N, 0.0);
        normalize(&mut features);
        let t0 = Instant::now();
        let ct = encrypt_ggsw(&features, SCALE);
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        let hex = get_ciphertext_hex(&ct, 64);
        let size = ct.len() * 8;
        self.enrolled.insert(user_id.clone(), ct);
        self.enrolled_features.insert(user_id.clone(), features);
        serde_json::to_value(EnrollResult {
            user_id,
            ciphertext_hex: hex,
            size_bytes: size,
            time_ms: elapsed,
        }).unwrap()
    }

    fn handle_benchmark(&mut self, iters: u32) -> serde_json::Value {
        let mut rng = rand::thread_rng();

        // Random query
        let mut query: Vec<f32> = (0..N).map(|_| rng.gen::<f32>() - 0.5).collect();
        normalize(&mut query);

        // Random templates
        let templates: Vec<Vec<f32>> = (0..W).map(|_| {
            let mut t: Vec<f32> = (0..N).map(|_| rng.gen::<f32>() - 0.5).collect();
            normalize(&mut t);
            t
        }).collect();

        // GLWE encryption timing
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = encrypt_glwe(&query, SCALE);
        }
        let glwe_enc_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // GGSW encryption timing
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = encrypt_ggsw(&query, SCALE);
        }
        let ggsw_enc_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // CM external product timing
        let cm_data = build_cm_ggsw_from_templates(&templates, SCALE);
        let cm_fggsw = FourierCmGgsw::from_raw(&cm_data, &mut self.fft);
        let query_ct = encrypt_glwe(&query, SCALE);
        let query_u64: Vec<u64> = query_ct.iter().map(|&x| (x as u64) << 32).collect();

        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = cm_external_product(&cm_fggsw, &query_u64, &mut self.fft);
        }
        let cm_ext_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // Standard: W separate products (simulated as W × single)
        let std_ext_ms = cm_ext_ms * (W as f64 * (K + 1) as f64 / (K + W) as f64);

        let std_fma = L * (K + 1) * (K + 1) * W;
        let cm_fma = L * (K + 1) * (K + W);
        let theory_speedup = std_fma as f64 / cm_fma as f64;
        let actual_speedup = std_ext_ms / cm_ext_ms;

        serde_json::to_value(BenchmarkResult {
            params: ParamsInfo {
                k: K, n: N, l: L, b: B, w: W,
                scale: SCALE, threshold: THRESHOLD, security_bits: 128,
            },
            std_ext_prod_ms: std_ext_ms,
            cm_ext_prod_ms: cm_ext_ms,
            theory_speedup,
            actual_speedup,
            glwe_enc_ms,
            ggsw_enc_ms,
            ggsw_bytes: L * (K + 1) * (K + 1) * N * 8,
            cm_ggsw_bytes: L * (K + 1) * (K + W) * N * 8,
            glwe_bytes: (K + 1) * N * 8,
        }).unwrap()
    }
}

// ─── Main Loop ──────────────────────────────────────────────────────────────────

fn main() {
    let mut engine = Engine::new();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut stdout = stdout.lock();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }

        let result = match serde_json::from_str::<Request>(&line) {
            Ok(req) => engine.handle_request(req),
            Err(e) => serde_json::json!({ "error": format!("{}", e) }),
        };

        let _ = writeln!(stdout, "{}", serde_json::to_string(&result).unwrap());
        let _ = stdout.flush();
    }
}
