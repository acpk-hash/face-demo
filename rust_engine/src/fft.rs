use std::f64::consts::PI;
use std::time::Duration;

use concrete_fft::c64;
use concrete_fft::unordered::{Method, Plan};
use dyn_stack::{GlobalPodBuffer, PodStack};

struct Twisties {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Twisties {
    fn new(half_n: usize) -> Self {
        let unit = PI / (2.0 * half_n as f64);
        Self {
            re: (0..half_n).map(|i| (i as f64 * unit).cos()).collect(),
            im: (0..half_n).map(|i| (i as f64 * unit).sin()).collect(),
        }
    }
}

pub struct NegacyclicFft {
    plan: Plan,
    twisties: Twisties,
    half_n: usize,
    scratch: GlobalPodBuffer,
}

impl NegacyclicFft {
    pub fn new(n: usize) -> Self {
        let half_n = n / 2;
        let plan = Plan::new(half_n, Method::Measure(Duration::from_millis(10)));
        let scratch = GlobalPodBuffer::new(plan.fft_scratch().unwrap());
        Self { plan, twisties: Twisties::new(half_n), half_n, scratch }
    }

    pub fn forward_integer(&mut self, poly: &[u64], out: &mut [c64]) {
        let n2 = self.half_n;
        let tw = &self.twisties;
        for t in 0..n2 {
            let re = poly[t] as i64 as f64;
            let im = poly[t + n2] as i64 as f64;
            out[t] = c64::new(
                re * tw.re[t] - im * tw.im[t],
                re * tw.im[t] + im * tw.re[t],
            );
        }
        self.plan.fwd(out, PodStack::new(&mut self.scratch));
    }

    pub fn add_backward_torus(&mut self, fourier: &mut [c64], poly: &mut [u64]) {
        let n2 = self.half_n;
        self.plan.inv(fourier, PodStack::new(&mut self.scratch));
        let norm = 1.0 / n2 as f64;
        let tw = &self.twisties;
        for t in 0..n2 {
            let c = fourier[t] * norm;
            poly[t] = poly[t].wrapping_add(
                (c.re * tw.re[t] + c.im * tw.im[t]).round() as i64 as u64,
            );
            poly[t + n2] = poly[t + n2].wrapping_add(
                (c.im * tw.re[t] - c.re * tw.im[t]).round() as i64 as u64,
            );
        }
    }
}
