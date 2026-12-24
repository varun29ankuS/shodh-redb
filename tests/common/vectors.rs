//! Synthetic vectors that resemble embeddings, for tests and measurements.
//!
//! Uniformly random vectors of many dimensions all have about the same distance
//! from each other, which no real data has. These come from overlapping clusters:
//! the centres vary in 64 directions, the vectors of a cluster in 64 others,
//! less in each next one, plus noise in all dimensions.

pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn gauss(&mut self) -> f32 {
        let unit = |x: u64| ((x >> 40) as f32 + 0.5) / (1u64 << 24) as f32;
        let (a, b) = (unit(self.next()), unit(self.next()));
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
}

const RANK: usize = 64;

pub struct Clusters {
    random: Random,
    dim: usize,
    centres: Vec<Vec<f32>>,
    directions: Vec<Vec<f32>>,
    /// Multiply vectors by a log-normally distributed factor, for the dot product
    pub varying_lengths: bool,
}

fn combine(random: &mut Random, directions: &[Vec<f32>], size: f32) -> Vec<f32> {
    let mut vector = vec![0.0; directions[0].len()];
    for (i, direction) in directions.iter().enumerate() {
        let weight = size * random.gauss() / (1.0 + 0.03 * i as f32);
        for (x, d) in vector.iter_mut().zip(direction) {
            *x += weight * d;
        }
    }
    vector
}

impl Clusters {
    pub fn new(seed: u64, dim: usize, clusters: usize) -> Self {
        let mut random = Random(seed);
        let scale = 1.0 / (dim as f32).sqrt();
        let mut directions = |n: usize| -> Vec<Vec<f32>> {
            (0..n)
                .map(|_| (0..dim).map(|_| random.gauss() * scale).collect())
                .collect()
        };
        let between = directions(RANK);
        let within = directions(RANK);
        let centres = (0..clusters)
            .map(|_| combine(&mut random, &between, 1.0))
            .collect();
        Self {
            random,
            dim,
            centres,
            directions: within,
            varying_lengths: false,
        }
    }

    pub fn next(&mut self) -> Vec<f32> {
        let cluster = self.random.below(self.centres.len() as u64) as usize;
        self.next_in(cluster)
    }

    pub fn next_in(&mut self, cluster: usize) -> Vec<f32> {
        let mut vector = combine(&mut self.random, &self.directions, 0.6);
        let noise = 2.0 / (self.dim as f32).sqrt();
        for (x, centre) in vector.iter_mut().zip(&self.centres[cluster]) {
            *x += centre + noise * self.random.gauss();
        }
        if self.varying_lengths {
            let factor = (0.5 * self.random.gauss()).exp();
            for x in &mut vector {
                *x *= factor;
            }
        }
        vector
    }
}
