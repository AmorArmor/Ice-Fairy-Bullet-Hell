pub const EPS: f64 = 1e-6;

pub type Mat2 = [[f64; 2]; 2];
pub type Vec3 = [f64; 3];

fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize3(v: Vec3) -> Option<Vec3> {
    let norm_squared = dot3(v, v);
    if !norm_squared.is_finite() || norm_squared <= EPS * EPS {
        return None;
    }
    let norm = norm_squared.sqrt();
    if !norm.is_finite() {
        return None;
    }
    Some([v[0] / norm, v[1] / norm, v[2] / norm])
}

fn multiply_2x2(a: Mat2, b: Mat2) -> Mat2 {
    let mut out = [[0.0; 2]; 2];
    for row in 0..2 {
        for col in 0..2 {
            out[row][col] = a[row][0] * b[0][col] + a[row][1] * b[1][col];
        }
    }
    out
}

/// PROGRAM 8 (Minggu 10): Periksa syarat subruang pada sampel.
///
/// `in_set` adalah aturan keanggotaan himpunan bagian dari R^3.
/// Kembalikan `true` hanya jika ketiga syarat terpenuhi pada sampel:
/// 1. vektor nol anggota himpunan,
/// 2. untuk setiap pasangan sampel yang anggota, u + v juga anggota,
/// 3. untuk setiap skalar dan sampel yang anggota, k * u juga anggota.
///
/// Sampel yang bukan anggota diabaikan. Skalar `NaN` atau ±∞ membuat hasil `false`.
/// Hasil `true` hanya berlaku untuk sampel yang diperiksa.
pub fn is_subspace_under_samples(
    in_set: impl Fn(Vec3) -> bool,
    samples: &[Vec3],
    scalars: &[f64],
) -> bool {
    if scalars.iter().any(|scalar| !scalar.is_finite()) {
        return false;
    }
    if !in_set([0.0, 0.0, 0.0]) {
        return false;
    }

    let mut members = Vec::new();
    for &sample in samples {
        if in_set(sample) {
            if !sample.iter().all(|component| component.is_finite()) {
                return false;
            }
            members.push(sample);
        }
    }

    for &u in &members {
        for &v in &members {
            let sum = [u[0] + v[0], u[1] + v[1], u[2] + v[2]];
            if !sum.iter().all(|component| component.is_finite()) || !in_set(sum) {
                return false;
            }
        }
    }

    for &scalar in scalars {
        for &u in &members {
            let scaled = [scalar * u[0], scalar * u[1], scalar * u[2]];
            if !scaled.iter().all(|component| component.is_finite()) || !in_set(scaled) {
                return false;
            }
        }
    }
    true
}

/// PROGRAM 10 (Minggu 12): Ortogonalisasi dan normalisasi Gram-Schmidt di R^3.
///
/// Kembalikan `[e1, e2, e3]` yang ortonormal dan menjangkau ruang yang sama
/// dengan vektor input, dengan `e1` sejajar `v1` dan `span(e1, e2) = span(v1, v2)`.
/// Tanda tiap vektor basis bebas.
/// Kembalikan `None` jika ada residual yang normanya <= EPS atau ada masukan
/// yang tidak berhingga.
pub fn gram_schmidt_3d(v1: Vec3, v2: Vec3, v3: Vec3) -> Option<[Vec3; 3]> {
    if !v1.iter().chain(v2.iter()).chain(v3.iter()).all(|x| x.is_finite()) {
        return None;
    }

    let e1 = normalize3(v1)?;
    let projection2 = dot3(v2, e1);
    let u2 = [
        v2[0] - projection2 * e1[0],
        v2[1] - projection2 * e1[1],
        v2[2] - projection2 * e1[2],
    ];
    let e2 = normalize3(u2)?;

    let projection31 = dot3(v3, e1);
    let projection32 = dot3(v3, e2);
    let u3 = [
        v3[0] - projection31 * e1[0] - projection32 * e2[0],
        v3[1] - projection31 * e1[1] - projection32 * e2[1],
        v3[2] - projection31 * e1[2] - projection32 * e2[2],
    ];
    let e3 = normalize3(u3)?;

    Some([e1, e2, e3])
}

/// PROGRAM 11 (Minggu 13): Transformasi linear pada vektor, T(v) = A v.
///
/// `col0` dan `col1` adalah kolom pertama dan kedua dari A.
pub fn apply_linear_transform(col0: [f64; 2], col1: [f64; 2], v: [f64; 2]) -> [f64; 2] {
    [
        col0[0] * v[0] + col1[0] * v[1],
        col0[1] * v[0] + col1[1] * v[1],
    ]
}

/// Transformasi linear pada ruang matriks 2 x 2, T(M) = A M B.
///
/// `a`, `m`, `b` disimpan baris per baris: `a[0]` adalah baris pertama A.
/// Perkalian dari kiri (A) dan dari kanan (B) keduanya diterapkan.
pub fn apply_matrix_operator(a: Mat2, m: Mat2, b: Mat2) -> Mat2 {
    multiply_2x2(multiply_2x2(a, m), b)
}

/// MINGGU 14: Nilai eigen matriks 2 x 2 dari persamaan karakteristik.
///
/// `det(A - lambda I) = lambda^2 - tr(A) lambda + det(A) = 0`.
/// Kembalikan `Some((kecil, besar))` terurut menaik. Diskriminan dalam toleransi
/// EPS dianggap nol. Kembalikan `None` jika nilai eigen kompleks atau masukan tak hingga.
pub fn eigenvalues_2x2(a: Mat2) -> Option<(f64, f64)> {
    if !a.iter().flatten().all(|value| value.is_finite()) {
        return None;
    }
    let trace = a[0][0] + a[1][1];
    let determinant = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let discriminant = trace * trace - 4.0 * determinant;
    if !trace.is_finite() || !determinant.is_finite() || !discriminant.is_finite() {
        return None;
    }
    if discriminant < -EPS {
        return None;
    }
    let discriminant = if discriminant.abs() <= EPS {
        0.0
    } else {
        discriminant
    };
    let root = discriminant.sqrt();
    Some(((trace - root) / 2.0, (trace + root) / 2.0))
}

/// MINGGU 14: Satu vektor basis ruang eigen untuk `lambda`, yaitu penyelesaian
/// tak nol dari `(A - lambda I) x = 0`.
///
/// Kembalikan `None` jika `lambda` bukan nilai eigen dari A.
/// Kelipatan skalar tak nol dari vektor eigen juga merupakan jawaban yang benar.
pub fn eigenspace_basis_2x2(a: Mat2, lambda: f64) -> Option<[f64; 2]> {
    if !lambda.is_finite() || !a.iter().flatten().all(|value| value.is_finite()) {
        return None;
    }

    let p = a[0][0] - lambda;
    let q = a[0][1];
    let r = a[1][0];
    let s = a[1][1] - lambda;
    let determinant = p * s - q * r;
    if !determinant.is_finite() {
        return None;
    }
    let scale = 1.0 + p.abs().max(q.abs()).max(r.abs()).max(s.abs());
    if determinant.abs() > EPS * scale {
        return None;
    }

    let first_norm = p.hypot(q);
    let second_norm = r.hypot(s);
    let candidate = if first_norm > EPS && first_norm >= second_norm {
        [q, -p]
    } else if second_norm > EPS {
        [s, -r]
    } else {
        [1.0, 0.0]
    };
    let norm = candidate[0].hypot(candidate[1]);
    if !norm.is_finite() || norm <= EPS {
        return None;
    }
    Some([candidate[0] / norm, candidate[1] / norm])
}

/// MINGGU 14: Periksa apakah `v` bukan nol adalah vektor eigen untuk `lambda`.
///
/// Syaratnya `||v|| > EPS` dan `||A v - lambda v|| <= tol * ||v||`.
/// Di atas ambang norma tersebut, toleransi residu bersifat relatif terhadap
/// skala vektor. Kembalikan `false` jika ada masukan yang tidak berhingga
/// atau jika `tol < 0`.
pub fn verify_eigenvector(a: Mat2, lambda: f64, v: [f64; 2], tol: f64) -> bool {
    if !tol.is_finite()
        || tol < 0.0
        || !lambda.is_finite()
        || !v.iter().all(|value| value.is_finite())
        || !a.iter().flatten().all(|value| value.is_finite())
    {
        return false;
    }

    let scale = v[0].abs().max(v[1].abs());
    if scale == 0.0 {
        return false;
    }
    // Scale first so that very large eigenvectors do not overflow during A v.
    let x = v[0] / scale;
    let y = v[1] / scale;
    let norm = scale * x.hypot(y);
    if !norm.is_finite() || norm <= EPS {
        return false;
    }

    let residual_x = a[0][0] * x + a[0][1] * y - lambda * x;
    let residual_y = a[1][0] * x + a[1][1] * y - lambda * y;
    let residual = residual_x.hypot(residual_y);
    residual <= tol * x.hypot(y)
}

#[cfg(test)]
mod tests;
