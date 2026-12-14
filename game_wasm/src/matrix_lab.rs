pub const EPS: f64 = 1e-6;
const PIVOT_EPS: f64 = 1e-9;

fn swap_rows(data: &mut [f64], cols: usize, first: usize, second: usize) {
    if first == second {
        return;
    }
    for col in 0..cols {
        data.swap(first * cols + col, second * cols + col);
    }
}

/// Reduce the first `pivot_limit` columns to reduced row-echelon form.
fn rref(
    mut data: Vec<f64>,
    rows: usize,
    cols: usize,
    pivot_limit: usize,
) -> (Vec<f64>, Vec<usize>) {
    let mut pivot_columns = Vec::new();
    let mut pivot_row = 0;
    for col in 0..pivot_limit.min(cols) {
        if pivot_row >= rows {
            break;
        }
        let mut best = pivot_row;
        for row in pivot_row + 1..rows {
            if data[row * cols + col].abs() > data[best * cols + col].abs() {
                best = row;
            }
        }
        if data[best * cols + col].abs() <= PIVOT_EPS {
            continue;
        }
        swap_rows(&mut data, cols, pivot_row, best);
        let pivot = data[pivot_row * cols + col];
        for c in col..cols {
            data[pivot_row * cols + c] /= pivot;
        }
        for row in 0..rows {
            if row == pivot_row {
                continue;
            }
            let factor = data[row * cols + col];
            for c in col..cols {
                data[row * cols + c] -= factor * data[pivot_row * cols + c];
            }
        }
        pivot_columns.push(col);
        pivot_row += 1;
    }
    (data, pivot_columns)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum NonHomogenSolution {
    Unique(Vec<f64>),
    Infinite,
    Inconsistent,
}
#[derive(Clone, Debug, PartialEq)]
pub enum HomogenSolution {
    TrivialOnly,
    NonTrivial(Vec<f64>),
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows.checked_mul(cols), Some(data.len()));
        Self { rows, cols, data }
    }
    pub fn get(&self, row: usize, col: usize) -> f64 {
        assert!(row < self.rows && col < self.cols);
        self.data[row * self.cols + col]
    }
    pub fn set(&mut self, row: usize, col: usize, value: f64) {
        assert!(row < self.rows && col < self.cols);
        self.data[row * self.cols + col] = value;
    }
    pub fn multiply(&self, rhs: &Matrix) -> Option<Matrix> {
        if self.cols != rhs.rows {
            return None;
        }
        let mut data = vec![0.0; self.rows * rhs.cols];
        for row in 0..self.rows {
            for col in 0..rhs.cols {
                let mut value = 0.0;
                for k in 0..self.cols {
                    value += self.get(row, k) * rhs.get(k, col);
                }
                data[row * rhs.cols + col] = value;
            }
        }
        Some(Matrix::new(self.rows, rhs.cols, data))
    }

    pub fn transpose(&self) -> Matrix {
        let mut data = vec![0.0; self.rows * self.cols];
        for row in 0..self.rows {
            for col in 0..self.cols {
                data[col * self.rows + row] = self.get(row, col);
            }
        }
        Matrix::new(self.cols, self.rows, data)
    }

    pub fn det_obe(&self) -> Option<f64> {
        if self.rows != self.cols {
            return None;
        }
        let n = self.rows;
        if n == 0 {
            return Some(1.0);
        }
        let mut data = self.data.clone();
        let mut determinant = 1.0;
        for col in 0..n {
            let mut pivot_row = col;
            for row in col + 1..n {
                if data[row * n + col].abs() > data[pivot_row * n + col].abs() {
                    pivot_row = row;
                }
            }
            let pivot = data[pivot_row * n + col];
            if pivot.abs() <= PIVOT_EPS {
                return Some(0.0);
            }
            if pivot_row != col {
                swap_rows(&mut data, n, col, pivot_row);
                determinant = -determinant;
            }
            let pivot = data[col * n + col];
            determinant *= pivot;
            for row in col + 1..n {
                let factor = data[row * n + col] / pivot;
                for c in col + 1..n {
                    data[row * n + c] -= factor * data[col * n + c];
                }
            }
        }
        Some(determinant)
    }

    pub fn inverse_gauss_jordan(&self) -> Option<Matrix> {
        if self.rows != self.cols {
            return None;
        }
        let n = self.rows;
        let stride = 2 * n;
        let mut augmented = vec![0.0; n * stride];
        for row in 0..n {
            for col in 0..n {
                augmented[row * stride + col] = self.get(row, col);
            }
            augmented[row * stride + n + row] = 1.0;
        }
        let (reduced, pivot_columns) = rref(augmented, n, stride, n);
        if pivot_columns.len() != n {
            return None;
        }
        let mut data = vec![0.0; n * n];
        for row in 0..n {
            for col in 0..n {
                data[row * n + col] = reduced[row * stride + n + col];
            }
        }
        Some(Matrix::new(n, n, data))
    }

    pub fn rank_and_nullity(&self) -> (usize, usize) {
        let (_, pivot_columns) = rref(self.data.clone(), self.rows, self.cols, self.cols);
        let rank = pivot_columns.len();
        (rank, self.cols - rank)
    }
}

pub fn solve_spl_non_homogen(a: &Matrix, b: &[f64]) -> NonHomogenSolution {
    if b.len() != a.rows {
        return NonHomogenSolution::Inconsistent;
    }
    let (rows, cols) = (a.rows, a.cols);
    let stride = cols + 1;
    let mut augmented = vec![0.0; rows * stride];
    for row in 0..rows {
        for col in 0..cols {
            augmented[row * stride + col] = a.get(row, col);
        }
        augmented[row * stride + cols] = b[row];
    }
    let (reduced, pivot_columns) = rref(augmented, rows, stride, cols);

    for row in 0..rows {
        let coefficient_zero =
            (0..cols).all(|col| reduced[row * stride + col].abs() <= PIVOT_EPS);
        if coefficient_zero && reduced[row * stride + cols].abs() > PIVOT_EPS {
            return NonHomogenSolution::Inconsistent;
        }
    }

    if pivot_columns.len() == cols {
        let mut solution = vec![0.0; cols];
        for (row, &col) in pivot_columns.iter().enumerate() {
            solution[col] = reduced[row * stride + cols];
        }
        NonHomogenSolution::Unique(solution)
    } else {
        NonHomogenSolution::Infinite
    }
}

pub fn solve_spl_homogen(a: &Matrix) -> HomogenSolution {
    let (reduced, pivot_columns) = rref(a.data.clone(), a.rows, a.cols, a.cols);
    if pivot_columns.len() == a.cols {
        return HomogenSolution::TrivialOnly;
    }
    let free_col = (0..a.cols)
        .find(|col| !pivot_columns.contains(col))
        .expect("a non-pivot column must exist");
    let mut vector = vec![0.0; a.cols];
    vector[free_col] = 1.0;
    for (row, &col) in pivot_columns.iter().enumerate() {
        vector[col] = -reduced[row * a.cols + free_col];
    }
    HomogenSolution::NonTrivial(vector)
}

pub fn cross_product_3d(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests;
