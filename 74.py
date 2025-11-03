import numpy as np
import math
from typing import List, Tuple
import random

class Vector:
    def __init__(self, data: List[float]):
        self.data = data
        self.len = len(data)

    def __getitem__(self, index):
        return self.data[index]

    def __setitem__(self, index, value):
        self.data[index] = value

    def __len__(self):
        return self.len

    def __str__(self):
        return str(self.data)

    def norm_1(self):
        return sum(abs(x) for x in self.data)

    def norm_2(self):
        return math.sqrt(sum(x * x for x in self.data))

    def norm_inf(self) -> float:
        return max(abs(x) for x in self.data)

    def dot(self, other: 'Vector'):
        if self.len != other.len:
            raise ValueError("Векторы разной размерности")
        return sum(self[i] * other[i] for i in range(self.len))

    def __add__(self, other: 'Vector'):
        if self.len != other.len:
            raise ValueError("Векторы разной размерности")
        return Vector([self[i] + other[i] for i in range(self.len)])

    def __sub__(self, other: 'Vector'):
        if self.len != other.len:
            raise ValueError("Векторы разной размерности")
        return Vector([self[i] - other[i] for i in range(self.len)])

    def __mul__(self, scalar):
        return Vector([x * scalar for x in self.data])

    def __rmul__(self, scalar):
        return self * scalar


class Matrix:
    def __init__(self, data: List[List[float]]):
        self.data = data
        self.rows = len(data)
        self.cols = len(data[0]) if self.rows > 0 else 0

        for row in data:
            if len(row) != self.cols:
                raise ValueError("Строки разной длины")

    def __getitem__(self, index):
        i, j = index
        return self.data[i][j]

    def __setitem__(self, index, value):
        i, j = index
        self.data[i][j] = value

    def __str__(self):
        return '\n'.join([' '.join(f'{x:8.4f}' for x in row) for row in self.data])

    def get_row(self, i):
        return Vector(self.data[i][:])

    def get_col(self, j):
        return Vector([self[i, j] for i in range(self.rows)])

    def norm_1(self):
        col_sums = [sum(abs(self[i, j]) for i in range(self.rows)) for j in range(self.cols)]
        return max(col_sums)

    def norm_2(self):
        if self.rows == 0 or self.cols == 0:
            return 0.0
        np_matrix = np.array(self.data)
        sv = np.linalg.svd(np_matrix, compute_uv=False, full_matrices=False)
        return np.max(sv)

    def norm_inf(self):
        row_sums = [sum(abs(self[i, j]) for j in range(self.cols)) for i in range(self.rows)]
        return max(row_sums)

    def norm_frobenius(self) -> float:
        return math.sqrt(sum(self[i, j] ** 2 for i in range(self.rows) for j in range(self.cols)))

    def transpose(self):
        return Matrix([[self[i, j] for i in range(self.rows)] for j in range(self.cols)])

    def __add__(self, other):
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("Разные размеры")

        result = [[self[i, j] + other[i, j] for j in range(self.cols)] for i in range(self.rows)]
        return Matrix(result)

    def __sub__(self, other):
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("Разные размеры")

        result = [[self[i, j] - other[i, j] for j in range(self.cols)]
                  for i in range(self.rows)]
        return Matrix(result)

    def __matmul__(self, other):
        if isinstance(other, Vector):
            if self.cols != other.len:
                raise ValueError("Несовместимые размеры")

            result = [0.0] * self.rows
            for i in range(self.rows):
                for j in range(self.cols):
                    result[i] += self[i, j] * other[j]
            return Vector(result)

        elif isinstance(other, Matrix):
            if self.cols != other.rows:
                raise ValueError("Несовместимые размеры")

            result = [[0.0] * other.cols for _ in range(self.rows)]
            for i in range(self.rows):
                for j in range(other.cols):
                    for k in range(self.cols):
                        result[i][j] += self[i, k] * other[k, j]
            return Matrix(result)

    def input_matrix():
        print("Введите матрицу построчно. Числа в строке разделяйте пробелами.")
        matrix_data = []
        try:
            while True:
                line = input().strip()
                if line == "":
                    if not matrix_data:
                        print("Матрица не введена!")
                        return None
                    break
                row = list(map(float, line.split()))
                matrix_data.append(row)
            cols = len(matrix_data[0])
            for i, row in enumerate(matrix_data):
                if len(row) != cols:
                    print(f"Ошибка: строка {i+1} имеет разную длину!")
                    return None
            return Matrix(matrix_data)
        except ValueError:
            print("Ошибка: вводите только числа!")
            return None

    def inverse(matr):
        if matr.rows != matr.cols:
            raise ValueError("Матрица должна быть квадратной")

        n = matr.rows
        augmented = []
        for i in range(n):
            row = matr.data[i][:] + [1.0 if i == j else 0.0 for j in range(n)]
            augmented.append(row)

        for col in range(n):
            pivot_row = col
            for i in range(col + 1, n):
                if abs(augmented[i][col]) > abs(augmented[pivot_row][col]):
                    pivot_row = i

            augmented[col], augmented[pivot_row] = augmented[pivot_row], augmented[col]

            pivot_val = augmented[col][col]
            if abs(pivot_val) < 1e-10:
                raise ValueError("Матрица вырождена или плохо обусловлена")

            for j in range(2 * n):
                augmented[col][j] /= pivot_val

            for i in range(n):
                if i != col:
                    factor = augmented[i][col]
                    for j in range(2 * n):
                        augmented[i][j] -= factor * augmented[col][j]

        inverse_data = [row[n:2 * n] for row in augmented]
        return Matrix(inverse_data)

    def condition_number(matr, norm_type):
        try:
            A_inv = matr.inverse()
            if norm_type == '1':
                norm_A = matr.norm_1()
                norm_A_inv = A_inv.norm_1()
            elif norm_type == '2':
                norm_A = matr.norm_2()
                norm_A_inv = A_inv.norm_2()
            elif norm_type == 'inf':
                norm_A = matr.norm_inf()
                norm_A_inv = A_inv.norm_inf()
            elif norm_type == 'fro':
                norm_A = matr.norm_frobenius()
                norm_A_inv = A_inv.norm_frobenius()
            else:
                raise ValueError("Неизвестный тип нормы. Используйте '1', '2', 'inf' или 'fro'")

            return norm_A * norm_A_inv

        except ValueError as e:
                print(f"Ошибка при вычислении числа обусловленности: {e}")
                return float('inf')

def gauss_solve(A, b, pivot_type: str = 'none'):
    n = A.rows
    mat = [[A[i, j] for j in range(n)] for i in range(n)]
    vec = [b[i] for i in range(n)]
    operations_count = 0

    col_perm = list(range(n))

    for k in range(n):
        if pivot_type == 'column':
            max_row = max(range(k, n), key=lambda i: abs(mat[i][k]))
            if max_row != k:
                mat[k], mat[max_row] = mat[max_row], mat[k]
                vec[k], vec[max_row] = vec[max_row], vec[k]

        elif pivot_type == 'row':
            max_col = max(range(k, n), key=lambda j: abs(mat[k][j]))
            if max_col != k:
                for i in range(n):
                    mat[i][k], mat[i][max_col] = mat[i][max_col], mat[i][k]
                col_perm[k], col_perm[max_col] = col_perm[max_col], col_perm[k]

        elif pivot_type == 'full':
            max_val, max_i, max_j = 0, k, k
            for i in range(k, n):
                for j in range(k, n):
                    if abs(mat[i][j]) > abs(max_val):
                        max_val = mat[i][j]
                        max_i, max_j = i, j

            if max_i != k:
                mat[k], mat[max_i] = mat[max_i], mat[k]
                vec[k], vec[max_i] = vec[max_i], vec[k]

            if max_j != k:
                for i in range(n):
                    mat[i][k], mat[i][max_j] = mat[i][max_j], mat[i][k]
                col_perm[k], col_perm[max_j] = col_perm[max_j], col_perm[k]

        pivot = mat[k][k]

        for i in range(k + 1, n):
            factor = mat[i][k] / pivot
            operations_count += 1

            for j in range(k, n):
                mat[i][j] -= factor * mat[k][j]
                operations_count += 2

            vec[i] -= factor * vec[k]
            operations_count += 2

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = vec[i]
        for j in range(i + 1, n):
            s -= mat[i][j] * x[j]
            operations_count += 2
        x[i] = s / mat[i][i]
        operations_count += 1

    if pivot_type == 'full' or pivot_type == 'row':
        x_temp = x[:]
        for i in range(n):
            x[col_perm[i]] = x_temp[i]

    return Vector(x), operations_count




def generate_matrix(n, min_val=-10, max_val=10, ensure_invertible=True):
    A = np.random.uniform(min_val, max_val, size=(n, n))
    return A


def lup_decomposition(A):
    n = A.rows
    L = [[0.0] * n for _ in range(n)]
    U = [[A[i, j] for j in range(n)] for i in range(n)]
    P = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    op = 0

    for k in range(n):
        max_index = k
        max_val = abs(U[k][k])
        for i in range(k + 1, n):
            if abs(U[i][k]) > max_val:
                max_val = abs(U[i][k])
                max_index = i

        if max_index != k:
            U[k], U[max_index] = U[max_index], U[k]
            P[k], P[max_index] = P[max_index], P[k]
            if k > 0:
                for j in range(k):
                    L[k][j], L[max_index][j] = L[max_index][j], L[k][j]

        L[k][k] = 1.0
        for i in range(k + 1, n):
            L[i][k] = U[i][k] / U[k][k]
            op += 1
            for j in range(k + 1, n):
                U[i][j] -= L[i][k] * U[k][j]
                op += 2
            U[i][k] = 0.0

    return Matrix(L), Matrix(U), Matrix(P), op


def lu_decomposition(A: Matrix):
    n = A.rows
    L = [[0.0] * n for _ in range(n)]
    U = [[0.0] * n for _ in range(n)]
    op = 0

    for i in range(n):
        for j in range(i, n):
            if i == 0:
                U[i][j] = A[i, j]
            else:
                summ = 0.0
                for k in range(i):
                    summ += L[i][k] * U[k][j]
                    op += 2
                U[i][j] = A[i, j] - summ
                op += 1

        L[i][i] = 1.0

        for j in range(i + 1, n):
            if i == 0:
                L[j][i] = A[j, i] / U[i][i]
                op += 1
            else:
                summ = 0.0
                for k in range(i):
                    summ += L[j][k] * U[k][i]
                    op += 2
                L[j][i] = (A[j, i] - summ) / U[i][i]
                op += 2

    return Matrix(L), Matrix(U), op

def lu_solve(L: Matrix, U: Matrix, b: Vector):
    n = L.rows
    ops = 0
    y = [0.0] * n

    for i in range(n):
        if i == 0:
            y[i] = b[i]
        else:
            summ = 0.0
            for j in range(i):
                summ += L[i, j] * y[j]
                ops += 2
            y[i] = b[i] - summ
            ops += 1

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if i == n - 1:
            x[i] = y[i] / U[i, i]
            ops += 1
        else:
            summ = 0.0
            for j in range(i + 1, n):
                summ += U[i, j] * x[j]
                ops += 2
            x[i] = (y[i] - summ) / U[i, i]
            ops += 1

    return Vector(x), ops

def lup_solve(L: Matrix, U: Matrix, P: Matrix, b: Vector):
    ops = 0
    n = P.rows
    Pb_data = [0.0] * n

    for i in range(n):
        for j in range(n):
            if P[i, j] == 1.0:
                Pb_data[i] = b[j]
                break

    Pb = Vector(Pb_data)

    x, ops_lu = lu_solve(L, U, Pb)
    ops += ops_lu

    return x, ops

def cholesky_decomposition(A: Matrix) -> Tuple[Matrix, int]:
    n = A.rows
    if A.rows != A.cols:
        raise ValueError("Матрица должна быть квадратной")

    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i, j] - A[j, i]) > 1e-10:
                raise ValueError("Матрица несимметрична")

    L = [[0.0] * n for _ in range(n)]
    ops_count = 0

    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            for k in range(j):
                s += L[i][k] * L[j][k]
                ops_count += 2

            if i == j:
                val = A[i, i] - s
                ops_count += 1
                if val <= 0:
                    raise ValueError("Матрица не положительно определённая")
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (A[i, j] - s) / L[j][j]
                ops_count += 2

    return Matrix(L), ops_count

def cholesky_solve(L: Matrix, b: Vector) -> Tuple[Vector, int]:
    n = L.rows
    y = [0.0] * n
    x = [0.0] * n
    ops_count = 0

    for i in range(n):
        s = 0.0
        for k in range(i):
            s += L[i, k] * y[k]
            ops_count += 2
        y[i] = (b[i] - s) / L[i, i]
        ops_count += 2

    for i in range(n - 1, -1, -1):
        s = 0.0
        for k in range(i + 1, n):
            s += L[k, i] * x[k]
            ops_count += 2
        x[i] = (y[i] - s) / L[i, i]
        ops_count += 2

    return Vector(x), ops_count



def generate_matrix(n):
    A = np.array([[1 / (i + j + 1) for j in range(n)] for i in range(n)], dtype=float)
    for i in range(n):
        A[i, i] += 1e-7
    return A


def generate_spd_matrix(n):
    A = np.random.uniform(-1, 1, (n, n))

    A = (A + A.T) / 2
    A = A.T @ A + n * np.eye(n)

    return A


def generate_non_spd_matrix(n: int):
    A = np.random.uniform(-10, 10, (n, n))
    for i in range(n):
        A[i, i] = -abs(A[i, i])
    return Matrix(A.tolist())


def generate_indefinite_matrix(n: int):
    A = np.random.uniform(-1, 1, (n, n))
    A = (A + A.T) / 2
    A[0, 0] = -abs(A[0, 0])
    return Matrix(A.tolist())


def is_symmetric(A: Matrix, tol=1e-10):
    if A.rows != A.cols:
        return False
    for i in range(A.rows):
        for j in range(i + 1, A.cols):
            if abs(A[i, j] - A[j, i]) > tol:
                return False
    return True

def thomas_algorithm(a, b, c, d):
    n = len(b)
    alpha = np.zeros(n)
    beta = np.zeros(n)
    ops = 0

    gamma = b[0]
    alpha[0] = -c[0] / gamma
    beta[0] = d[0] / gamma
    ops += 3

    for i in range(1, n):
        gamma = b[i] + a[i] * alpha[i-1]
        ops += 2
        if i < n-1:
            alpha[i] = -c[i] / gamma
            ops += 1
        beta[i] = (d[i] - a[i] * beta[i-1]) / gamma
        ops += 3

    x = np.zeros(n)
    x[-1] = beta[-1]
    for i in range(n-2, -1, -1):
        x[i] = alpha[i] * x[i+1] + beta[i]
        ops += 2
    return x, ops

def generate_tridiagonal(n, diag_shift=4.0):

    a = np.zeros(n)
    b = np.zeros(n)
    c = np.zeros(n)
    for i in range(n):
        if i > 0:
            a[i] = -1.0
        if i < n-1:
            c[i] = -1.0
        b[i] = 2.0 + (diag_shift - 2.0) * (np.random.rand()*0.1 + 0.9)
    A = np.zeros((n,n))
    for i in range(n):
        A[i,i] = b[i]
        if i>0:
            A[i,i-1] = a[i]
        if i<n-1:
            A[i,i+1] = c[i]
    return a, b, c, A



def compute_error(computed: Vector, exact: Vector) -> float:
    diff = computed - exact
    return diff.norm_2() / exact.norm_2()


def compare_all_methods():
    n = 5
    a, b_diag, c, A_tridiag = generate_tridiagonal(n)

    A_spd = Matrix(A_tridiag.tolist())
    print("Матрица A:")
    print(A_spd)

    x_true = Vector([random.uniform(-10, 10) for _ in range(n)])
    b = A_spd @ x_true

    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ МЕТОДОВ РЕШЕНИЯ СЛАУ")
    print("=" * 60)

    L, chol_decomp_ops = cholesky_decomposition(A_spd)
    x_chol, chol_solve_ops = cholesky_solve(L, b)
    chol_total = chol_decomp_ops + chol_solve_ops
    chol_error = compute_error(x_chol, x_true)

    x_gauss, gauss_ops = gauss_solve(A_spd, b, pivot_type='none')
    gauss_error = compute_error(x_gauss, x_true)

    L_lu, U_lu, lu_decomp_ops = lu_decomposition(A_spd)
    x_lu, lu_solve_ops = lu_solve(L_lu, U_lu, b)
    lu_total = lu_decomp_ops + lu_solve_ops
    lu_error = compute_error(x_lu, x_true)

    d = b.data
    x_thomas, thomas_ops = thomas_algorithm(a, b_diag, c, d)
    x_thomas_vec = Vector(x_thomas.tolist())
    thomas_error = compute_error(x_thomas_vec, x_true)

    print(f"\nПрактические результаты (n={n}):")
    print("Сравнение по операциям и погрешностям:")
    print(f"{'Метод':<10} {'Операции':<10} {'Погрешность':<15}")
    print(f"{'Холецкий':<10} {chol_total:<10} {chol_error:.2e}")
    print(f"{'Гаусс':<10} {gauss_ops:<10} {gauss_error:.2e}")
    print(f"{'LU':<10} {lu_total:<10} {lu_error:.2e}")
    print(f"{'Прогонка':<10} {thomas_ops:<10} {thomas_error:.2e}")


if __name__ == "__main__":
    compare_all_methods()