"""Tests for all nine methods, run through the same wrappers the app uses.

Run:  python test_methods.py
"""
import unittest

from solvers import METHODS
from methods.jacobi import jacobi_method

CUBIC = "x**3 - x - 2"
CUBIC_ROOT = 1.5213797068045676
A = [[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]]
B = [2.0, 4.0, 10.0]
X = [1.0, 2.0, 3.0]


def solve(method, *args):
    return METHODS[method]["solver"](*args)


class RootFinding(unittest.TestCase):
    def check(self, out, root):
        self.assertTrue(out["ok"], out.get("error"))
        self.assertAlmostEqual(out["result"], root, places=4)
        self.assertTrue(out["steps"])

    def test_bisection(self):
        self.check(solve("Bisection Method", CUBIC, 1.0, 2.0, 1e-6, 100), CUBIC_ROOT)

    def test_false_position(self):
        self.check(solve("False Position Method", CUBIC, 1.0, 2.0, 1e-6, 100), CUBIC_ROOT)

    def test_false_position_stays_in_bracket(self):
        out = solve("False Position Method", CUBIC, 1.0, 2.0, 1e-6, 100)
        self.assertTrue(all(1.0 <= s["xr"] <= 2.0 for s in out["steps"]))

    def test_fixed_point(self):
        self.check(solve("Fixed Point Iteration", "cos(x)", 1.0, 1e-6, 100), 0.7390851332)

    def test_newton_numeric_derivative(self):
        self.check(solve("Newton-Raphson Method", CUBIC, 1.5, None, 1e-6, 100), CUBIC_ROOT)

    def test_newton_given_derivative(self):
        self.check(solve("Newton-Raphson Method", CUBIC, 1.5, "3*x**2 - 1", 1e-6, 100), CUBIC_ROOT)

    def test_secant(self):
        self.check(solve("Secant Method", CUBIC, 1.0, 2.0, 1e-6, 100), CUBIC_ROOT)

    def test_bad_interval_is_rejected(self):
        for name in ("Bisection Method", "False Position Method"):
            self.assertFalse(solve(name, CUBIC, 2.0, 3.0, 1e-6, 100)["ok"])


class LinearSystems(unittest.TestCase):
    def check(self, out):
        self.assertTrue(out["ok"], out.get("error"))
        self.assertEqual(len(out["result"]), 3)
        for got, want in zip(out["result"], X):
            self.assertAlmostEqual(got, want, places=4)

    def test_doolittle(self):
        self.check(solve("Doolittle's Method", A, B))

    def test_thomas(self):
        self.check(solve("Thomas Algorithm", A, B))

    def test_jacobi(self):
        self.check(solve("Jacobi's Method", A, B, [0.0] * 3, 1e-8, 200))

    def test_jacobi_empty_initial_guess(self):
        self.check(solve("Jacobi's Method", A, B, None, 1e-8, 200))

    def test_gauss_seidel(self):
        self.check(solve("Gauss-Seidel Method", A, B, None, 1e-8, 200))

    def test_thomas_rejects_full_matrix(self):
        full = [[4.0, 1.0, 1.0], [1.0, 4.0, 1.0], [1.0, 1.0, 4.0]]
        self.assertFalse(solve("Thomas Algorithm", full, B)["ok"])


class JacobiErrors(unittest.TestCase):
    BIG = [[10.0, -1.0, 2.0, 0.0], [-1.0, 11.0, -1.0, 3.0], [2.0, -1.0, 10.0, -1.0], [0.0, 3.0, -1.0, 8.0]]

    def test_zero_diagonal(self):
        bad = [[0.0, -1.0, 2.0], [-1.0, 11.0, -1.0], [2.0, -1.0, 10.0]]
        self.assertFalse(jacobi_method(bad, [6.0, 25.0, -11.0], [0.0] * 3)["ok"])

    def test_not_converged(self):
        out = jacobi_method(self.BIG, [6.0, 25.0, -11.0, 15.0], [0.0] * 4, 1e-6, 2)
        self.assertFalse(out["ok"])

    def test_size_mismatch(self):
        self.assertFalse(jacobi_method(self.BIG, [6.0, 25.0], [0.0] * 4)["ok"])


if __name__ == "__main__":
    unittest.main()
