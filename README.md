# Numerical Studio

A desktop calculator that solves root-finding problems and linear systems, shows every step, and exports the solution to PDF.

![False Position on x^3 - x - 2](screenshots/false-position.png)
![Thomas Algorithm on a 3x3 system](screenshots/thomas.png)

## Methods

| Root finding, f(x) = 0 | Linear systems, Ax = b |
|---|---|
| Bisection | Doolittle (LU) |
| False Position | Thomas (tridiagonal) |
| Fixed Point | Jacobi |
| Newton-Raphson | Gauss-Seidel |
| Secant | |

## Run it

```
pip install -r requirements.txt
python main.py
```

Needs Python 3.10 or newer with Tkinter, which comes with the Windows installer. `fpdf2` is only used for the PDF export.

Write powers as `x**3` or `x^3`. Functions such as `sin`, `cos`, `exp`, `log` and `sqrt` work.

## Test it

```
python test_methods.py
```

17 tests cover all nine methods and the main input errors.

## Good to know

- The False Position tolerance is a percentage, the relative error of the root. The other iterative methods use an absolute difference.
- Bisection and False Position show their last estimate if they reach the iteration limit first.

## Files

- `main.py`: window, input checks and PDF export
- `methods/`: one file per method
- `validation.py`: input checks
- `test_methods.py`: tests

University team project, Numerical Computing, Delta University.
