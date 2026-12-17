# Numerical Studio

**Try it online:** https://numerical-hanan.streamlit.app ([العربية](https://numerical-hanan.streamlit.app/?lang=ar))

Solves root-finding problems and linear systems with nine methods and shows every step. It comes as a web app that draws each iteration, and as a desktop app that exports the solution to PDF.

![Web app drawing False Position](screenshots/web-root.png)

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
streamlit run web_app.py
```

That opens the web app. For the desktop app, run `python main.py`.

Needs Python 3.10 or newer. The desktop app also needs Tkinter, which comes with the Windows installer. `fpdf2` is only used for the PDF export.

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

- `web_app.py`: web app
- `main.py`: desktop window, input checks and PDF export
- `solvers.py`: the solver layer both apps share
- `methods/`: one file per method
- `validation.py`: input checks
- `test_methods.py`: tests

University team project, Numerical Computing, Delta University.
