package methods

import "math"

type Vec []float64

type Func func(Vec) float64

type Result struct {
	X          Vec
	Iterations int
	FValue     float64
}

const gradH = 1e-7

func clone(v Vec) Vec {
	c := make(Vec, len(v))
	copy(c, v)
	return c
}

func Norm(v Vec) float64 {
	s := 0.0
	for _, x := range v {
		s += x * x
	}
	return math.Sqrt(s)
}

func normDiff(a, b Vec) float64 {
	s := 0.0
	for i := range a {
		d := a[i] - b[i]
		s += d * d
	}
	return math.Sqrt(s)
}

func shift(x Vec, alpha float64, d Vec) Vec {
	r := make(Vec, len(x))
	for i := range x {
		r[i] = x[i] + alpha*d[i]
	}
	return r
}

func Gradient(f Func, x Vec) Vec {
	n := len(x)
	g := make(Vec, n)
	xc := clone(x)
	fx := f(x)
	for i := 0; i < n; i++ {
		xc[i] += gradH
		g[i] = (f(xc) - fx) / gradH
		xc[i] = x[i]
	}
	return g
}

func antigrad(f Func, x Vec) Vec {
	g := Gradient(f, x)
	for i := range g {
		g[i] = -g[i]
	}
	return g
}

func dot(a, b Vec) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func matVec(M [][]float64, v Vec) Vec {
	n := len(v)
	r := make(Vec, n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			r[i] += M[i][j] * v[j]
		}
	}
	return r
}

func hessian(f Func, x Vec) [][]float64 {
	n := len(x)
	const hH = 1e-5
	fx := f(x)
	H := make([][]float64, n)
	for i := range H {
		H[i] = make([]float64, n)
		for j := 0; j < n; j++ {
			xi := clone(x)
			xj := clone(x)
			xij := clone(x)
			xi[i] += hH
			xj[j] += hH
			xij[i] += hH
			xij[j] += hH
			H[i][j] = (f(xij) - f(xi) - f(xj) + fx) / (hH * hH)
		}
	}
	return H
}

func solveLinear(H [][]float64, b Vec) Vec {
	n := len(b)
	mat := make([][]float64, n)
	for i := range mat {
		mat[i] = make([]float64, n+1)
		copy(mat[i][:n], H[i])
		mat[i][n] = b[i]
	}
	for col := 0; col < n; col++ {
		maxRow := col
		for row := col + 1; row < n; row++ {
			if math.Abs(mat[row][col]) > math.Abs(mat[maxRow][col]) {
				maxRow = row
			}
		}
		mat[col], mat[maxRow] = mat[maxRow], mat[col]
		if math.Abs(mat[col][col]) < 1e-14 {
			continue
		}
		for row := col + 1; row < n; row++ {
			factor := mat[row][col] / mat[col][col]
			for k := col; k <= n; k++ {
				mat[row][k] -= factor * mat[col][k]
			}
		}
	}
	p := make(Vec, n)
	for i := n - 1; i >= 0; i-- {
		p[i] = mat[i][n]
		for j := i + 1; j < n; j++ {
			p[i] -= mat[i][j] * p[j]
		}
		if math.Abs(mat[i][i]) > 1e-14 {
			p[i] /= mat[i][i]
		}
	}
	return p
}

func goldenSection(f Func, x, dir Vec, lo, hi float64) float64 {
	phi := (math.Sqrt(5) - 1) / 2 // ≈ 0.618
	a, b := lo, hi
	c := b - phi*(b-a)
	d := a + phi*(b-a)
	fc := f(shift(x, c, dir))
	fd := f(shift(x, d, dir))
	for b-a > 1e-10 {
		if fc < fd {
			b, d, fd = d, c, fc
			c = b - phi*(b-a)
			fc = f(shift(x, c, dir))
		} else {
			a, c, fc = c, d, fd
			d = a + phi*(b-a)
			fd = f(shift(x, d, dir))
		}
	}
	return (a + b) / 2
}

func rosenbrock(v Vec) float64 {
	x, y := v[0], v[1]
	return math.Pow(1-x, 2) + 100*math.Pow(y-x*x, 2)
}

func fAlpha(f Func, x Vec, ei Vec, alpha float64) float64 {
	xNew := clone(x)
	for j := range xNew {
		xNew[j] += alpha * ei[j]
	}
	return f(xNew)
}

func bracket(f Func, x Vec, ei Vec) (float64, float64) {
	alpha := 0.0
	step := 0.1

	fCurr := fAlpha(f, x, ei, alpha)
	fNext := fAlpha(f, x, ei, alpha+step)

	if fNext > fCurr {
		step = -step
	}

	for fAlpha(f, x, ei, alpha+step) < fAlpha(f, x, ei, alpha) {
		alpha += step
		step *= 2
	}

	a := min(alpha, alpha+step)
	b := max(alpha, alpha+step)
	return a, b
}

// Метод покоординатного спуска
func CoordinateDescent(f Func, x0 Vec, eps float64, maxIter int) Result {
	x := clone(x0)
	n := len(x)

	for iter := 0; iter < maxIter; iter++ {
		xPrev := clone(x)

		for i := 0; i < n; i++ {
			ei := make(Vec, n)
			ei[i] = 1.0
			a, b := bracket(f, x, ei)
			alpha := goldenSection(f, x, ei, a, b)
			x[i] += alpha
		}

		if normDiff(x, xPrev) <= eps {
			return Result{X: x, Iterations: iter + 1, FValue: f(x)}
		}
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// Градиентные методы

// градиентный метод с дроблением шага.

func GradientStepHalving(f Func, x0 Vec, alpha0, epsFrac, lambda, stopEps float64, maxIter int) Result {
	x := clone(x0)

	for iter := 0; iter < maxIter; iter++ {
		grad := Gradient(f, x)
		gNorm := Norm(grad)
		if gNorm <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}

		gNormSq := gNorm * gNorm
		dir := make(Vec, len(x))
		for i, g := range grad {
			dir[i] = -g
		}

		fx := f(x)
		alpha := alpha0

		for {
			xNew := shift(x, alpha, dir)
			if f(xNew)-fx <= -alpha*epsFrac*gNormSq {
				x = xNew
				break
			}
			alpha *= lambda
		}
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// градиентный метод с постоянным шагом.

func GradientConstantStep(f Func, x0 Vec, alpha, stopEps float64, maxIter int) Result {
	x := clone(x0)

	for iter := 0; iter < maxIter; iter++ {
		grad := Gradient(f, x)
		if Norm(grad) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}
		for i, g := range grad {
			x[i] -= alpha * g
		}
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// градиентный спуск с заранее заданным шагом

func GradientDivergentSeries(f Func, x0 Vec, stopEps float64, maxIter int) Result {
	x := clone(x0)

	for iter := 0; iter < maxIter; iter++ {
		grad := Gradient(f, x)
		if Norm(grad) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}
		alpha := 1.0 / float64(iter+1)
		for i, g := range grad {
			x[i] -= alpha * g
		}
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// метод наискорейшего градиентного спуска

func SteepestGradientDescent(f Func, x0 Vec, stopEps float64, maxIter int) Result {
	x := clone(x0)

	for iter := 0; iter < maxIter; iter++ {
		grad := Gradient(f, x)
		if Norm(grad) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}

		dir := make(Vec, len(x))
		for i, g := range grad {
			dir[i] = -g
		}

		alpha := goldenSection(f, x, dir, -100, 100.0)
		x = shift(x, alpha, dir)
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// Ускоренные градиентные методы

// ускоренный градиентный метод p-го порядка.

func AcceleratedGradient(f Func, x0 Vec, p int, stopEps float64, maxIter int) Result {
	x := clone(x0)

	for iter := 0; iter < maxIter; iter++ {
		grad := Gradient(f, x)
		if Norm(grad) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}

		y := clone(x)
		for s := 0; s < p; s++ {
			gY := Gradient(f, y)
			if Norm(gY) < 1e-14 {
				break
			}
			dirY := make(Vec, len(y))
			for i, g := range gY {
				dirY[i] = -g
			}
			alpha := goldenSection(f, y, dirY, 0, 100.0)
			y = shift(y, alpha, dirY)
		}

		dir := make(Vec, len(x))
		for i := range x {
			dir[i] = y[i] - x[i]
		}
		if Norm(dir) < 1e-14 {
			return Result{X: x, Iterations: iter + 1, FValue: f(x)}
		}

		alpha := goldenSection(f, x, dir, 0, 100.0)
		x = shift(x, alpha, dir)
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// Метод сопряженных направлений
func ConjugateDirections(f Func, x0 Vec, stopEps float64, maxIter int) Result {
	n := len(x0)
	x := clone(x0)
	g := Gradient(f, x)
	d := make(Vec, n)
	for i, gi := range g {
		d[i] = -gi
	}

	for iter := 0; iter < maxIter; iter++ {
		if Norm(g) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}

		a, b := bracket(f, x, d)
		alpha := goldenSection(f, x, d, a, b)
		xNew := shift(x, alpha, d)
		gNew := Gradient(f, xNew)

		var dNew Vec
		if (iter+1)%n == 0 {
			dNew = make(Vec, n)
			for i, gi := range gNew {
				dNew[i] = -gi
			}
		} else {
			// A*d ≈ (f'(x + h*d) - f'(x)) / h
			const hCD = 1e-5
			xh := shift(x, hCD, d)
			gxh := Gradient(f, xh)
			Ad := make(Vec, n)
			for i := range Ad {
				Ad[i] = (gxh[i] - g[i]) / hCD
			}
			dAd := dot(d, Ad)
			beta := 0.0
			if math.Abs(dAd) > 1e-14 {
				beta = dot(gNew, Ad) / dAd
			}
			dNew = make(Vec, n)
			for i := range dNew {
				dNew[i] = -gNew[i] + beta*d[i]
			}
		}
		x, g, d = xNew, gNew, dNew
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// Метод Флетчера-Ривза
func FletcherReeves(f Func, x0 Vec, stopEps float64, maxIter int) Result {
	n := len(x0)
	x := clone(x0)
	g := Gradient(f, x)
	d := make(Vec, n)
	for i, gi := range g {
		d[i] = -gi
	}

	for iter := 0; iter < maxIter; iter++ {
		gNormSq := dot(g, g)
		if math.Sqrt(gNormSq) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}

		a, b := bracket(f, x, d)
		alpha := goldenSection(f, x, d, a, b)
		xNew := shift(x, alpha, d)
		gNew := Gradient(f, xNew)

		beta := 0.0
		if (iter+1)%n != 0 {
			beta = dot(gNew, gNew) / gNormSq
		}
		dNew := make(Vec, n)
		for i := range dNew {
			dNew[i] = -gNew[i] + beta*d[i]
		}
		x, g, d = xNew, gNew, dNew
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// Метод Полака-Рибьера
func PolakRibiere(f Func, x0 Vec, stopEps float64, maxIter int) Result {
	n := len(x0)
	x := clone(x0)
	g := Gradient(f, x)
	d := make(Vec, n)
	for i, gi := range g {
		d[i] = -gi
	}

	for iter := 0; iter < maxIter; iter++ {
		gNormSq := dot(g, g)
		if math.Sqrt(gNormSq) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}

		a, b := bracket(f, x, d)
		alpha := goldenSection(f, x, d, a, b)
		xNew := shift(x, alpha, d)
		gNew := Gradient(f, xNew)

		beta := 0.0
		if (iter+1)%n != 0 {
			diff := make(Vec, n)
			for i := range diff {
				diff[i] = gNew[i] - g[i]
			}
			beta = dot(gNew, diff) / gNormSq
			if beta < 0 {
				beta = 0
			}
		}
		dNew := make(Vec, n)
		for i := range dNew {
			dNew[i] = -gNew[i] + beta*d[i]
		}
		x, g, d = xNew, gNew, dNew
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// Метод Ньютона
func Newton(f Func, x0 Vec, stopEps float64, maxIter int) Result {
	x := clone(x0)

	for iter := 0; iter < maxIter; iter++ {
		g := Gradient(f, x)
		if Norm(g) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}

		H := hessian(f, x)
		negG := make(Vec, len(g))
		for i, gi := range g {
			negG[i] = -gi
		}
		p := solveLinear(H, negG)

		a, b := bracket(f, x, p)
		alpha := goldenSection(f, x, p, a, b)
		x = shift(x, alpha, p)
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}

// Квазиньютоновский метод с поправкой ранга 1
func QuasiNewtonRank1(f Func, x0 Vec, stopEps float64, maxIter int) Result {
	n := len(x0)
	x := clone(x0)

	H := make([][]float64, n)
	for i := range H {
		H[i] = make([]float64, n)
		H[i][i] = 1.0
	}

	for iter := 0; iter < maxIter; iter++ {
		g := Gradient(f, x)
		if Norm(g) <= stopEps {
			return Result{X: x, Iterations: iter, FValue: f(x)}
		}

		dir := make(Vec, n)
		for i, v := range matVec(H, g) {
			dir[i] = -v
		}

		a, b := bracket(f, x, dir)
		alpha := goldenSection(f, x, dir, a, b)
		xNew := shift(x, alpha, dir)
		gNew := Gradient(f, xNew)

		if (iter+1)%(n+1) == 0 {
			for i := range H {
				for j := range H[i] {
					if i == j {
						H[i][j] = 1.0
					} else {
						H[i][j] = 0.0
					}
				}
			}
		} else {
			delta := make(Vec, n)
			gamma := make(Vec, n)
			for i := range delta {
				delta[i] = xNew[i] - x[i]
				gamma[i] = gNew[i] - g[i]
			}
			Hgamma := matVec(H, gamma)
			w := make(Vec, n)
			for i := range w {
				w[i] = delta[i] - Hgamma[i]
			}
			denom := dot(w, gamma)
			if math.Abs(denom) > 1e-14 {
				for i := 0; i < n; i++ {
					for j := 0; j < n; j++ {
						H[i][j] += w[i] * w[j] / denom
					}
				}
			}
		}
		x = xNew
	}
	return Result{X: x, Iterations: maxIter, FValue: f(x)}
}
