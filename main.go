// ДЗ 3-5
package main

import (
	"fmt"
	"optimization-methods-3/methods"
)

func main() {

	// f(x) = 9x1^2 + x2^2
	f := func(x methods.Vec) float64 {
		return 9*x[0]*x[0] + x[1]*x[1]
	}

	x0 := methods.Vec{1.0, 1.0}
	const stopEps = 0.05
	const coordEps = 0.05
	const maxIter = 100_000

	fmt.Println("Метод\t\t\t\t\t\t\t\t\t\t\t\t it\t\t x*\t\t\t\t\t\t f(x*)")

	// Метод покоординатного спуска

	r := methods.CoordinateDescent(f, x0, coordEps, maxIter)
	printResult("Покоординатный спуск", r)

	// Градиентные методы

	// Метод с дроблением шага (a_0=1, eps=0.1, lambda=0.5)

	r = methods.GradientStepHalving(f, x0, 1.0, 0.1, 0.5, stopEps, maxIter)
	printResult("Дробление шага  (a0=1, eps_frac=0.1, lambda=0.5)", r)

	// Метод с постоянным шагом (a=0.01)

	r = methods.GradientConstantStep(f, x0, 0.01, stopEps, maxIter)
	printResult("Постоянный шаг  (a=0.01)", r)

	// Метод расходящегося ряда (a_k = 1/k)

	r = methods.GradientDivergentSeries(f, x0, stopEps, maxIter)
	printResult("Расходящийся ряд  (a_k = 1/k)", r)

	// Метод наискорейшего градиентного спуска
	r = methods.SteepestGradientDescent(f, x0, stopEps, maxIter)
	printResult("Наискорейший градиентный спуск (МНГС)", r)

	// Ускоренные градиентные методы

	// Ускоренный метод 2-го порядка (p = n = 2)

	r = methods.AcceleratedGradient(f, x0, 2, stopEps, maxIter)
	printResult("Ускоренный градиентный спуск  (p=2)", r)

	// Ускоренный метод 3-го порядка (p = 3)

	r = methods.AcceleratedGradient(f, x0, 3, stopEps, maxIter)
	printResult("Ускоренный градиентный спуск  (p=3)", r)

	// Методы сопряженных направлений

	r = methods.ConjugateDirections(f, x0, stopEps, maxIter)
	printResult("Сопряженные направления (формула 3.3)", r)

	r = methods.FletcherReeves(f, x0, stopEps, maxIter)
	printResult("Флетчер-Ривз", r)

	r = methods.PolakRibiere(f, x0, stopEps, maxIter)
	printResult("Полак-Рибьер", r)

	// Метод Ньютона

	r = methods.Newton(f, x0, stopEps, maxIter)
	printResult("Метод Ньютона (модифицированный)", r)

	// Квазиньютоновский метод с поправкой ранга 1

	r = methods.QuasiNewtonRank1(f, x0, stopEps, maxIter)
	printResult("Квазиньютон (ранг 1)", r)
}

func printResult(name string, r methods.Result) {
	fmt.Printf("  %-48s  %5d  (%8.5f,%8.5f)  %10.2e\n",
		name, r.Iterations, r.X[0], r.X[1], r.FValue)
}
