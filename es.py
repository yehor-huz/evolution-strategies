import time
from strategies import classicEvolution, differentialEvolution, lambdaEvolution, muLambdaEvolution, averageEvolution, evoMax
from functions import Rosenbrock, Easom, Sphere, TestFunction, Holder
from numpy import random
import numpy as np
from prettytable import PrettyTable



class EvolutionStrategies:
    def __init__(self, evoStrategy, popSize, sigma, mutation, function: TestFunction, F, cr, mu=1, lambdaVal=1, p=2):
        self.popSize = popSize
        self.sigma = sigma
        self.mutation = mutation
        self.function = function
        self.mu = mu
        self.lambdaVal = lambdaVal
        self.p = p
        self.evoStrategy = evoStrategy
        self.F = F
        self.cr = cr

        self.population = np.random.uniform(
            self.function.getLowerBound(),
            self.function.getUpperBound(),
            (self.popSize, self.function.getParameterLen())
        )
        self.population = sorted(self.population, key=lambda x: self.function(*x))

    def printPopulation(self):
        for row in self.population:
            print(row)

    def iterationRun(self, iterations):
        for _ in range(iterations):
            if self.evoStrategy == "1 + 1":
                newPop = classicEvolution(self.population, self.sigma, self.step, self.function)
            elif self.evoStrategy == "1, lambda":
                newPop = lambdaEvolution(self.population, self.sigma, self.function, self.lambdaVal)
            elif self.evoStrategy == "mu, lambda":
                newPop = muLambdaEvolution(self.population, self.sigma, self.function, self.mu, self.lambdaVal)
            elif self.evoStrategy == "mu / p, lambda":
                newPop = averageEvolution(self.population, self.sigma, self.function, self.mu, self.lambdaVal, self.p)
            elif self.evoStrategy == "evoMax":
                newPop = evoMax(self.population, self.sigma, self.function, self.mutation)
            elif self.evoStrategy == "differential evolution":
                newPop = differentialEvolution(self.population, self.function, self.F, self.cr)
            else:
                raise ValueError("Unknown strategy")

            self.population = sorted(newPop, key=lambda x: self.function(*x))
        return self.population[0]

    def distanceRun(self, epsilon):
        epsilonForRun = 100
        while epsilonForRun > epsilon:
            if self.evoStrategy == "mu, lambda":
                newPop = muLambdaEvolution(self.population, self.sigma, self.function, self.mu, self.lambdaVal)
            elif self.evoStrategy == "evoMax":
                newPop = evoMax(self.population, self.sigma, self.function, self.mutation)
            elif self.evoStrategy == "differential evolution":
                newPop = differentialEvolution(self.population, self.function, self.F, self.cr)
            else:
                raise ValueError("Unknown strategy")

            self.population = sorted(newPop, key=lambda x: self.function(*x))
            epsilonForRun = np.abs(self.function([self.population[0]]) - self.function([self.population[-1]]))
        return self.population[0]

    def meanRun(self, epsilon):
        mean = 100
        for _ in range(1000):
            if self.evoStrategy == "mu, lambda":
                newPop = muLambdaEvolution(self.population, self.sigma, self.function, self.mu, self.lambdaVal)
            elif self.evoStrategy == "evoMax":
                newPop = evoMax(self.population, self.sigma, self.function, self.mutation)
            elif self.evoStrategy == "differential evolution":
                newPop = differentialEvolution(self.population, self.function, self.F, self.cr)
            else:
                raise ValueError("Unknown strategy")

            self.population = sorted(newPop, key=lambda x: self.function(*x))

            otherMean = np.mean([self.function(*i) for i in self.population])
            if np.abs(mean - otherMean) < epsilon:
                return self.population[0]
            mean = otherMean
        return self.population[0]

def testStrategies():
    func = Sphere()
    popSize = 50
    sigma = 0.2
    mutation = 0.05
    mu = 7
    lambdaVal = 37
    p = 2
    F = 0.9
    CR = 0.8
    epsilon = 0.0001
    iterations = 200

    strategies = [
        ("mu, lambda", "iterationRun"),
        ("mu, lambda", "distanceRun"),
        ("mu, lambda", "meanRun"),
        ("evoMax", "iterationRun"),
        ("evoMax", "distanceRun"),
        ("evoMax", "meanRun"),
        ("differential evolution", "iterationRun"),
        ("differential evolution", "distanceRun"),
        ("differential evolution", "meanRun"),
    ]

    table = PrettyTable()
    table.field_names = [
        "Strategy",
        "Stop Criterion",
        "Best X",
        "Best Value f(x)",
        "Time (s)"
    ]

    for strat, stop in strategies:
        es = EvolutionStrategies(
            strat,
            popSize,
            sigma,
            mutation,
            func,
            F,
            CR,
            mu,
            lambdaVal,
            p
        )

        start = time.time()

        if stop == "iterationRun":
            best = es.iterationRun(iterations)
        elif stop == "distanceRun":
            best = es.distanceRun(epsilon)
        elif stop == "meanRun":
            best = es.meanRun(epsilon)
        else:
            continue

        elapsed = time.time() - start
        best_val = func(*best)

        table.add_row([
            strat,
            stop,
            np.round(best, 4),
            round(best_val, 6),
            round(elapsed, 4)
        ])

    print(table)


if __name__ == "__main__":
    testStrategies()

    