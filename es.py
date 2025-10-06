from strategies import classicEvolution, lambdaEvolution, muLambdaEvolution, averageEvolution, evoMax
from functions import Rosenbrock, Easom, Sphere, TestFunction
from numpy import random

ES = {"1 + 1" : classicEvolution, "1, lambda" : lambdaEvolution, "mu, lambda" : muLambdaEvolution, "mu / p, lambda" : averageEvolution, "EvoMax" : evoMax}

class EvolutionStrategies:
    def __init__(self,evoStrategy, popSize, sigma, step, function : TestFunction, mu=1, lambdaVal=1, p=2):
        self.popSize = popSize
        self.sigma = sigma
        self.step = step
        self.function = function
        self.mu = mu
        self.lambdaVal = lambdaVal
        self.p = p
        self.evolution = ES[evoStrategy](sigma, step, function, lambdaVal, mu, p)
        
        self.population = self.function.getLowerBound() + random.rand(self.popSize, self.function.getParameterLen()) * (self.function.getUpperBound() - self.function.getLowerBound())
        #check why  key=lambda x: self.function(x) does not work as expected
        self.population = sorted(self.population, key=lambda x: self.function(*x))
        pass

    def printPopulation(self):
        for row in self.population:
            print(row)

    def test(self):
        self.printPopulation()
        self.population = self.evolution(self.population)
        self.printPopulation()

rosenbrock = Rosenbrock()
popSize = 20
sigma = 1
step = 0.1
mu = 3
lambdaVal = 5
p = 2
es = EvolutionStrategies(
    "mu / p, lambda",
    popSize,
    sigma,
    step,
    rosenbrock,
    mu,
    lambdaVal,
    p
)

es.test()
    