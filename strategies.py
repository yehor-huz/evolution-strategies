import numpy as np

def classicEvolution(population, sigma, function):
    newPop = []
    for parent in population:
        child = parent + np.random.normal(0, sigma, size=(1, function.getParameterLen()))
        if not function.inBound(child):
            child = function.clip(child)
        newPop.append(child)
    return newPop


def lambdaEvolution(population, sigma, function, lambdaVal):
    popSize = len(population)
    newPop = []
    for parent in population:
        for _ in range(lambdaVal):
            child = parent + np.random.normal(0, sigma, size=(1, function.getParameterLen()))
            if not function.inBound(child):
                child = function.clip(child)
            newPop.append(child)
    return sorted(newPop, key=lambda x: function(*x))[:popSize]


def muLambdaEvolution(population, sigma, function, mu, lambdaVal):
    popSize = len(population)
    newPop = []
    parentsToProduce = population[:mu]
    for parent in parentsToProduce:
        for _ in range(lambdaVal):
            child = parent + np.random.normal(0, sigma, size=(1, function.getParameterLen()))
            if not function.inBound(child):
                child = function.clip(child)
            newPop.append(child)
    newPop.extend(population)
    return sorted(newPop, key=lambda x: function(*x))[:popSize]


def averageEvolution(population, sigma, function, mu, lambdaVal, p):
    popSize = len(population)
    newPop = []
    parentsToProduce = population[:mu * p]
    averagePop = []

    for i in range(0, len(parentsToProduce), p):
        group = parentsToProduce[i:i + p]
        averageParent = np.mean(group, axis=0)
        averagePop.append(averageParent)

    for parent in averagePop:
        for _ in range(lambdaVal):
            child = parent + np.random.normal(0, sigma, size=(1, function.getParameterLen()))
            if not function.inBound(child):
                child = function.clip(child)
            newPop.append(child)

    newPop.extend(population)
    return sorted(newPop, key=lambda x: function(*x))[:popSize]

def evoMax(population, sigma, function, mutationRate=0.1):

    popSize = len(population)
    paramLen = function.getParameterLen()
    newPop = []

    fitnessValues = np.array([function(*x) for x in population], dtype=float)

    min_val = np.min(fitnessValues)
    if min_val <= 0:
        fitnessValues = fitnessValues - min_val + 1e-8
    invFitness = 1.0 / fitnessValues
    probabilities = invFitness / np.sum(invFitness)
    #print(probabilities)

    parents_idx = np.random.choice(range(popSize), size=popSize, p=probabilities)

    for idx in parents_idx:
        parent = population[idx]

        if np.random.rand() < mutationRate:
            child = np.random.uniform(
                function.getLowerBound(),
                function.getUpperBound(),
                size=(paramLen,)
            )
        else:
            child = parent + np.random.normal(0, sigma, size=(paramLen,))

        if not function.inBound(child):
            child = function.clip(child)

        newPop.append(child)

    return sorted(newPop, key=lambda x: function(*x))[:popSize]

import numpy as np

def differentialEvolution(population, function, F=0.8, CR=0.9):
    popSize = len(population)
    paramLen = function.getParameterLen()
    newPop = []


    for i in range(popSize):
        idxs = [idx for idx in range(popSize) if idx != i]
        selected = np.random.choice(idxs, 3, replace=False)
        a, b, c = [population[j] for j in selected]

        mutant = a + F * (b - c)

        if not function.inBound(mutant):
            mutant = function.clip(mutant)

        jRand = np.random.randint(0, paramLen)

        trial = np.copy(population[i])
        for j in range(paramLen):
            if np.random.rand() < CR or j == jRand:
                trial[j] = mutant[j]

        if not function.inBound(trial):
            trial = function.clip(trial)

        if function(*trial) < function(*population[i]):
            newPop.append(trial)
        else:
            newPop.append(population[i])

    return sorted(newPop, key=lambda x: function(*x))
