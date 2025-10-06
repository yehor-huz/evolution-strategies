from numpy import random, sum


class classicEvolution:
    def __init__(self, *args):
        self.sigma = args[0]
        self.step = args[1]
        self.function = args[2]
        pass
    def __call__(self, population):
        newPop = []
        for parent in population:
            child = None
            while child is None or not self.function.inBound(*child):
                child = parent + self.sigma + random.randn(len(parent)) * self.step
            newPop.append(child)
        return newPop
    
class lambdaEvolution (classicEvolution):
    def __init__(self, *args):
        self.lambdaVal = args[3]
        super().__init__(*args)
    def __call__(self, population):
        popSize = len(population)
        newPop = []
        for parent in population:
          for _ in range(self.lambdaVal):
            child = None
            while child is None or not self.function.inBound(*child):
                child = parent + self.sigma + random.randn(len(parent)) * self.step
            newPop.append(child)
        return newPop[:popSize]

class muLambdaEvolution (classicEvolution):
    def __init__(self, *args):
        self.lambdaVal = args[3]
        self.mu = args[4]
        super().__init__(*args)
    def __call__(self, population):
        popSize = len(population)
        newPop = []
        
        
        parentsToProduce = population[:self.mu]
        
        for parent in parentsToProduce:
            for _ in range(self.lambdaVal) :
                child = None
                while child is None or not self.function.inBound(*child):
                    child = parent + self.sigma + random.randn(len(parent)) * self.step
            newPop.append(child)
        newPop = newPop + population
        return newPop[:popSize]

class averageEvolution (classicEvolution):
    def __init__(self, *args):
        self.lambdaVal = args[3]
        self.mu = args[4]
        self.p = args[5]
        super().__init__(*args)
    def __call__(self, population):
        popSize = len(population)
        newPop = []
        parentsToProduce = population[:self.mu * self.p]
        averagePop = []
        for i in range(0, self.mu, self.p):
            averageParent = parentsToProduce[i]
            for j in range(1, self.p):
                for k in range(len(averageParent)):
                    averageParent[k] += parentsToProduce[i][k]
            averageParent /= self.p
            averagePop.append(averageParent)

        for parent in averagePop:
            for _ in range(self.lambdaVal):
                child = None
                while child is None or not self.function.inBound(*child):
                    child = parent + self.sigma + random.randn(len(parent)) * self.step
            newPop.append(child)
        newPop = newPop + population
        return newPop[:popSize]

def evoMax():
    return