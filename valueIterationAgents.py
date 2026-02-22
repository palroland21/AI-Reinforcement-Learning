# valueIterationAgents.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# valueIterationAgents.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


import mdp, util

from learningAgents import ValueEstimationAgent
import collections

class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        # Write value iteration code here
        "*** YOUR CODE HERE ***"
        # Q(s,a) = suma( T(s,a,s') * ( R(s,a,s') + discount * V(s') ) )
        for _ in range(self.iterations):
            # newValues = V{k+1} si self.values = V{k}
            newValues = util.Counter()

            # parcurg toate starile din MDP
            for state in self.mdp.getStates():

                if self.mdp.isTerminal(state):
                    newValues[state] = 0
                    continue

                actions = self.mdp.getPossibleActions(state)

                # calculez Q(state, action) pentru fiecare actiune si aleg care da cel mai mare castig
                bestQ = float("-inf")
                for a in actions:
                    q = self.computeQValueFromValues(state, a)
                    if q > bestQ:
                        bestQ = q

                newValues[state] = bestQ

            self.values = newValues


    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]


    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        "*** YOUR CODE HERE ***"
        # Q(s,a) = sum{s'} T(s,a,s') * ( R(s,a,s') + discount * V(s') )
        # T(s,a,s') => probabilitatea de a ajunge in s', din "s" cu actiunea "a"
        # R(s,a,s') => recompensa primita pentru tranzitia s -> s'
        # discount = cat de mult conteaza viitorul
        # V(s') => valoarea starii urmatoare
        q = 0

        for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action):  # probabilitatea depinde de noise
            # reward -> daca din state facem action si ajungem in nextState
            reward = self.mdp.getReward(state, action, nextState)

            q += prob * (reward + self.discount * self.values[nextState])

        return q

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        "*** YOUR CODE HERE ***"
        if self.mdp.isTerminal(state):
            return None

        actions = self.mdp.getPossibleActions(state)
        if not actions:
            return None

        # caut max Q(state, action)
        bestAction = None
        bestQ = float("-inf")

        for a in actions:
            q = self.computeQValueFromValues(state, a)

            if q > bestQ:
                bestQ = q
                bestAction = a

        return bestAction

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)


class PrioritizedSweepingValueIterationAgent(ValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A PrioritizedSweepingValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs prioritized sweeping value iteration
        for a given number of iterations using the supplied parameters.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100, theta = 1e-5):
        """
          Your prioritized sweeping value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy.
        """
        self.theta = theta
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    # actualizez doar starile care merita, nu toate
    def runValueIteration(self):
        "*** YOUR CODE HERE ***"
        # compun predecesorul pt fiecare state
        states = self.mdp.getStates()
        predecessors = {}
        for s in states:
            predecessors[s] = set()

        # util pt ca daca actualizez o stare s, nu mai vreau sa recalculez tot MDPul
        for p in states:
            actions = self.mdp.getPossibleActions(p)
            for a in actions:
                for nextState, prob in self.mdp.getTransitionStatesAndProbs(p, a):
                    if prob > 0:
                        predecessors[nextState].add(p)

        pq = util.PriorityQueue()

        for s in states:
            if self.mdp.isTerminal(s):
                continue

            actions = self.mdp.getPossibleActions(s)

            bestQ = float("-inf")
            for a in actions:
                q = self.computeQValueFromValues(s, a)
                if q > bestQ:
                    bestQ = q

            # diff = cat de mult s-ar schimba V(s) daca l-as actualiza
            diff = abs(self.values[s] - bestQ)
             # diff mare => merita facut updateul
             # diff mica => aproape inutil updateul => nu merita
            pq.update(s, -diff) # salvez -diff pt ca PQ scoate elementul cel mai mic


        for _ in range(self.iterations):
            if pq.isEmpty():
                break

            s = pq.pop()

            if not self.mdp.isTerminal(s):
                actions = self.mdp.getPossibleActions(s)

                bestQ = float("-inf")
                for a in actions:
                    q = self.computeQValueFromValues(s, a)
                    if q > bestQ:
                        bestQ = q

                self.values[s] = bestQ

            # actualizez predecesorii
            for p in predecessors[s]:
                if self.mdp.isTerminal(p):
                    continue

                actions = self.mdp.getPossibleActions(p)

                bestQp = float("-inf")
                for a in actions:
                    q = self.computeQValueFromValues(p, a)
                    if q > bestQp:
                        bestQp = q

                # schimb doar daca diff > theta, astfel ignor schimbarile mici, si schimb doar cele semnificative
                diff = abs(self.values[p] - bestQp)
                if diff > self.theta:
                    pq.update(p, -diff)

