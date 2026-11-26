"""Règle d'arrêt : delta_t < epsilon pendant k pas consécutifs."""


class Detecteur:
    def __init__(self, epsilon, k, min_pas):
        self.epsilon, self.k, self.min_pas, self.suite = epsilon, k, min_pas, 0

    def __call__(self, delta, i):
        self.suite = self.suite + 1 if delta < self.epsilon else 0
        return self.suite >= self.k and i + 1 >= self.min_pas


def pas_d_arret(deltas, epsilon, k, min_pas, total):
    """Simule l'arrêt sur une courbe enregistrée ; renvoie le nombre de pas calculés."""
    detecteur = Detecteur(epsilon, k, min_pas)
    for i, delta in enumerate(deltas, start=1):
        if i < total - 1 and detecteur(delta, i):
            return i + 1
    return total
