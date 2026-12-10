import math

def spread(values):
    if not values:
        return 0
    moyenne = sum(values) / len(values)
    somme_ecarts_carres = 0
    for x in values:
        somme_ecarts_carres += (x - moyenne) **2
    variance = somme_ecarts_carres / len(values)
    return math.sqrt(variance)


