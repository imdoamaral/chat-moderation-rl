# Experimento 8: a mesma comparacao no CONDA (chat de Dota 2).
# python3 exp8.py <semente inicial> <semente final>
from itertools import product

from comum8 import carregar_conda, rodar_cenario, rodar_sementes

D = carregar_conda()


def run(s):
    R = []
    for prev, (ex, imp) in product(('natural', '4,5%'),
                                   (('oculta', 0), ('publica', 0), ('oculta', 1))):
        R += rodar_cenario(D, s, prev, ex, imp)
    return R


if __name__ == '__main__':
    rodar_sementes(run, 'exp8')
