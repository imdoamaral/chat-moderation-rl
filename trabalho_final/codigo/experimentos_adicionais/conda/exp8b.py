# Experimento 8b: o experimento 8 sem o sinal do lexico.
# python3 exp8b.py <semente inicial> <semente final>
from comum8 import carregar_conda, rodar_cenario, rodar_sementes

D = carregar_conda()
D['termo_catalogo'] = 0   # lexico desligado


def run(s):
    R = []
    for prev, (ex, imp) in (('natural', ('publica', 0)), ('4,5%', ('oculta', 0))):
        R += rodar_cenario(D, s, prev, ex, imp)
    return R


if __name__ == '__main__':
    rodar_sementes(run, 'exp8b')
