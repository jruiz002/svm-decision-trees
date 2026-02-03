# Rutas
DATA_PATH = "high_diamond_ranked_10min.csv"

# Variables objetivo
TARGET_COLUMN = "blueWins"

# Parámetros de división de datos
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Columnas redundantes o que causan Data Leakage
# Estas son columnas espejo (red es el negativo de blue) o información no disponible al minuto 10
COLUMNS_TO_DROP = [
    'gameId',  # ID no es predictivo
    # Columnas del equipo rojo (redundantes con las de blue)
    'redWardsPlaced', 'redWardsDestroyed', 'redFirstBlood', 
    'redKills', 'redDeaths', 'redAssists', 'redEliteMonsters',
    'redDragons', 'redHeralds', 'redTowersDestroyed',
    'redTotalGold', 'redAvgLevel', 'redTotalExperience',
    'redTotalMinionsKilled', 'redTotalJungleMinionsKilled',
    # Estas columnas son el negativo de las de blue (redundantes)
    'redGoldDiff', 'redExperienceDiff', 'redCSPerMin', 'redGoldPerMin'
]

# Kernels de SVM para probar
SVM_KERNELS = {
    'linear': 'linear',
    'rbf': 'rbf'
}
