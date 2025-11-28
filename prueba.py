import requests, json

datos = {
    'TeamStartingEquipmentValue': 20000,
    'Diff_Equipo_Value': 0,
    'Es_Eco_Buy': 0,
    'Team_Terrorist': 0,
    'RLethalGrenadesThrown': 0,
    'RNonLethalGrenadesThrown': 2,
    'Arma_PrimaryAssaultRifle': 5,
    'Map_de_mirage': 1
}

url = 'http://127.0.0.1:5000/predecir_ronda'
try:
    res = requests.post(url, json=datos)
    print(json.dumps(res.json(), indent=2))
except Exception as e:
    print(e)