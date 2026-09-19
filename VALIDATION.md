# Validación de correcciones

Separa limpieza de mensajes del entrenamiento GPU y evita convertir contenido nulo en la respuesta literal None.

2 pruebas puras; entrenamiento y carga CUDA no ejecutados.

Comando desde la raíz del proyecto (con pytest y las dependencias de desarrollo instaladas):

```bash
PYTHONPATH=src python -m pytest -q tests
```
