# NBA Points Tracker

Predice los **puntos de cada equipo y el total de cada juego de la NBA** con Random Forest, publica las predicciones del día y mide, juego por juego, si el modelo le gana a la línea de Over/Under de Las Vegas.

**Demo:** https://nba-points-tracker.netlify.app/

## Resultado hasta ahora

Evaluación prospectiva (solo predicciones registradas **antes** del tip-off), 2026-27:

| | MAE del total (puntos) |
|---|---|
| Random Forest | **16.3** |
| Línea de Vegas (Over/Under) | **14.6** |

222 juegos evaluados. **El modelo aún no supera al mercado**, y este repositorio existe justamente para medirlo con honestidad: la cifra se actualiza sola cada día. <!-- REVISAR: actualizar las cifras si cambian -->

## Cómo funciona

1. **Ingesta.** Resultados y estadísticas de equipo con `nba_api`; agenda del día, líneas O/U y reporte de lesiones desde la API pública de ESPN.
2. **Features pre-partido** (26 variables, calculadas solo con partidos *anteriores* al juego):
   - ratings ofensivo y defensivo y ritmo de juego, en ventanas de 5 y 10 partidos;
   - puntos anotados y permitidos recientes, descanso, partidos consecutivos (back-to-back) y racha;
   - promedio de puntos en los enfrentamientos directos;
   - porcentaje de minutos disponibles por lesiones.
3. **Modelo.** Dos `RandomForestRegressor` (puntos del local y del visitante) en un pipeline de scikit-learn con imputación por mediana (200 árboles, profundidad máxima 8, `random_state=42`). Se reentrena los lunes y se versiona cada modelo.
4. **Predicción sin fuga de información.** Cada predicción se guarda con su marca de tiempo y solo cuenta si fue emitida antes del tip-off.
5. **Evaluación.** MAE y RMSE sobre predicciones ya resueltas, comparadas con la línea de Vegas.
6. **Publicación.** El pipeline exporta un `data.json` y el sitio estático se despliega en Netlify.

## Estructura

```
run_daily.py            orquesta el pipeline diario
pipeline/
  setup_db.py           esquema SQLite (juegos, líneas, features, lesiones, predicciones, versiones)
  ingest_games.py       resultados, agenda y líneas O/U
  ingest_injuries.py    reporte de lesiones
  compute_features.py   estadísticas móviles
  model.py              entrenamiento, predicción y evaluación
  export.py             snapshot a public/data.json
public/                 dashboard estático (index.html + data.json)
```

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_daily.py          # datos de hoy + predicciones
python run_daily.py --full   # primera vez: descarga el game log completo
python run_daily.py --eval   # solo muestra las métricas actuales
```

Ejecútalo **antes del primer juego del día**, para que la predicción quede registrada antes del tip-off.

## Limitaciones

- El modelo solo usa estadísticas de equipo y disponibilidad; no incluye información de alineaciones confirmadas ni de mercado.
- La muestra es de una sola temporada en curso, así que las métricas todavía son ruidosas.
- Depende de APIs públicas (`nba_api` y ESPN) que pueden cambiar sin aviso.

## Autor

César Carrillo Martínez · [LinkedIn](https://www.linkedin.com/in/cesarcm44/) · [GitHub](https://github.com/cesarcm590)
