import os
import pandas as pd
import yfinance as yf

CSV_ALERTAS = "alertas.csv"
HORIZONTES = [5, 10, 20]  # Sesiones de bolsa tras la alerta


def evaluar_alertas() -> None:
    if not os.path.exists(CSV_ALERTAS):
        print("Todavía no existe 'alertas.csv'. Ejecuta escaner.py a diario hasta acumular alertas.")
        return

    df_alertas = pd.read_csv(CSV_ALERTAS)
    if df_alertas.empty:
        print("El archivo 'alertas.csv' está vacío.")
        return

    fecha_min = df_alertas["fecha_dia"].min()
    spy_hist = yf.Ticker("SPY").history(start=fecha_min)
    if spy_hist.empty:
        print("No se pudieron descargar datos de SPY.")
        return
    spy_hist.index = spy_hist.index.tz_localize(None)

    cache_tickers = {}
    registros = []

    print(f"\nEvaluando {len(df_alertas)} alertas registradas desde {fecha_min}...\n")

    for _, fila in df_alertas.iterrows():
        ticker = fila["ticker"]
        fecha_alerta = pd.to_datetime(fila["fecha_dia"])

        if ticker not in cache_tickers:
            hist = yf.Ticker(ticker).history(start=fecha_min)
            if not hist.empty:
                hist.index = hist.index.tz_localize(None)
            cache_tickers[ticker] = hist

        df_tk = cache_tickers[ticker]
        if df_tk.empty:
            continue

        # Toma desde el primer día bursátil igual o posterior a la alerta
        ventana_tk = df_tk[df_tk.index >= fecha_alerta]
        if len(ventana_tk) < 2:
            continue

        ventana_spy = spy_hist["Close"].reindex(ventana_tk.index).ffill()
        precio_entrada = float(ventana_tk["Close"].iloc[0])
        spy_entrada = float(ventana_spy.iloc[0])

        res = {
            "fecha": fila["fecha_dia"],
            "ticker": ticker,
            "score": fila["kahneman_score"],
            "entrada": round(precio_entrada, 2),
        }

        for h in HORIZONTES:
            if len(ventana_tk) > h:
                ret_tk = ((float(ventana_tk["Close"].iloc[h]) / precio_entrada) - 1) * 100
                ret_spy = ((float(ventana_spy.iloc[h]) / spy_entrada) - 1) * 100
                res[f"ret_{h}d"] = round(ret_tk, 2)
                res[f"alpha_{h}d"] = round(ret_tk - ret_spy, 2)
            else:
                res[f"ret_{h}d"] = None
                res[f"alpha_{h}d"] = None

        registros.append(res)

    if not registros:
        print("Aún no han pasado suficientes sesiones de bolsa para evaluar las alertas.")
        return

    df_res = pd.DataFrame(registros)
    print(df_res.to_string(index=False))

    print("\n=== RESUMEN ESTADÍSTICO (RENTABILIDAD Y VENTAJA FRENTE AL S&P 500) ===")
    for h in HORIZONTES:
        validos = df_res[f"ret_{h}d"].dropna()
        alphas = df_res[f"alpha_{h}d"].dropna()
        if validos.empty:
            print(f"+{h:2d} sesiones: pendiente de completar tiempo.")
            continue
        tasa_acierto = (validos > 0).mean() * 100
        supera_spy = (alphas > 0).mean() * 100
        print(
            f"+{h:2d} sesiones (n={len(validos):2d}) | "
            f"Retorno medio: {validos.mean():+6.2f}% | "
            f"Acierto: {tasa_acierto:5.1f}% | "
            f"Alpha vs SPY: {alphas.mean():+6.2f}% (bate al SPY el {supera_spy:5.1f}%)"
        )


if __name__ == "__main__":
    evaluar_alertas()