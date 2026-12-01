import os
from datetime import datetime

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

CSV_ALERTAS = "alertas.csv"
HORIZONTES = [5, 10, 20]  # Sesiones de bolsa tras la alerta

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()


def enviar_telegram_html(texto: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Aviso] Sin credenciales de Telegram; el informe solo se muestra en consola.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": texto[:4000],
                "parse_mode": "HTML",
            },
            timeout=15,
        )
        if not resp.ok:
            print(f"[Aviso] Telegram devolvió error ({resp.status_code}): {resp.text}")
    except Exception as e:
        print(f"[Aviso] No se pudo enviar el informe a Telegram: {e}")


def limpiar_tz(df: pd.DataFrame) -> pd.DataFrame:
    if not df.empty and getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df


def calcular_estadisticas_grupo(df_grupo: pd.DataFrame) -> dict:
    stats = {"total_filas": len(df_grupo), "horizontes": {}}
    for h in HORIZONTES:
        ret = df_grupo[f"ret_{h}d"].dropna()
        alpha = df_grupo[f"alpha_{h}d"].dropna()
        if ret.empty:
            stats["horizontes"][h] = None
        else:
            stats["horizontes"][h] = {
                "n": len(ret),
                "ret_medio": float(ret.mean()),
                "acierto_pct": float((ret > 0).mean() * 100),
                "alpha_medio": float(alpha.mean()),
                "bate_spy_pct": float((alpha > 0).mean() * 100),
            }
    return stats


def formatear_bloque_html(titulo: str, stats: dict) -> list[str]:
    lineas = [f"<b>{titulo}</b> (registradas: {stats['total_filas']})"]
    if stats["total_filas"] == 0:
        lineas.append("  • Sin alertas en esta categoría.")
        return lineas

    for h in HORIZONTES:
        datos = stats["horizontes"][h]
        if not datos:
            lineas.append(f"  • +{h}d: esperando a completar sesiones")
        else:
            lineas.append(
                f"  • +{h}d (n={datos['n']}): "
                f"Ret <b>{datos['ret_medio']:+.2f}%</b> | "
                f"Alpha <b>{datos['alpha_medio']:+.2f}%</b> | "
                f"Acierto {datos['acierto_pct']:.0f}% "
                f"(bate SPY {datos['bate_spy_pct']:.0f}%)"
            )
    return lineas


def evaluar_alertas() -> None:
    fecha_hoy = datetime.now().strftime("%Y-%m-%d")

    if not os.path.exists(CSV_ALERTAS):
        msg = (
            f"<b>Auditoría Semanal Kahneman ({fecha_hoy})</b>\n\n"
            "Todavía no existe <code>alertas.csv</code>. "
            "El escáner diario sigue acumulando datos sin alertas registradas."
        )
        print("Todavía no existe 'alertas.csv'.")
        enviar_telegram_html(msg)
        return

    df_alertas = pd.read_csv(CSV_ALERTAS)
    if df_alertas.empty:
        msg = (
            f"<b>Auditoría Semanal Kahneman ({fecha_hoy})</b>\n\n"
            "El archivo <code>alertas.csv</code> aún está vacío."
        )
        print("El archivo 'alertas.csv' está vacío.")
        enviar_telegram_html(msg)
        return

    if "estado" not in df_alertas.columns:
        df_alertas["estado"] = "ALERTA"
    df_alertas["estado"] = df_alertas["estado"].fillna("ALERTA").astype(str)

    fecha_min = str(df_alertas["fecha_dia"].min())
    spy_hist = limpiar_tz(yf.Ticker("SPY").history(start=fecha_min))
    if spy_hist.empty:
        print("No se pudieron descargar datos de SPY.")
        return

    cache_tickers = {}
    registros = []

    print(f"\nEvaluando {len(df_alertas)} alertas registradas desde {fecha_min}...\n")

    for _, fila in df_alertas.iterrows():
        ticker = str(fila["ticker"])
        estado = str(fila["estado"])
        fecha_alerta = pd.to_datetime(fila["fecha_dia"])

        if ticker not in cache_tickers:
            hist = limpiar_tz(yf.Ticker(ticker).history(start=fecha_min))
            cache_tickers[ticker] = hist

        df_tk = cache_tickers[ticker]
        if df_tk.empty:
            continue

        ventana_tk = df_tk[df_tk.index >= fecha_alerta]
        if ventana_tk.empty:
            continue

        ventana_spy = spy_hist["Close"].reindex(ventana_tk.index).ffill()
        precio_entrada = float(ventana_tk["Close"].iloc[0])
        spy_entrada = float(ventana_spy.iloc[0])

        res = {
            "fecha": str(fila["fecha_dia"]),
            "ticker": ticker,
            "estado": estado,
            "score": fila.get("kahneman_score", ""),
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
        msg = (
            f"<b>Auditoría Semanal Kahneman ({fecha_hoy})</b>\n\n"
            f"Hay {len(df_alertas)} alertas registradas, pero aún no han cerrado sesiones posteriores para evaluarlas."
        )
        print("Sin sesiones posteriores suficientes todavía.")
        enviar_telegram_html(msg)
        return

    df_res = pd.DataFrame(registros)
    print(df_res.to_string(index=False))

    df_comprar = df_res[df_res["estado"] == "COMPRAR_IA"]
    df_descartada = df_res[df_res["estado"] == "DESCARTADA_IA"]

    stats_comprar = calcular_estadisticas_grupo(df_comprar)
    stats_descartada = calcular_estadisticas_grupo(df_descartada)
    stats_total = calcular_estadisticas_grupo(df_res)

    # Construcción del informe para Telegram (HTML seguro con guiones bajos)
    lineas_tg = [
        f"<b>Auditoría Semanal Kahneman ({fecha_hoy})</b>",
        f"Periodo analizado: desde {fecha_min}",
        "",
    ]
    lineas_tg.extend(formatear_bloque_html("COMPRAR_IA (Aprobadas por Gemini)", stats_comprar))
    lineas_tg.append("")
    lineas_tg.extend(formatear_bloque_html("DESCARTADA_IA (Frenadas por Gemini)", stats_descartada))
    lineas_tg.append("")
    lineas_tg.extend(formatear_bloque_html("TOTAL ALERTAS", stats_total))

    # Comparativa directa del valor añadido del Juez IA
    comparativas = []
    for h in [10, 20, 5]:
        sc = stats_comprar["horizontes"][h]
        sd = stats_descartada["horizontes"][h]
        if sc and sd:
            ventaja_alpha = sc["alpha_medio"] - sd["alpha_medio"]
            comparativas.append(
                f"  • +{h}d: COMPRAR_IA supera a DESCARTADA_IA en <b>{ventaja_alpha:+.2f}%</b> de Alpha vs SPY"
            )

    if comparativas:
        lineas_tg.append("")
        lineas_tg.append("<b>Valor añadido del Juez Gemini</b>")
        lineas_tg.extend(comparativas)

    # Muestra las 5 alertas más recientes con su estado actual
    ultimas = df_res.tail(5)
    lineas_tg.append("")
    lineas_tg.append("<b>Últimas alertas registradas</b>")
    for _, r in ultimas.iterrows():
        dato_10 = f"10d: {r['ret_10d']:+.1f}%" if pd.notna(r["ret_10d"]) else (
            f"5d: {r['ret_5d']:+.1f}%" if pd.notna(r["ret_5d"]) else "en curso"
        )
        lineas_tg.append(f"  • {r['fecha']} | <b>{r['ticker']}</b> ({r['estado']}) → {dato_10}")

    mensaje_final = "\n".join(lineas_tg)

    print("\n=== INFORME ENVIADO A TELEGRAM ===")
    print(mensaje_final.replace("<b>", "").replace("</b>", "").replace("<code>", "").replace("</code>", ""))
    enviar_telegram_html(mensaje_final)


if __name__ == "__main__":
    evaluar_alertas()
