import os
from datetime import datetime

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

ESTRATEGIAS = [
    {
        "nombre": "BOT 1: Pánico / Reversión",
        "csv": "alertas.csv",
        "horizontes": [5, 10, 20],
    },
    {
        "nombre": "BOT 2: Impulso Rápido",
        "csv": "alertas_impulso.csv",
        "horizontes": [1, 3, 5],
    },
]


def enviar_telegram_html(texto: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Aviso] Sin credenciales de Telegram; solo salida en consola.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": texto[:4000], "parse_mode": "HTML"},
            timeout=15,
        )
        if not resp.ok:
            print(f"[Aviso] Telegram error ({resp.status_code}): {resp.text}")
    except Exception as e:
        print(f"[Aviso] Error enviando a Telegram: {e}")


def limpiar_tz(df: pd.DataFrame) -> pd.DataFrame:
    if not df.empty and getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df


def calcular_estadisticas_grupo(df_grupo: pd.DataFrame, horizontes: list[int]) -> dict:
    stats = {"total": len(df_grupo), "horizontes": {}}
    for h in horizontes:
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


def formatear_grupo(etiqueta: str, stats: dict, horizontes: list[int]) -> list[str]:
    lineas = [f"<b>{etiqueta}</b> (n={stats['total']})"]
    if stats["total"] == 0:
        lineas.append("  • Sin registros todavía.")
        return lineas

    for h in horizontes:
        d = stats["horizontes"][h]
        if not d:
            lineas.append(f"  • +{h}d: esperando cierre de sesiones")
        else:
            lineas.append(
                f"  • +{h}d (n={d['n']}): Ret <b>{d['ret_medio']:+.2f}%</b> | "
                f"Alpha <b>{d['alpha_medio']:+.2f}%</b> | Acierto {d['acierto_pct']:.0f}%"
            )
    return lineas


def evaluar_estrategia(cfg: dict) -> list[str]:
    nombre = cfg["nombre"]
    csv_path = cfg["csv"]
    horizontes = cfg["horizontes"]

    bloque = [f"━━━ <b>{nombre}</b> ━━━"]

    if not os.path.exists(csv_path):
        bloque.append(f"Todavía sin alertas (<code>{csv_path}</code> no creado aún).")
        return bloque

    df_alertas = pd.read_csv(csv_path)
    if df_alertas.empty:
        bloque.append("Archivo de alertas vacío todavía.")
        return bloque

    if "estado" not in df_alertas.columns:
        df_alertas["estado"] = "ALERTA"
    df_alertas["estado"] = df_alertas["estado"].fillna("ALERTA").astype(str)

    fecha_min = str(df_alertas["fecha_dia"].min())
    spy_hist = limpiar_tz(yf.Ticker("SPY").history(start=fecha_min))
    if spy_hist.empty:
        bloque.append("Error descargando datos de SPY.")
        return bloque

    cache_tickers = {}
    registros = []

    for _, fila in df_alertas.iterrows():
        ticker = str(fila["ticker"])
        estado = str(fila["estado"])
        fecha_alerta = pd.to_datetime(fila["fecha_dia"])

        if ticker not in cache_tickers:
            cache_tickers[ticker] = limpiar_tz(yf.Ticker(ticker).history(start=fecha_min))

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
            "entrada": round(precio_entrada, 2),
        }

        for h in horizontes:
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
        bloque.append(f"Hay {len(df_alertas)} alertas, pero aún no han cerrado sesiones posteriores.")
        return bloque

    df_res = pd.DataFrame(registros)
    print(f"\n=== {nombre} ===")
    print(df_res.to_string(index=False))

    st_comprar = calcular_estadisticas_grupo(df_res[df_res["estado"] == "COMPRAR_IA"], horizontes)
    st_descartada = calcular_estadisticas_grupo(df_res[df_res["estado"] == "DESCARTADA_IA"], horizontes)
    st_total = calcular_estadisticas_grupo(df_res, horizontes)

    bloque.extend(formatear_grupo("COMPRAR_IA", st_comprar, horizontes))
    bloque.extend(formatear_grupo("DESCARTADA_IA", st_descartada, horizontes))
    bloque.extend(formatear_grupo("TOTAL", st_total, horizontes))

    # Valor añadido del Juez Gemini en el horizonte principal (el intermedio)
    h_ref = horizontes[1]
    sc = st_comprar["horizontes"][h_ref]
    sd = st_descartada["horizontes"][h_ref]
    if sc and sd:
        diff_alpha = sc["alpha_medio"] - sd["alpha_medio"]
        bloque.append(f"<b>Filtro Gemini (+{h_ref}d):</b> {diff_alpha:+.2f}% Alpha vs descartadas")

    # Últimas 3 alertas del bot
    bloque.append("<b>Recientes:</b>")
    for _, r in df_res.tail(3).iterrows():
        h_last = horizontes[-1]
        h_first = horizontes[0]
        if pd.notna(r[f"ret_{h_last}d"]):
            estado_ret = f"+{h_last}d: {r[f'ret_{h_last}d']:+.1f}%"
        elif pd.notna(r[f"ret_{h_first}d"]):
            estado_ret = f"+{h_first}d: {r[f'ret_{h_first}d']:+.1f}%"
        else:
            estado_ret = "en curso"
        bloque.append(f"  • {r['fecha']} | <b>{r['ticker']}</b> ({r['estado']}) → {estado_ret}")

    return bloque


def main() -> None:
    fecha_hoy = datetime.now().strftime("%Y-%m-%d")
    lineas = [f"<b>Auditoría Semanal — 2 Bots ({fecha_hoy})</b>", ""]

    for cfg in ESTRATEGIAS:
        lineas.extend(evaluar_estrategia(cfg))
        lineas.append("")

    mensaje = "\n".join(lineas).strip()
    print("\n=== RESUMEN PARA TELEGRAM ===")
    print(mensaje.replace("<b>", "").replace("</b>", "").replace("<code>", "").replace("</code>", ""))
    enviar_telegram_html(mensaje)


if __name__ == "__main__":
    main()
