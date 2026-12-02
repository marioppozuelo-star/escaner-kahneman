import os
from datetime import datetime

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
CSV_SALIDAS = "salidas_notificadas.csv"

REGLAS_SALIDA = [
    {
        "tag": "BOT1_PANICO",
        "nombre": "Bot 1 (Pánico)",
        "csv": "alertas.csv",
        "tp_pct": 8.0,
        "sl_pct": -5.0,
        "max_sesiones": 10,
    },
    {
        "tag": "BOT2_IMPULSO",
        "nombre": "Bot 2 (Impulso)",
        "csv": "alertas_impulso.csv",
        "tp_pct": 6.0,
        "sl_pct": -4.0,
        "max_sesiones": 5,
    },
]


def enviar_telegram_html(texto: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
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


def cargar_ids_notificados() -> set[str]:
    if not os.path.exists(CSV_SALIDAS):
        return set()
    df = pd.read_csv(CSV_SALIDAS)
    if df.empty or "id_alerta" not in df.columns:
        return set()
    return set(df["id_alerta"].astype(str).tolist())


def guardar_salida(registro: dict) -> None:
    df_nuevo = pd.DataFrame([registro])
    if os.path.exists(CSV_SALIDAS):
        df_actual = pd.read_csv(CSV_SALIDAS)
        df_final = pd.concat([df_actual, df_nuevo], ignore_index=True)
    else:
        df_final = df_nuevo
    df_final.to_csv(CSV_SALIDAS, index=False)


def vigilar_salidas() -> None:
    hoy_str = datetime.now().strftime("%Y-%m-%d")
    ya_notificados = cargar_ids_notificados()
    cache_precios: dict[str, pd.DataFrame] = {}

    cierres_hoy = []
    abiertas = []

    for cfg in REGLAS_SALIDA:
        csv_path = cfg["csv"]
        if not os.path.exists(csv_path):
            continue

        df_alertas = pd.read_csv(csv_path)
        if df_alertas.empty or "estado" not in df_alertas.columns:
            continue

        compras = df_alertas[df_alertas["estado"] == "COMPRAR_IA"]
        for _, fila in compras.iterrows():
            ticker = str(fila["ticker"])
            fecha_entrada = str(fila["fecha_dia"])
            precio_entrada = float(fila["precio"])
            id_alerta = f"{cfg['tag']}|{fecha_entrada}|{ticker}"

            if id_alerta in ya_notificados:
                continue

            if ticker not in cache_precios:
                df_hist = yf.Ticker(ticker).history(period="3mo")
                if not df_hist.empty and getattr(df_hist.index, "tz", None) is not None:
                    df_hist.index = df_hist.index.tz_localize(None)
                cache_precios[ticker] = df_hist

            df_tk = cache_precios[ticker]
            if df_tk.empty:
                continue

            df_post = df_tk[df_tk.index.strftime("%Y-%m-%d") > fecha_entrada]
            sesiones = len(df_post)
            if sesiones == 0:
                abiertas.append(
                    f"• <b>{ticker}</b> ({cfg['nombre']}): recién abierta hoy a ${precio_entrada:.2f}"
                )
                continue

            precio_actual = float(df_post["Close"].iloc[-1])
            ret_pct = ((precio_actual / precio_entrada) - 1) * 100

            motivo = None
            if ret_pct >= cfg["tp_pct"]:
                motivo = f"OBJETIVO ALCANZADO (+{cfg['tp_pct']:.0f}%)"
            elif ret_pct <= cfg["sl_pct"]:
                motivo = f"STOP-LOSS ACTIVADO ({cfg['sl_pct']:.0f}%)"
            elif sesiones >= cfg["max_sesiones"]:
                motivo = f"LÍMITE DE TIEMPO ({sesiones} sesiones)"

            if motivo:
                registro = {
                    "id_alerta": id_alerta,
                    "fecha_salida": hoy_str,
                    "bot": cfg["nombre"],
                    "ticker": ticker,
                    "fecha_entrada": fecha_entrada,
                    "precio_entrada": round(precio_entrada, 2),
                    "precio_salida": round(precio_actual, 2),
                    "retorno_pct": round(ret_pct, 2),
                    "sesiones": sesiones,
                    "motivo": motivo,
                }
                guardar_salida(registro)
                cierres_hoy.append(
                    f"• <b>VENDER {ticker}</b> ({cfg['nombre']})\n"
                    f"  Motivo: <b>{motivo}</b>\n"
                    f"  Entrada: ${precio_entrada:.2f} ({fecha_entrada}) → Actual: ${precio_actual:.2f} "
                    f"(<b>{ret_pct:+.2f}%</b> en {sesiones}d)"
                )
            else:
                abiertas.append(
                    f"• <b>{ticker}</b> ({cfg['nombre']}): <b>{ret_pct:+.2f}%</b> "
                    f"(día {sesiones}/{cfg['max_sesiones']} | TP +{cfg['tp_pct']:.0f}% / SL {cfg['sl_pct']:.0f}%)"
                )

    if cierres_hoy:
        lineas = [f"<b>AVISO DE VENTA — {hoy_str}</b>", ""]
        lineas.extend(cierres_hoy)
        if abiertas:
            lineas.append("\n<b>Posiciones aún abiertas:</b>")
            lineas.extend(abiertas)
        enviar_telegram_html("\n".join(lineas))
        print("\n".join(lineas))
    elif abiertas:
        print("Posiciones abiertas en seguimiento (sin cierres hoy):")
        for a in abiertas:
            print(a)
    else:
        print("Sin operaciones COMPRAR_IA abiertas actualmente.")


if __name__ == "__main__":
    vigilar_salidas()
