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
    df_alertas
