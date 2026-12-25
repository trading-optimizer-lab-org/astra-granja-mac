"""Junta los trozos JSON de la granja de Mac y calcula el resumen final."""
import glob, json, sys

CORTES = [0, 32, 64, 128, 192, 256, 384]
UMBRALES = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]


def aplica(f, th, tope):
    g = 0
    for T in CORTES:
        if T > tope:
            break
        if f["fichas"] <= T or str(T) not in f.get("cortes", {}):
            return f["ok"], f["fichas"] + g
        s = f["cortes"][str(T)]
        if s["p"] >= th:
            return s["ok"], T + 4 + g
        if th <= 1.0:
            g += 2
    if f["fichas"] <= tope or str(tope) not in f.get("cortes", {}):
        return f["ok"], f["fichas"] + g
    return f["cortes"][str(tope)]["ok"], tope + 4 + g


def main():
    carpeta = sys.argv[1] if len(sys.argv) > 1 else "trozos"
    salida = sys.argv[2] if len(sys.argv) > 2 else "resultado_final.json"
    archivos = sorted(glob.glob(f"{carpeta}/**/trozo_*.json", recursive=True))
    assert archivos, f"No se encontraron trozos en {carpeta}"

    filas = []
    meta = {}
    tiempos = []
    for p in archivos:
        d = json.load(open(p))
        meta = {k: d[k] for k in ("repo", "base", "modo", "esfuerzo") if k in d}
        tiempos.append(d.get("segundos", 0))
        filas.extend(d["filas"])
    filas.sort(key=lambda r: r["n"])

    n = len(filas)
    ac = 100 * sum(r["ok"] for r in filas) / n
    fi = sum(r["fichas"] for r in filas) / n
    forz = 100 * sum(1 for r in filas if r.get("forzada")) / n

    resumen = dict(meta, n=n, acierto_pct=round(ac, 2), fichas_media=round(fi, 1),
                   forzada_pct=round(forz, 1), trozos=len(archivos),
                   segundos_max_mac=round(max(tiempos), 1), filas=filas)

    lineas = [
        f"## Resultado granja Mac ({meta.get('base', '')})",
        f"- **Modo:** {meta.get('modo')} (esfuerzo {meta.get('esfuerzo')})",
        f"- **Preguntas:** {n} ({len(archivos)} Macs en paralelo, máx. {max(tiempos):.0f} s)",
        f"- **Acierto:** **{ac:.1f} %** | **Fichas medias:** {fi:.1f} | **Letra forzada:** {forz:.0f} %",
    ]

    if meta.get("modo") == "dificultad" and n >= 20:
        a, b = filas[0::2], filas[1::2]
        reglas = [(th, tp) for th in UMBRALES for tp in CORTES]
        def mide(sub, r):
            rs = [aplica(f, *r) for f in sub]
            return 100 * sum(x for x, _ in rs) / len(rs), sum(y for _, y in rs) / len(rs)
        lineas.append("\n### Parada por dificultad (validación cruzada fuera de ajuste)")
        for tope_m in (50, 120, 180, 300):
            acs, fis = [], []
            for el, pr in ((a, b), (b, a)):
                val = [r for r in reglas if mide(el, r)[1] <= tope_m]
                if not val:
                    break
                best = max(val, key=lambda r: mide(el, r)[0])
                aa, ff = mide(pr, best)
                acs.append(aa); fis.append(ff)
            if len(acs) == 2:
                lineas.append(f"- Media ≤ {tope_m} fichas: **{sum(acs)/2:.1f} %** ({sum(fis)/2:.0f} fichas)")

    json.dump(resumen, open(salida, "w"))
    txt = "\n".join(lineas)
    print(txt)
    if "GITHUB_STEP_SUMMARY" in __import__("os").environ:
        open(__import__("os").environ["GITHUB_STEP_SUMMARY"], "a").write(txt + "\n")


if __name__ == "__main__":
    main()
