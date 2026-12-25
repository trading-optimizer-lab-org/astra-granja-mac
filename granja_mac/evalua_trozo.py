"""Evalua un trozo (i de N) de MMLU-Pro en un Mac de GitHub Actions con Metal (llama.cpp).

Regla de seguridad: NUNCA toca el tramo reservado [6000:6400] ni el examen sellado.
Uso:
  python evalua_trozo.py --repo unsloth/Inkling-2-Mini-GGUF --patron UD-Q4_K_M \
      --modo corto --n 200 --trozo 0 --de 20 --salida trozo_0.json
"""
import argparse, json, math, os, random, re, subprocess, sys, time, urllib.request

L = "ABCDEFGHIJ"
URL = "http://127.0.0.1:8093"
CORTES = [32, 64, 128, 192, 256, 384]


def post(ruta, cuerpo):
    r = urllib.request.Request(URL + ruta, json.dumps(cuerpo).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


def sonda(texto):
    r = post("/completion", {"prompt": texto, "n_predict": 1, "temperature": 0, "n_probs": 60, "cache_prompt": False})
    x = r["completion_probabilities"][0]
    scores = {}
    for c in x.get("top_logprobs") or x.get("probs") or []:
        t = (c.get("token") or c.get("tok_str") or "").strip()
        if len(t) == 1 and t in L and t not in scores:
            scores[t] = math.exp(c["logprob"]) if "logprob" in c else float(c.get("prob", 0.0))
    if not scores:
        return -1, 0.0
    tot = sum(scores.values()) or 1.0
    best = max(scores, key=scores.get)
    return L.index(best), scores[best] / tot


def instala_llama(carpeta, libera):
    os.makedirs(carpeta, exist_ok=True)
    if sys.platform == "darwin":
        arch = f"llama-{libera}-bin-macos-arm64.tar.gz"
    else:
        arch = f"llama-{libera}-bin-ubuntu-x64.tar.gz"
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{libera}/{arch}"
    tgz = os.path.join(carpeta, "llama.tar.gz")
    subprocess.run(["curl", "-sfL", "-o", tgz, url], check=True)
    subprocess.run(["tar", "xzf", tgz, "-C", carpeta], check=True)
    srv, casas = None, set()
    for raiz, _, fs in os.walk(carpeta):
        if "llama-server" in fs:
            srv = os.path.join(raiz, "llama-server")
        if any(".so" in f or ".dylib" in f for f in fs):
            casas.add(raiz)
    if not srv:
        raise RuntimeError("No se encontro llama-server tras descomprimir")
    return srv, ":".join(sorted(casas))


def baja_gguf(repo, patron):
    from huggingface_hub import hf_hub_download, list_repo_files
    fs = sorted(
        x for x in list_repo_files(repo)
        if x.endswith(".gguf") and re.search(patron, x, re.I)
        and "mmproj" not in x.lower() and "dspark" not in x.lower()
    )
    if not fs:
        raise RuntimeError(f"No hay GGUF en {repo} que cumpla {patron}")
    base = re.sub(r"-\d{5}-of-\d{5}\.gguf$|\.gguf$", "", fs[0])
    rutas = [hf_hub_download(repo, x) for x in fs if x.startswith(base)]
    return rutas[0], base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--patron", default="Q4_K_M|UD-Q4_K")
    ap.add_argument("--modo", choices=["directa", "corto", "dificultad"], default="corto")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--trozo", type=int, required=True)
    ap.add_argument("--de", type=int, default=20)
    ap.add_argument("--esfuerzo", type=float, default=0.1)
    ap.add_argument("--max_fichas", type=int, default=200)
    ap.add_argument("--libera", default="b13677")
    ap.add_argument("--salida", required=True)
    args = ap.parse_args()

    assert 1 <= args.n <= 2000, "Seguridad: n fuera de rango permitido (nunca toca [6000:6400])"
    t0 = time.time()

    srv_bin, lib_path = instala_llama("/tmp/llama_bin", args.libera)
    modelo, base = baja_gguf(args.repo, args.patron)
    print(f"Modelo listo: {base} ({time.time()-t0:.0f}s)", flush=True)

    env = dict(os.environ)
    if lib_path:
        env["LD_LIBRARY_PATH"] = lib_path + ":" + env.get("LD_LIBRARY_PATH", "")
    extra = ["-ngl", "99"] if sys.platform == "darwin" else ["-ngl", "0", "-t", str(os.cpu_count() or 4)]
    p = subprocess.Popen(
        [srv_bin, "-m", modelo, "--port", "8093", "--jinja", "-c", "4096", "-np", "1", *extra],
        env=env, stdout=open("/tmp/llama_srv.log", "w"), stderr=subprocess.STDOUT
    )
    try:
        for _ in range(180):
            if p.poll() is not None:
                raise SystemExit("Servidor murio:\n" + open("/tmp/llama_srv.log").read()[-1500:])
            try:
                urllib.request.urlopen(URL + "/health", timeout=3)
                break
            except Exception:
                time.sleep(1)

        from datasets import load_dataset
        d = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        todo = [dict(q=r["question"], o=r["options"], a=r["answer_index"]) for r in d if len(r["options"]) == 10]
        random.Random(7).shuffle(todo)
        test = todo[:args.n]
        indices = list(range(args.trozo, len(test), args.de))

        filas = []
        for idx in indices:
            r = test[idx]
            enun = r["q"] + "\n\n" + "\n".join(f"{L[k]}) {o}" for k, o in enumerate(r["o"]))
            enun += "\n\nEnd with the exact line: ANSWER: <letter>"
            pr = post("/apply-template", {
                "messages": [{"role": "user", "content": enun}],
                "chat_template_kwargs": {"reasoning_effort": args.esfuerzo},
            })["prompt"]

            if args.modo == "directa":
                x, prob = sonda(pr + "<|message_model|><|content_text|>ANSWER:")
                filas.append(dict(n=idx, a=r["a"], x=x, p=prob, ok=x == r["a"], fichas=2, forzada=True))
            else:
                cap = 1200 if args.modo == "dificultad" else args.max_fichas
                g = post("/completion", {"prompt": pr, "n_predict": cap, "temperature": 0, "cache_prompt": False, "special": True})
                txt, nf = g["content"], g["tokens_predicted"]
                m = re.findall(r"ANSWER:\W*([A-J])\b", txt)
                if m:
                    x = L.index(m[-1])
                else:
                    x, _ = sonda(pr + txt + "<|end_message|><|message_model|><|content_text|>ANSWER:")
                    nf += 4
                fila = dict(n=idx, a=r["a"], x=x, ok=x == r["a"], fichas=nf, forzada=not m)
                if args.modo == "dificultad":
                    c0, p0 = sonda(pr + "<|message_model|><|content_text|>ANSWER:")
                    cortes = {"0": dict(x=c0, p=p0, ok=c0 == r["a"])}
                    toks = post("/tokenize", {"content": txt, "add_special": False, "parse_special": True})["tokens"]
                    for T in CORTES:
                        if T >= len(toks):
                            break
                        trozo = post("/detokenize", {"tokens": toks[:T]})["content"]
                        cc, pp = sonda(pr + trozo + "<|end_message|><|message_model|><|content_text|>ANSWER:")
                        cortes[str(T)] = dict(x=cc, p=pp, ok=cc == r["a"])
                    fila["cortes"] = cortes
                filas.append(fila)

        out = dict(
            repo=args.repo, base=base, modo=args.modo, esfuerzo=args.esfuerzo,
            trozo=args.trozo, de=args.de, segundos=round(time.time() - t0, 1), filas=filas
        )
        json.dump(out, open(args.salida, "w"))
        ac = 100 * sum(f["ok"] for f in filas) / max(1, len(filas))
        print(f"FIN trozo {args.trozo}/{args.de}: {len(filas)} preg | {ac:.1f}% | {time.time()-t0:.0f}s", flush=True)
    finally:
        p.kill()


if __name__ == "__main__":
    main()
