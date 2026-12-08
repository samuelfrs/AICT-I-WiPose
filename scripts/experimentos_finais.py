"""
Experimentos finais (ML-05): fecham as tarefas (d) e (e) e separam modelo de atributo.

Tudo no teste S2 oficial (8 pessoas novas, 216 gravações), seeds 0, 1 e 2, com
comparação pareada (as mesmas gravações sorteadas para os dois lados) contra
uma referência, por bootstrap de gravações E por bootstrap de pessoas.

1. ``subportadoras`` (tarefa e): RF + Doppler RETREINADO sem grupos de
   subportadoras nos atributos ``base`` (os de Doppler já são médias sobre as
   subportadoras e ficam). Grupos: sem as bordas, só as centrais, cada bloco de
   20 MHz, sem os 25% (antena, subportadora) de menor amplitude média no
   TREINO (desvanecimento) e, como controle, sem 25% sorteados.
   Também a importância (Gini) do RF somada por subportadora.
2. ``fase`` (tarefa d): o efeito da limpeza da fase na classificação. RF sem
   Doppler com: só amplitude; amplitude + fase crua; amplitude + fase
   sanitizada (= ``base``); amplitude + diferença de fase entre antenas
   (produto conjugado, do conjunto ``antenas``).
3. ``modelos``: Doppler também no SVM e numa MLP (scikit-learn), para separar
   o efeito do modelo do efeito dos atributos.
4. ``pessoas``: o ganho do Doppler no RF com bootstrap por pessoa e a
   diferença pessoa a pessoa.

Nenhuma escolha olha o teste: os grupos de subportadoras e as variantes de fase
foram definidos antes de rodar, e o critério de desvanecimento usa só o treino.

Uso:
    .venv/Scripts/python.exe scripts/experimentos_finais.py \
        --cache F:/mmfi_cache/cache --cache-atributos F:/mmfi_cache/cache_atributos

Saída: artifacts/resultados/experimentos_finais.json (gravado a cada etapa).
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from src.atributos import janelas_de_sequencia, montar_conjunto  # noqa: E402
from src.avaliacao import agregar_por_sequencia, avaliar  # noqa: E402
from src.mmfi import N_ANTENAS, N_SUBPORTADORAS, PROTOCOLO_3, carregar_csi_sequencia  # noqa: E402
from src.protocolos import dividir_s2  # noqa: E402
from selecionar_atributos import bootstrap_pareado  # noqa: E402
from treinar_baseline import criar_modelo  # noqa: E402

SEEDS = (0, 1, 2)
JANELA = 30
BLOCO = N_ANTENAS * N_SUBPORTADORAS            # 342 colunas por estatística do base
FRONTEIRA = 57                                  # 1º bloco de 20 MHz: subportadoras 0..56

ROTULO_FRACAS = "sem os 25% mais fracos (menor amplitude média no treino)"
ROTULO_CONTROLE = "sem 25% sorteados (controle, 5 sorteios)"
N_SORTEIOS = 5

GRUPOS_SUBPORTADORAS = {
    "sem as bordas (96 centrais)": np.arange(9, 105),
    "só as 57 centrais": np.arange(29, 86),
    "só o 1º bloco de 20 MHz": np.arange(0, FRONTEIRA),
    "só o 2º bloco de 20 MHz": np.arange(FRONTEIRA, N_SUBPORTADORAS),
}


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------

def colunas_base(pares_mantidos: np.ndarray) -> np.ndarray:
    """Colunas do ``base`` (4 blocos de 342 = antena × subportadora) a manter.

    ``pares_mantidos``: máscara booleana (3, 114).
    """
    plano = np.flatnonzero(pares_mantidos.reshape(-1))
    return np.concatenate([b * BLOCO + plano for b in range(4)])


def fase_crua_por_janela(sequencias, raiz, destino: Path) -> np.ndarray:
    """Média e desvio da fase CRUA (enrolada) por antena × subportadora, por janela.

    ``(n_seq, 9, 684)``, na ordem de ``sequencias``; gravado em ``destino``.
    """
    if destino.is_file():
        dados = np.load(destino)
        if dados.shape[0] == len(sequencias):
            return dados
    intervalos = janelas_de_sequencia(297, JANELA, JANELA)
    saida = np.empty((len(sequencias), len(intervalos), 2 * BLOCO), dtype=np.float32)
    t0 = time.time()
    for i, (sujeito, acao) in enumerate(sequencias):
        _, fase = carregar_csi_sequencia(sujeito, acao, raiz)
        blocos = np.stack([fase[a:b] for a, b in intervalos]).astype(np.float64)
        saida[i, :, :BLOCO] = blocos.mean(axis=(1, 4)).reshape(len(intervalos), -1)
        saida[i, :, BLOCO:] = blocos.std(axis=(1, 4)).reshape(len(intervalos), -1)
        if (i + 1) % 100 == 0:
            print(f"    fase crua: {i + 1}/{len(sequencias)} ({time.time() - t0:.0f} s)", flush=True)
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.save(destino, saida)
    return saida


# ---------------------------------------------------------------------------
# Treino e medidas
# ---------------------------------------------------------------------------

def criar(nome: str, seed: int):
    if nome in ("rf", "svm"):
        return criar_modelo(nome, seed)[0]
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(512, 256), alpha=1e-3, batch_size=128, learning_rate_init=1e-3,
        max_iter=200, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
        random_state=seed))


def rodar(nome_modelo, X_tr, y_tr, X_te, y_te, g_te, seed, n_classes=27):
    t0 = time.time()
    modelo = criar(nome_modelo, seed)
    modelo.fit(X_tr, y_tr)
    proba = np.zeros((len(X_te), n_classes))
    proba[:, modelo.classes_] = modelo.predict_proba(X_te)
    m = avaliar(proba, y_te, g_te, n_classes, seed=seed)
    y_seq, pred_seq, _ = agregar_por_sequencia(proba, y_te, g_te)
    final = modelo[-1] if hasattr(modelo, "steps") else modelo
    return {
        "seed": seed,
        "por_janela": {k: m["por_janela"][k] for k in ("acuracia", "ic95", "f1_macro")},
        "por_sequencia": {k: m["por_sequencia"][k] for k in ("acuracia", "ic95", "f1_macro")},
        "segundos": round(time.time() - t0, 1),
        "_acertos": {"por_janela": (proba.argmax(1) == y_te).astype(float),
                     "por_sequencia": (pred_seq == y_seq).astype(float)},
        "_importancia": getattr(final, "feature_importances_", None),
    }


def bootstrap_pessoas(a, b, pessoa_de, n=2000, seed=0):
    """Diferença a − b reamostrando PESSOAS (com todas as suas amostras)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pessoas, inv = np.unique(pessoa_de, return_inverse=True)
    sa, sb = np.bincount(inv, weights=a), np.bincount(inv, weights=b)
    cont = np.bincount(inv).astype(float)
    sorteio = np.random.default_rng(seed).integers(0, len(pessoas), size=(n, len(pessoas)))
    dif = (sa[sorteio].sum(1) - sb[sorteio].sum(1)) / cont[sorteio].sum(1)
    lo, hi = np.quantile(dif, [0.025, 0.975])
    return {"diferenca": float((a.sum() - b.sum()) / len(a)), "ic95": [float(lo), float(hi)],
            "fracao_menor_igual_zero": float(np.mean(dif <= 0)),
            "por_pessoa": {str(p): float((sa[i] - sb[i]) / cont[i]) for i, p in enumerate(pessoas)}}


def testes_exatos(no) -> None:
    """Acrescenta, a todo bloco ``pessoas`` do resultado, testes exatos sobre as 8 diferenças por pessoa.

    Com só 8 pessoas o IC percentil do bootstrap tende a sair estreito; o teste do sinal e o de
    Wilcoxon (pareado, exato, bilateral) não dependem de reamostragem.
    """
    from scipy.stats import binomtest, wilcoxon
    if isinstance(no, dict):
        if "por_pessoa" in no and "diferenca" in no:
            d = np.array(list(no["por_pessoa"].values()))
            nz = d[d != 0]
            no["pessoas_que_ganham"] = int((d > 0).sum())
            no["n_pessoas"] = int(len(d))
            no["p_sinal"] = float(binomtest(int((nz > 0).sum()), len(nz)).pvalue) if len(nz) else 1.0
            no["p_wilcoxon"] = float(wilcoxon(nz, method="exact").pvalue) if len(nz) > 1 else 1.0
        for v in no.values():
            testes_exatos(v)
    elif isinstance(no, list):
        for v in no:
            testes_exatos(v)


def resumo(execucoes):
    r = {}
    for v in ("por_janela", "por_sequencia"):
        vals = [e[v]["acuracia"] for e in execucoes]
        r[v] = {"media": float(np.mean(vals)), "desvio": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "valores": vals}
    return r


def comparar(alvo, ref, g_te, pessoa_janela, pessoa_seq):
    """Pareado alvo − ref na média das seeds: bootstrap de gravações e de pessoas."""
    out = {}
    for v in ("por_janela", "por_sequencia"):
        a = np.mean([e["_acertos"][v] for e in alvo], axis=0)
        b = np.mean([e["_acertos"][v] for e in ref], axis=0)
        grupos = g_te if v == "por_janela" else None
        pessoas = pessoa_janela if v == "por_janela" else pessoa_seq
        out[v] = {"gravacoes": bootstrap_pareado(a, b, grupos, seed=0),
                  "pessoas": bootstrap_pessoas(a, b, pessoas, seed=0)}
    return out


def limpar(execucoes):
    return [{k: v for k, v in e.items() if not k.startswith("_")} for e in execucoes]


# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--cache", default=str(RAIZ / "artifacts" / "cache"))
    p.add_argument("--cache-atributos", default=str(RAIZ / "artifacts" / "cache_atributos"))
    p.add_argument("--raiz", default=None, help="MM-Fi (padrão: MMFI_DATASET)")
    p.add_argument("--saida", default=str(RAIZ / "artifacts" / "resultados" / "experimentos_finais.json"))
    p.add_argument("--etapas", default="subportadoras,subportadoras_sem_doppler,fase,modelos,pessoas")
    args = p.parse_args()
    etapas = args.etapas.split(",")

    from src.cache_csi import abrir_cache
    from src.doppler import abrir_cache_atributos

    inicio = time.time()
    amp, fase, linhas = abrir_cache(args.cache)
    cache_at = abrir_cache_atributos(args.cache_atributos)
    acoes = tuple(sorted(PROTOCOLO_3))
    treino, teste = dividir_s2(acoes)

    blocos = {}
    for nome in ("base", "dop_amp", "dop_cm", "antenas"):
        Xtr, y_tr, g_tr = montar_conjunto(amp, fase, linhas, treino, acoes, JANELA, atributos=(nome,),
                                          cache_atributos=cache_at)
        Xte, y_te, g_te = montar_conjunto(amp, fase, linhas, teste, acoes, JANELA, atributos=(nome,),
                                          cache_atributos=cache_at)
        blocos[nome] = (Xtr, Xte)
    pessoa_janela = np.array([teste[g][0] for g in g_te])
    pessoa_seq = np.array([teste[g][0] for g in np.unique(g_te)])
    print(f"--> Dados: treino {blocos['base'][0].shape}, teste {blocos['base'][1].shape}", flush=True)

    def X(*partes):
        return (np.concatenate([q[0] for q in partes], 1), np.concatenate([q[1] for q in partes], 1))

    dop = X(blocos["dop_amp"], blocos["dop_cm"])
    saida = Path(args.saida)
    resultado = json.loads(saida.read_text(encoding="utf-8")) if saida.is_file() else {}
    resultado.update({"teste": "S2 oficial, 8 pessoas, 216 gravações, 27 ações", "seeds": list(SEEDS),
                      "ambiente": {"python": platform.python_version()}})

    def gravar():
        saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")

    def serie(rotulo, modelo, Xtr, Xte):
        execs = [rodar(modelo, Xtr, y_tr, Xte, y_te, g_te, s) for s in SEEDS]
        r = resumo(execs)
        print(f"    {rotulo:<48} d={Xtr.shape[1]:5d}  janela {100 * r['por_janela']['media']:5.1f}%  "
              f"gravação {100 * r['por_sequencia']['media']:5.1f}%  ({sum(e['segundos'] for e in execs):.0f} s)",
              flush=True)
        return execs

    cache_series = {}

    # ---- 1. subportadoras ----------------------------------------------------
    if "subportadoras" in etapas or "pessoas" in etapas:
        print("--> RF + Doppler completo", flush=True)
        completo = serie("completo (114 subportadoras)", "rf", *X(blocos["base"], dop))
        cache_series["rf_dop"] = completo
    if "subportadoras" in etapas or "subportadoras_sem_doppler" in etapas or "fase" in etapas             or "pessoas" in etapas or "modelos" in etapas:
        print("--> RF base (amplitude + fase sanitizada)", flush=True)
        cache_series["rf_base"] = serie("amplitude + fase sanitizada (base)", "rf", *blocos["base"])
    rf_base = cache_series.get("rf_base")

    amp_media_treino = blocos["base"][0][:, :BLOCO].mean(0).reshape(N_ANTENAS, N_SUBPORTADORAS)
    n_tirar = int(round(0.25 * BLOCO))
    fracas = np.zeros(BLOCO, bool); fracas[np.argsort(amp_media_treino.reshape(-1))[:n_tirar]] = True
    mascaras = {}
    for rotulo, subs in GRUPOS_SUBPORTADORAS.items():
        m = np.zeros((N_ANTENAS, N_SUBPORTADORAS), bool); m[:, subs] = True
        mascaras[rotulo] = [m]
    mascaras[ROTULO_FRACAS] = [~fracas.reshape(N_ANTENAS, -1)]
    sorteios = []
    for k in range(N_SORTEIOS):
        sorteadas = np.zeros(BLOCO, bool)
        sorteadas[np.random.default_rng(12345 + k).choice(BLOCO, n_tirar, replace=False)] = True
        sorteios.append(~sorteadas.reshape(N_ANTENAS, -1))
    mascaras[ROTULO_CONTROLE] = sorteios

    def ablacao(com_doppler: bool, referencia):
        variantes = []
        for rotulo, lista in mascaras.items():
            execs, por_sorteio = [], []
            for m in lista:
                cols = colunas_base(m)
                base_r = (blocos["base"][0][:, cols], blocos["base"][1][:, cols])
                ex = serie(rotulo, "rf", *(X(base_r, dop) if com_doppler else base_r))
                execs += ex
                if len(lista) > 1:
                    por_sorteio.append(comparar(ex, referencia, g_te, pessoa_janela, pessoa_seq))
            v = {"variante": rotulo, "pares_antena_subportadora": int(lista[0].sum()),
                 "resumo": resumo(execs), "execucoes": limpar(execs),
                 "contra_completo": comparar(execs, referencia, g_te, pessoa_janela, pessoa_seq)}
            if por_sorteio:
                v["sorteios"] = [{v_: c[v_]["pessoas"]["diferenca"] for v_ in c} for c in por_sorteio]
            variantes.append(v)
        return variantes

    if "subportadoras" in etapas:
        print("--> 1. Ablação de subportadoras (com retreino), RF + Doppler", flush=True)
        variantes = ablacao(True, completo)
        imp = np.mean([e["_importancia"] for e in completo], axis=0)[:4 * BLOCO]
        imp_sub = imp.reshape(4, N_ANTENAS, N_SUBPORTADORAS).sum(axis=(0, 1))
        retirados = np.argwhere(fracas.reshape(N_ANTENAS, -1))
        resultado["subportadoras"] = {
            "o_que_e": "RF + Doppler retreinado sem grupos de subportadoras nos atributos base (o Doppler, "
                       "média sobre as 114, fica); pareado contra o completo (média das seeds)",
            "completo": {"resumo": resumo(completo), "execucoes": limpar(completo)},
            "variantes": variantes,
            "importancia_base_por_subportadora": imp_sub.tolist(),
            "importancia_total_base": float(imp.sum()),
            "amplitude_media_treino_db": amp_media_treino.tolist(),
            "mais_fracos": {"criterio": "25% dos pares (antena, subportadora) com menor amplitude média nas "
                                        "janelas de TREINO (todas as salas juntas: reflete sobretudo o ganho "
                                        "do hardware, não desvanecimento de uma sala)", "n_pares": n_tirar,
                            "por_antena": np.bincount(retirados[:, 0], minlength=N_ANTENAS).tolist()},
            "controle": f"{N_SORTEIOS} sorteios de 25% (seeds 12345..{12345 + N_SORTEIOS - 1}), 3 seeds do RF cada",
        }
        gravar()
    if "subportadoras_sem_doppler" in etapas:
        print("--> 1b. Ablação de subportadoras (com retreino), RF SEM Doppler", flush=True)
        resultado["subportadoras_sem_doppler"] = {
            "o_que_e": "Mesma ablação, RF só com os atributos base (sem Doppler); pareado contra o RF base",
            "completo": {"resumo": resumo(rf_base), "execucoes": limpar(rf_base)},
            "variantes": ablacao(False, rf_base),
        }
        gravar()

    # ---- 2. fase ----------------------------------------------------------------
    if "fase" in etapas:
        print("--> 2. Efeito da limpeza da fase", flush=True)
        todas = list(treino) + list(teste)
        crua = fase_crua_por_janela(todas, args.raiz, Path(args.cache_atributos) / "fase_crua_j30.npy")
        idx = {seq: i for i, seq in enumerate(todas)}
        crua_tr = crua[[idx[s] for s in treino]].reshape(-1, 2 * BLOCO)
        crua_te = crua[[idx[s] for s in teste]].reshape(-1, 2 * BLOCO)
        so_amp = (blocos["base"][0][:, :2 * BLOCO], blocos["base"][1][:, :2 * BLOCO])
        colunas_dif = np.concatenate([par * 570 + np.arange(2 * 114, 5 * 114) for par in range(3)])
        dif = (blocos["antenas"][0][:, colunas_dif], blocos["antenas"][1][:, colunas_dif])
        variantes = []
        for rotulo, (Xtr, Xte) in {
            "só amplitude": so_amp,
            "amplitude + fase crua": X(so_amp, (crua_tr, crua_te)),
            "amplitude + diferença de fase entre antenas (produto conjugado)": X(so_amp, dif),
        }.items():
            execs = serie(rotulo, "rf", Xtr, Xte)
            variantes.append({"variante": rotulo, "n_atributos": int(Xtr.shape[1]), "resumo": resumo(execs),
                              "execucoes": limpar(execs),
                              "contra_sanitizada": comparar(rf_base, execs, g_te, pessoa_janela, pessoa_seq)})
        resultado["fase"] = {
            "o_que_e": "RF sem Doppler; 'contra_sanitizada' = (amplitude + fase sanitizada) − variante",
            "sanitizada": {"resumo": resumo(rf_base), "execucoes": limpar(rf_base)},
            "variantes": variantes,
        }
        gravar()

    # ---- 3. modelos ---------------------------------------------------------------
    if "modelos" in etapas:
        print("--> 3. Doppler em outros modelos", flush=True)
        linhas_m = []
        for nome, rot in (("svm", "SVM (RBF)"), ("mlp", "MLP (scikit-learn, 512-256)")):
            sem = serie(f"{rot} base", nome, *blocos["base"])
            com = serie(f"{rot} base + Doppler", nome, *X(blocos["base"], dop))
            linhas_m.append({"modelo": rot, "base": {"resumo": resumo(sem), "execucoes": limpar(sem)},
                             "base_doppler": {"resumo": resumo(com), "execucoes": limpar(com)},
                             "ganho_doppler": comparar(com, sem, g_te, pessoa_janela, pessoa_seq)})
            resultado["modelos"] = linhas_m
            gravar()

    # ---- 4. pessoas -----------------------------------------------------------------
    if "pessoas" in etapas:
        print("--> 4. Ganho do Doppler no RF com bootstrap por pessoa", flush=True)
        resultado["pessoas"] = {
            "o_que_e": "(RF base + Doppler) − (RF base), média das seeds 0-2; IC por gravações e por pessoas",
            "rf_base": resumo(cache_series["rf_base"]), "rf_doppler": resumo(cache_series["rf_dop"]),
            "ganho": comparar(cache_series["rf_dop"], cache_series["rf_base"], g_te, pessoa_janela, pessoa_seq),
        }
        gravar()

    testes_exatos(resultado)
    resultado["minutos"] = round((time.time() - inicio) / 60, 1)
    gravar()
    print(f"--> Pronto em {resultado['minutos']} min: {saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
