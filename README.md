# Sensoriamento de Poses Humanas Usando Sinais WiFi

Projeto da disciplina **Ações Integradas de Ciência e Tecnologia I (AICT I)**  
**Universidade Federal do Ceará (UFC)** — Departamento de Engenharia de Teleinformática (DETI)

## 🎯 Objetivo

Processar sinais de rádio (CSI de WiFi a 5 GHz no padrão IEEE 802.11n) e inferir movimentos corporais e poses humanas **sem câmeras e sem sensores vestíveis**, a partir exclusivamente da modulação por múltiplos percursos (*multipath fading*) e efeito Doppler causados pelo corpo humano no canal de propagação.

> ### 📌 Dataset Adotado: MM-Fi (NeurIPS 2023)
>
> O projeto migrou do antigo *Wi-Pose* para o **[MM-Fi](https://github.com/ybhbingo/MMFi_dataset)** (NeurIPS 2023) porque o Wi-Pose distribuía apenas amplitude sem fase e poses 2D.
> O MM-Fi entrega **fase do sinal envolvida em $\pm\pi$**, **pose 3D real em metros** (17 articulações no padrão Human3.6M), 114 subportadoras OFDM, 27 ações corporais (14 diárias e 13 de reabilitação), 40 voluntários identificados e 4 ambientes físicos. A fundamentação técnica da troca está documentada em [`docs/analise-mmfi.md`](docs/analise-mmfi.md).

---

## 📋 Status das Tarefas do Enunciado (`tema.pdf`)

| | Tarefa | Situação | Entregável / Código |
|---|---|---|---|
| **a** | Revisão bibliográfica — Wi-Pose (atividades predefinidas) × Winect (free-form) | ✅ Concluída | [`docs/analise-mmfi.md`](docs/analise-mmfi.md) e [`docs/guia-do-projeto.md`](docs/guia-do-projeto.md) |
| **b** | Manipulação das estruturas de dados — carregar o CSI e plotar gráficos | ✅ Concluída | [`src/mmfi.py`](src/mmfi.py), [`scripts/inspecionar_mmfi.py`](scripts/inspecionar_mmfi.py) e versão leve em `dataset/MMFi_leve` |
| **c** | Classificação de movimentos — modelos de ML e Deep Learning | ✅ Concluída | Baseline RF/SVM ([`scripts/treinar_baseline.py`](scripts/treinar_baseline.py)), rede temporal ([`scripts/treinar_rede_temporal.py`](scripts/treinar_rede_temporal.py)) e Rede Neural Multi-Head ([`src/rede_neural.py`](src/rede_neural.py), [`scripts/treinar_rede.py`](scripts/treinar_rede.py)) |
| **d** | Pré-processamento e calibração — filtragem espacial/temporal e offsets de fase | ✅ Concluída | Sanitização de fase por regressão linear em [`src/mmfi.py`](src/mmfi.py), normalização min-max/z-score e remoção de baseline estática em [`baseline_remotion/pipeline_baseline_remotion.py`](baseline_remotion/pipeline_baseline_remotion.py) |
| **e** | Análise crítica — matrizes de confusão e impacto de subportadoras ruidosas | ✅ Concluída | Matrizes de confusão, acerto por ação, CDF por ação ([`resultado_4_cdf_por_acao.png`](artifacts/figuras/resultado_4_cdf_por_acao.png)), ablação OFDM com retreino, experimentos finais ([`scripts/experimentos_finais.py`](scripts/experimentos_finais.py), [`scripts/analise_ablacao_ofdm.py`](scripts/analise_ablacao_ofdm.py)) e espectros Delay × Doppler 100 ms ([`scripts/gerar_delay_doppler_100ms.py`](scripts/gerar_delay_doppler_100ms.py)) |

---

## 🔬 Modelagem Preditiva: Do Baseline Clássico à Rede Neural Multi-Head

O projeto implementou duas abordagens complementares de aprendizado de máquina para resolver a Tarefa (c):

### 1. Baselines Clássicos de Machine Learning (RF e SVM)
* **Arquivos:** [`scripts/treinar_baseline.py`](scripts/treinar_baseline.py), [`src/atributos.py`](src/atributos.py), [`src/avaliacao.py`](src/avaliacao.py).
* **Método:** Corta cada sequência em janelas de 3 s (30 quadros) e extrai **média e desvio padrão** por antena × subportadora, da amplitude e da fase sanitizada (1.368 atributos); treina **Random Forest** ou **SVM**. A divisão treino/teste é sempre por sequência inteira (S2 oficial ou S1 agrupado), sem vazamento.
* **Normalização por sequência (ML-02, experimento):** `--normalizacao nenhuma|media|zscore` e `--diagnostico-sujeito` (mede quanto os atributos identificam a pessoa). Resultado e leitura em [`docs/resumo-do-projeto.md`](docs/resumo-do-projeto.md).
* **Atributos de Doppler e entre antenas (ML-03):** `--atributos base,antenas,dop_amp,dop_cm` (lista separada por vírgula, concatenada nessa ordem; padrão `base`, que reproduz o ML-01/02). Os conjuntos novos ([`src/doppler.py`](src/doppler.py)) ficam num cache próprio em `artifacts/cache_atributos/` (~6 min medidos na primeira vez). [`scripts/selecionar_atributos.py`](scripts/selecionar_atributos.py) (só Random Forest, só S2/P3) escolhe a combinação por **validação** (sujeitos S04, S14, S24, S34 retirados do treino, 3 seeds) e só depois avalia o teste S2 com 5 seeds, com comparação pareada contra o `base`; resultado em `artifacts/resultados/selecao_atributos.json` e no resumo do projeto.
* **Resultados e Métricas:** Salvos em `artifacts/resultados/baseline_*.json` com intervalos de confiança por bootstrap e matrizes de confusão em `artifacts/figuras/confusao_*.png`.

### 2. Rede Neural Convolucional Multi-Head (Deep Learning)
* **Arquivos:** [`src/rede_neural.py`](src/rede_neural.py), [`src/dataset_rede.py`](src/dataset_rede.py), [`scripts/treinar_rede.py`](scripts/treinar_rede.py).
* **Arquitetura `CSISpatialSpectralTemporalNet`:**
  * **Entrada:** Tensor CSI tridimensional `(Batch, C=3, 114 subportadoras, 10 amostras temporais)`.
  * **Backbone Convolucional Residual:** Três blocos com *Batch Normalization*, compressão no domínio espectral ($114 \rightarrow 57 \rightarrow 28 \rightarrow 14$) e temporal ($10 \rightarrow 5$), gerando um vetor latente de 256 características via *Adaptive Average Pooling 2D*.
  * **Cabeça 1 (Classificação — Tarefas c e e):** 27 ações corporais via *Cross-Entropy Loss*.
  * **Cabeça 2 (Pose 3D — Rota B):** Regride coordenadas métricas $(x, y, z)$ das 17 articulações em metros via *MSE Loss*, com prior anatômico inicializado no centro da cena ($Z \approx 3{,}0\text{ m}$).
  * **Função de Perda Conjunta:** $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + 10{,}0 \cdot \mathcal{L}_{\text{pose}}$.

### 3. Rede temporal própria e comparação dos modelos (ML-04)
* **Arquivos:** [`src/rede_temporal.py`](src/rede_temporal.py), [`scripts/treinar_rede_temporal.py`](scripts/treinar_rede_temporal.py), [`scripts/rodar_rede_neural.py`](scripts/rodar_rede_neural.py), [`scripts/comparar_modelos.py`](scripts/comparar_modelos.py).
* **Rede temporal:** janelas de 3 s (30 quadros); cada quadro vira `(60 canais = amplitude e fase × 3 antenas × 10 amostras, 114 subportadoras)`, com a média da própria sequência subtraída e padronização pelo treino. Codificador `Conv1d` por quadro + GRU bidirecional sobre os 30 quadros (~286 mil parâmetros, ~45 s/época em CPU). A época é escolhida na **validação** (S04, S14, S24, S34 retirados do treino) e o teste S2 é avaliado uma vez.
* **Redes neurais v1 e v2:** `rodar_rede_neural.py` roda as duas versões (`main` 98a1f49 e `rede-neural-sml` 68d96a9) **sem alterar o código**, em `git worktree` temporários fora do repositório, 3 execuções cada, e copia os JSON para `artifacts/resultados/rede_neural_v<1|2>_exec<i>.json`.
* **Comparação:** `comparar_modelos.py` junta RF base, RF + Doppler, rede temporal e as duas versões da rede neural (v1 e v2) numa tabela (média ± desvio entre execuções, unidade de cada modelo, como o número é escolhido) em `artifacts/resultados/comparacao_modelos.json`; tabela e leitura no [resumo do projeto](docs/resumo-do-projeto.md).
* **Cuidados na leitura:** o "±" é só a variação entre seeds; os ICs por execução (só nos JSON do RF e da rede temporal) ignoram que as gravações se agrupam por pessoa (8 no teste) e são otimistas; só RF + Doppler × RF base foi comparado de forma pareada (ML-03). A rede temporal treina com 28 pessoas (4 ficam para a validação, sem retreino); os outros modelos, com 32. Ela também subtrai a média da gravação inteira antes de cortar as janelas, então o número "por janela" dela usa contexto do resto da gravação.
* **Rede v1 reexecutada no ML-04:** 6,1% por quadro na última época (melhor época 6,4%), 1 execução. Os 5,74% (pico 6,11%) citados no relatório da v1 são de uma execução anterior; o script não tem seed, então as duas não são reproduzíveis entre si.
* **CDF por ação:** `treinar_baseline.py` e `treinar_rede_temporal.py` gravam, ao lado do JSON, a probabilidade de cada ação em cada janela do teste (`probabilidades_*.npz`, ver `src/avaliacao.salvar_probabilidades`). `gerar_figuras_resultados.py --apenas-cdf` lê as de `artifacts/resultados/probabilidades/` e desenha a CDF da probabilidade dada à ação certa, um painel por ação.

### 4. Experimentos Finais: Doppler por Modelo, Limpeza da Fase e Subportadoras (ML-05)
* **Arquivos:** [`scripts/experimentos_finais.py`](scripts/experimentos_finais.py), [`artifacts/resultados/experimentos_finais.json`](artifacts/resultados/experimentos_finais.json), [`artifacts/figuras/resultado_5_experimentos_finais.png`](artifacts/figuras/resultado_5_experimentos_finais.png).
* **Doppler em múltiplos classificadores (S2, seeds 0–2):** além do Random Forest (`15,5% → 19,0%` por janela; `18,1% → 23,8%` por gravação), os atributos de Doppler elevam o **SVM (RBF)** de `16,4%` para **`19,2%`** por janela (`17,6% → 23,6%` por gravação) e a **MLP (scikit-learn)** de `14,6%` para **`18,0%`** (`16,8% → 21,1%`).
* **Efeito da limpeza da fase (Tarefa d):** no RF sem Doppler (3 seeds, S2), `só amplitude` (`14,7%`), `fase crua` (`14,0%`), `fase sanitizada` (`15,4%`) e `produto conjugado entre antenas` (`14,4%`) ficam próximos dentro da incerteza por pessoa (`17,3%–17,6%` por gravação).
* **Ablação de subportadoras OFDM (Tarefa e):** retreinamento completo com grupos de subportadoras, controle aleatório (5 sorteios) e bootstrap pareado por pessoa.

### 5. Extensão em 100 ms: Análise Delay × Doppler e Baseline Estática 3D
* **Espectros Delay × Doppler em 100 ms:** [`scripts/gerar_delay_doppler_100ms.py`](scripts/gerar_delay_doppler_100ms.py) reconstrói o canal complexo pós-sanitização de fase e aplica IFFT × FFT 2D (`Δτ = 25 ns`, `Δf_D = 10 Hz`) nas quatro ações focais (`A14` mão direita, `A13` mão esquerda, `A12` agachar, `A26` saltar), gerando os mapas individuais e diferenciais em `artifacts/figuras/delay_doppler_100ms_*.png`. Os mapas diferenciais mostram separação física clara entre `A26` e `A12` (`+44,7 × 10³` em `±10 Hz`, `+0,91 dB`), enquanto `A14` e `A13` exibem perfis médios quase simétricos (`+0,20 dB`), explicando as confusões contralaterais.
* **Remoção de baseline estática via pose 3D e classificação em 100 ms:** [`baseline_remotion/pipeline_baseline_remotion.py`](baseline_remotion/pipeline_baseline_remotion.py) seleciona **250 quadros em pé** com menor deslocamento máximo 3D das juntas ativas (`0,88 mm` a `7,45 mm`; mediana `6,10 mm`) exclusivamente nos sujeitos de treino/validação do protocolo S2, calcula a referência estática média ([`baseline_remotion/baseline_estatica.npz`](baseline_remotion/baseline_estatica.npz)) e a subtrai das janelas de 100 ms das 4 classes antes de avaliar 4 modelos no teste S2 (9.504 janelas, acaso `25,0%`): **RNN Bi-GRU (`36,21%`)**, **MLP (`34,96%`)**, **Random Forest (`34,95%`)** e **CNN 2D (`34,59%`)**, com resultados e matrizes em [`baseline_remotion/`](baseline_remotion).

---

## 📈 Resultados em gráficos (teste com pessoas novas, S2)

| Comparação dos modelos | Acerto por ação do melhor modelo |
|:---:|:---:|
| ![Comparação](artifacts/figuras/resultado_1_comparacao_modelos.png) | ![Acerto por ação](artifacts/figuras/resultado_3_acerto_por_acao.png) |
| *SVM + Doppler 19,2% / 23,6% e RF + Doppler 19,0% / 23,8% (chute: 3,7%)* | *Ações de corpo inteiro (afundo, agachamento, salto) são as mais fáceis* |

**CDF por ação** — quanta probabilidade cada modelo dá à ação certa, um painel por ação (leitura no [resumo do projeto](docs/resumo-do-projeto.md)):

![CDF por ação](artifacts/figuras/resultado_4_cdf_por_acao.png)

| O sinal identifica a pessoa | Limpeza da fase (tarefa d) | Doppler: o "ritmo" do movimento |
|:---:|:---:|:---:|
| ![Assinatura](artifacts/figuras/resultado_2_assinatura_pessoa.png) | ![Fase](artifacts/figuras/sinal_1_fase_sanitizada.png) | ![Doppler](artifacts/figuras/sinal_2_doppler.png) |

**Experimentos finais (ML-05: Doppler por modelo, limpeza da fase e ablação OFDM com retreino):**

![Experimentos finais](artifacts/figuras/resultado_5_experimentos_finais.png)

**Ablação complementar P1 vs P2 e subportadoras OFDM (Tarefas d/e):**

![Ablação OFDM e P1/P2](artifacts/figuras/resultado_5_ablacao_ofdm.png)

| Delay × Doppler 100 ms (Salto vs Agachar) | Classificação 100 ms pós-baseline estática (4 classes) |
|:---:|:---:|
| ![Delay-Doppler diferencial](artifacts/figuras/delay_doppler_100ms_diff_A26_vs_A12_salto_agachar.png) | ![Comparação 4 modelos 100 ms](baseline_remotion/comparacao_4_modelos.png) |

Explicação completa no [resumo do projeto](docs/resumo-do-projeto.md) e no relatório consolidado em [`docs/apresentacao-final/relatorio.pdf`](docs/apresentacao-final/relatorio.pdf) ([versão HTML](docs/apresentacao-final/relatorio/index.html)). Para regerar os gráficos principais: `python scripts/gerar_figuras_resultados.py`; para regerar a ablação P1/P2: `python scripts/analise_ablacao_ofdm.py`; para regerar os mapas Delay–Doppler 100 ms: `python scripts/gerar_delay_doppler_100ms.py`.

---

## 🗄️ Rede neural v1 (multi-head): resultados anteriores

As tabelas da v1 (5,74% de acurácia, MPJPE 243 mm, ablação de subportadoras) saíram do README porque não se comparam com os modelos acima:

* **Acurácia:** a v1 olha um quadro de 100 ms e fica em ~6%, abaixo do Random Forest (15–19%). Os 5,45% (AGCN) do artigo do MM-Fi reconhecem a ação a partir do *esqueleto estimado*, outro pipeline; não são um baseline da classificação direta.
* **Escolha da época:** o teste era medido a cada época e a "melhor época" (6,11% / 241,9 mm) foi escolhida olhando o teste. Não havia validação.
* **Ablação:** as subportadoras eram zeradas só no teste, numa rede treinada com as 114. A queda mede a rede recebendo uma entrada que nunca viu, não a informação de cada faixa do espectro.

O código, o relatório ([`docs/relatorio_rede_neural.md`](docs/relatorio_rede_neural.md)) e as figuras (`artifacts/figuras/matriz_confusao.png`, `ablacao_subportadoras.png`, `pose3d_predicao.png`) continuam no repositório. A v1 entra na comparação acima com 6,1%.

---

## 🚀 Como Começar e Reproduzir

### 1. Ambiente Virtual e Dependências

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Executar a Suíte de Testes Automatizados

```powershell
python -m pytest tests/ -v
```

### 3. Executar o Treinamento da Rede Neural Multi-Head

```powershell
python scripts/treinar_rede.py --split S2 --protocolo P3 --epocas 15 --batch-size 32 --stride 20
```

### 4. Executar os Baselines Clássicos (Random Forest e SVM)

```powershell
python scripts/treinar_baseline.py --protocolo s2 --modelo rf
python scripts/treinar_baseline.py --protocolo s2 --modelo rf --normalizacao zscore --diagnostico-sujeito
python scripts/treinar_baseline.py --protocolo s2 --modelo rf --atributos base,dop_amp,dop_cm
python scripts/selecionar_atributos.py
```

### 5. Rede Temporal Própria e Comparação dos Modelos (ML-04)

```powershell
python scripts/treinar_rede_temporal.py --seed 0 1 2
python scripts/rodar_rede_neural.py
python scripts/comparar_modelos.py
```

CDF por ação (seed 0 de cada modelo, gravada numa pasta separada para não sobrescrever os resultados versionados):

```powershell
python scripts/treinar_baseline.py --protocolo s2 --modelo rf --atributos base,dop_amp,dop_cm --resultados artifacts/resultados/probabilidades --figuras artifacts/resultados/probabilidades/figuras
python scripts/treinar_rede_temporal.py --seed 0 --resultados artifacts/resultados/probabilidades --figuras artifacts/resultados/probabilidades/figuras
python scripts/gerar_figuras_resultados.py --apenas-cdf
```

A rede temporal carrega ~4,4 GB em RAM (~45 s); com a CPU dividida entre os treinos, foram medidos 43–45 min por seed. `rodar_rede_neural.py` roda 3 execuções de cada versão (`--versoes`, `--execucoes` para reduzir) e só escreve em `artifacts/resultados/`; medidos aqui, com a CPU dividida: v2 5–12 min por execução (incluindo ~3 min de cache na primeira) e v1 ~107 min (a seção da rede neural cita ~16 min sozinha, não medido aqui). No ML-04 a v1 rodou 1 vez, por tempo.

### 6. Experimentos Finais, Ablação OFDM e Extensão 100 ms (Tarefas d/e)

```powershell
python scripts/experimentos_finais.py
python scripts/analise_ablacao_ofdm.py
python scripts/gerar_delay_doppler_100ms.py
python baseline_remotion/pipeline_baseline_remotion.py
```

* `experimentos_finais.py` gera `artifacts/resultados/experimentos_finais.json` (Doppler no RF/SVM/MLP, ablação de fase e subportadoras com bootstrap por pessoa).
* `analise_ablacao_ofdm.py` gera `artifacts/resultados/ablacao_ofdm.json` e `artifacts/figuras/resultado_5_ablacao_ofdm.png` (subportadoras OFDM, P1/P2 e trocas contralaterais).
* `gerar_delay_doppler_100ms.py` gera os 6 mapas `artifacts/figuras/delay_doppler_100ms_*.png`.
* `baseline_remotion/pipeline_baseline_remotion.py` constrói a baseline estática de 250 quadros via pose 3D e avalia RF, MLP, CNN 2D e RNN Bi-GRU em `baseline_remotion/`.

### 7. Inspecionar Amostras Individuais do MM-Fi (Tarefa b)

```powershell
python scripts/inspecionar_mmfi.py --sujeito S18 --acao A22 --quadro 120
python scripts/inspecionar_mmfi.py --acao A12 --movimento
```

---

## 📖 Documentação Acadêmica Disponível

| Documento | Descrição |
|---|---|
| [`docs/apresentacao-final/relatorio.tex`](docs/apresentacao-final/relatorio.tex) / [`relatorio.pdf`](docs/apresentacao-final/relatorio.pdf) / [`HTML`](docs/apresentacao-final/relatorio/index.html) | **Relatório técnico final consolidado (v2, 21 páginas)** cobrindo revisão bibliográfica (Wi-Pose × Winect × MM-Fi), física do CSI, calibração de fase, protocolos S1/S2, assinatura de pessoa, atributos Doppler nos classificadores, CDF por ação, ablação OFDM, análise Delay × Doppler em 100 ms e classificação pós-remoção de baseline estática. |
| [`docs/apresentacao-final/slides/index.html`](docs/apresentacao-final/slides/index.html) / [`slides.pdf`](docs/apresentacao-final/slides.pdf) | **Apresentação final em 16:9 (22 slides)** com os gráficos principais, resultados dos experimentos finais, Delay × Doppler em 100 ms e remoção de baseline estática. |
| [`docs/guia_apresentacao_professor.md`](docs/guia_apresentacao_professor.md) | *(Legado v1 — 20/10/2026)* Roteiro de apresentação da CNN v1 (desatualizado em relação aos experimentos finais). |
| [`docs/contexto_antigravity.md`](docs/contexto_antigravity.md) | **Documento de passagem de bastão (Handover)** legado da v1 para continuidade em outra máquina. |
| [`docs/relatorio_rede_neural.md`](docs/relatorio_rede_neural.md) | **Relatório técnico da Rede Neural v1 em Markdown**, detalhando formulação de RF, equações de canal, arquitetura e matrizes de confusão. |
| [`docs/relatorio_rede_neural.tex`](docs/relatorio_rede_neural.tex) | **Artigo científico da Rede Neural v1 em LaTeX** (duas colunas, padrão IEEE / SBrT). |
| [`docs/resumo-do-projeto.md`](docs/resumo-do-projeto.md) | Visão geral didática dos requisitos da disciplina e histórico do projeto. |
| [`docs/analise-mmfi.md`](docs/analise-mmfi.md) | Análise aprofundada do dataset MM-Fi e justificativa metodológica da migração. |
| [`docs/replicar-mmfi.md`](docs/replicar-mmfi.md) | Estudo comparativo contra os baselines oficiais publicados. |
| [`docs/analise-inicial.md`](docs/analise-inicial.md) e [`docs/guia-do-projeto.md`](docs/guia-do-projeto.md) | Diagnóstico técnico inicial (Wi-Pose) e guia estruturado das tarefas do projeto. |

---

## 🗂️ Estrutura do Repositório

```
AICT-I-WiPose/
├── Artigos/                         Artigos base da revisão bibliográfica (Wi-Pose e Winect)
├── artifacts/
│   ├── figuras/                     Figuras científicas versionadas (PNG)
│   │   ├── resultado_1_comparacao_modelos.png
│   │   ├── resultado_2_assinatura_pessoa.png
│   │   ├── resultado_3_acerto_por_acao.png
│   │   ├── resultado_4_cdf_por_acao.png
│   │   ├── resultado_5_ablacao_ofdm.png
│   │   ├── resultado_5_experimentos_finais.png
│   │   ├── resultado_5_experimentos_finais_slide.png
│   │   ├── delay_doppler_100ms_*.png  Mapas Delay × Doppler (100 ms) e diferenciais
│   │   ├── sinal_1_fase_sanitizada.png
│   │   ├── sinal_2_doppler.png
│   │   └── confusao_*.png           Matrizes de confusão (RF, SVM, Rede temporal)
│   ├── resultados/                  Métricas em JSON dos experimentos e comparações
│   │   ├── ablacao_ofdm.json        Ablação pré-processamento, OFDM e P1/P2 (Tarefas d/e)
│   │   ├── comparacao_modelos.json  Comparação consolidada dos modelos no S2 (ML-04)
│   │   ├── experimentos_finais.json Experimentos finais ML-05 (Doppler, fase e subportadoras)
│   │   ├── selecao_atributos.json   Seleção por validação e comparação pareada (ML-03)
│   │   └── probabilidades/          Probabilidades por janela (.npz) e resumo_cdf_por_acao.json
│   └── resultados_rede_neural.json  Métricas legadas da Rede Neural v1
├── baseline_remotion/               Extensão 100 ms: baseline estática via pose 3D e 4 modelos
│   ├── pipeline_baseline_remotion.py
│   ├── baseline_estatica.npz        Sinal médio de referência dos 250 quadros estáticos
│   ├── frames_estaticos_selecionados.json
│   ├── resultados_classificacao.json e resultado_{rf,mlp,cnn,rnn}.json
│   └── comparacao_4_modelos.png, sinal_medio_baseline_estatica.png, matriz_confusao_*.png
├── dataset/
│   ├── README.md                    Documentação do pacote MMFi_leve.zip / MMFi_leve/
│   └── .gitkeep                     (MMFi_leve/ e *.zip locais ficam ignorados pelo git)
├── docs/
│   ├── apresentacao-final/          Entregáveis finais (relatório e slides)
│   │   ├── relatorio.tex / .pdf     Relatório técnico final consolidado em LaTeX/PDF
│   │   ├── relatorio/               Versão web autocontida (index.html + figuras/)
│   │   ├── slides.pdf               Apresentação final em PDF (22 slides)
│   │   ├── slides/                  Versão web dos slides (index.html + figuras/)
│   │   └── ufc.png                  Brasão da UFC utilizado nas capas
│   ├── analise-inicial.md           Diagnóstico técnico inicial (Wi-Pose)
│   ├── analise-mmfi.md              Justificativa da migração para o MM-Fi
│   ├── guia-do-projeto.md           Guia das tarefas do enunciado
│   ├── replicar-mmfi.md             Comparação com baselines oficiais do MM-Fi
│   ├── resumo-do-projeto.md         Resumo executivo atualizado do projeto
│   ├── guia_apresentacao_professor.md Roteiro legado da v1
│   ├── contexto_antigravity.md      Handover técnico legado da v1
│   ├── relatorio_rede_neural.md     Relatório legado da rede neural v1
│   └── relatorio_rede_neural.tex    Artigo legado em LaTeX da v1
├── scripts/
│   ├── treinar_rede.py              Pipeline de treino da Rede Neural v1
│   ├── treinar_baseline.py          Treino dos baselines clássicos (RF e SVM)
│   ├── selecionar_atributos.py      Escolha dos atributos por validação (ML-03)
│   ├── treinar_rede_temporal.py     Treino da rede temporal própria (ML-04)
│   ├── experimentos_finais.py       Experimentos finais ML-05 (Doppler, fase e subportadoras)
│   ├── analise_ablacao_ofdm.py      Ablação pré-processamento, OFDM e P1/P2 (Tarefas d/e)
│   ├── gerar_delay_doppler_100ms.py Mapas Delay × Doppler e espectros diferenciais (100 ms)
│   ├── gerar_figuras_resultados.py  Gráficos de resultados (comparação, assinatura, ação, CDF, fase, Doppler)
│   ├── rodar_rede_neural.py         Roda as redes neurais v1 e v2 em worktrees (ML-04)
│   ├── comparar_modelos.py          Tabela de comparação dos modelos no S2 (ML-04)
│   ├── inspecionar_mmfi.py          Inspeção e plot de amostras CSI/3D
│   ├── inspecionar.py               Inspeção legada do Wi-Pose
│   ├── empacotar_mmfi.py            Conversor de dados para versão leve (.npz)
│   └── verificar_pacote_mmfi.py     Validação de integridade das 1.080 sequências .npz
├── src/
│   ├── rede_neural.py               Arquitetura CSISpatialSpectralTemporalNet
│   ├── dataset_rede.py              Dataloader PyTorch vetorizado em RAM
│   ├── atributos.py                 Extração de atributos estatísticos (ML clássico)
│   ├── doppler.py                   Atributos de Doppler e entre antenas + cache (ML-03)
│   ├── rede_temporal.py             Rede temporal própria: Conv1d por quadro + GRU (ML-04)
│   ├── avaliacao.py                 Acurácia e IC bootstrap (ML clássico)
│   ├── cache_csi.py                 Cache em disco de tensores CSI
│   ├── protocolos.py                Splits oficiais S1 e S2
│   ├── mmfi.py                      Carregamento do MM-Fi e sanitização de fase
│   ├── visualizacao_mmfi.py         Visualização 3D de poses e CSI
│   ├── dados.py                     Carregador legado do Wi-Pose
│   └── visualizacao.py              Visualização legada do Wi-Pose
├── tests/
│   ├── test_rede_neural.py          Testes da rede neural e métricas
│   ├── test_ml01.py                 Testes dos baselines clássicos
│   ├── test_ml02.py                 Testes de normalização e assinatura de pessoa
│   ├── test_ml03.py                 Testes dos atributos de Doppler
│   ├── test_ml04.py                 Testes da rede temporal e comparação
│   ├── test_cdf.py                  Testes das probabilidades gravadas e da CDF por ação
│   ├── test_ablacao.py              Testes da ablação de pré-processamento, OFDM e P1/P2
│   └── test_mmfi.py                 Testes do dataset e sanitização
├── .gitignore                       Regras de arquivos ignorados pelo git
├── tema.pdf                         Enunciado oficial da disciplina
└── requirements.txt                 Dependências do projeto
```
