# Compressão de uma CNN residual para inferência em CPU: poda e quantização no Fashion-MNIST

Projeto da Unidade III de **Inteligência Artificial (DCA/UFRN)**, **Tema 4: Otimização e Eficiência Computacional**.

**Pergunta de pesquisa:** quanto dá para reduzir o tamanho e a latência de uma CNN residual com poda e
quantização INT8, sem comprometer de forma significativa a acurácia?

```
Modelo original → Otimização → Benchmark → Comparação
(ResNet FP32)     (poda / quant.)  (processo isolado)  (acurácia × custo)
```

## Estrutura

```
src/
  data.py            Fashion-MNIST (arquivos IDX oficiais), divisão 55k/5k/10k e aumento de dados
  model.py           ResNet compacta (6 blocos residuais, 175 mil parâmetros)
  train_utils.py     treino (SGD + Nesterov + cosseno) e avaliação
  train_baseline.py  Etapa 1: treina o modelo original FP32
  compress.py        Etapa 2: poda não estruturada, poda estruturada, quantização dinâmica,
                     PTQ, QAT e combinado; varreduras de sensibilidade; exporta TorchScript
  benchmark.py       Etapa 3: mede cada modelo em um processo novo (acurácia, F1, McNemar,
                     IC 95%, tamanho, latência, throughput, memória)
  make_figures.py    Etapa 4: figuras do relatório
  demo.py            Demonstração: original × otimizado lado a lado
run_all.sh           reproduz tudo
resultados/          CSVs com todos os números (gerados)
figuras/             gráficos (gerados)
modelos/             modelos exportados em TorchScript (gerados)
```

## Como executar

Requisitos: Python 3.10+ e CPU x86-64. Não precisa de GPU: as medições são feitas em CPU de propósito.

```bash
pip install -r requirements.txt
bash run_all.sh                 # ~75 min em CPU de 2 núcleos
# ou passo a passo:
python src/train_baseline.py --epocas 15
python src/compress.py
python src/benchmark.py
python src/make_figures.py
python src/demo.py              # demonstração usada no vídeo
```

A base de dados é baixada automaticamente na primeira execução, a partir do repositório oficial:
<https://github.com/zalandoresearch/fashion-mnist> (licença MIT).

No Google Colab, rode as mesmas linhas em células com `!` na frente. Use o ambiente de CPU para
reproduzir as medições de latência, porque a quantização INT8 do PyTorch roda em CPU.

## Configurações avaliadas

| Grupo | Configuração | Ajuste fino |
|---|---|---|
| Baseline | ResNet compacta FP32 | – |
| Controle | baseline + 5 épocas de FT (sem poda) | 5 ép. |
| Poda não estruturada | magnitude global L1: 50%, 70%, 90% dos pesos | 3 ép. |
| Poda estruturada | remoção de canais (norma L2 de grupo, Torch-Pruning): 30%, 50%, 70% | 5 ép. |
| Quantização | dinâmica INT8 (Linear), PTQ estática INT8, QAT INT8 | –, –, 3 ép. |
| Combinado | poda estruturada 50% + PTQ INT8 | 5 ép. (da poda) |

Todas as decisões são tomadas no conjunto de validação. O conjunto de teste só é usado na
avaliação final. Todos os modelos são exportados no mesmo formato (TorchScript congelado) e medidos
em condições idênticas (mesma máquina, mesmo número de threads, processo isolado).

## Reprodutibilidade

As sementes são fixas (42) em toda a pipeline. A latência varia com a máquina, então compare as
**razões** (speedup) em vez dos valores absolutos. As especificações da máquina usada estão no relatório.

## Principais resultados (CPU Intel Xeon, 1 thread)

| Configuração | Acurácia | Tamanho | Latência (lote 1) | Throughput (lote 256) |
|---|---|---|---|---|
| Baseline FP32 | 93,79% | 693 KB | 1,14 ms | 1.866 img/s |
| Poda não estruturada 90% | 92,76% | 693 KB | 1,07 ms | 1.845 img/s |
| Poda estruturada 50% | 92,78% | 184 KB | 0,49 ms | 4.575 img/s |
| PTQ INT8 | 93,82% | 206 KB | 0,75 ms | 11.902 img/s |
| QAT INT8 | 93,84% | 206 KB | 0,72 ms | 12.817 img/s |
| Poda estruturada 50% + PTQ | 92,67% | 74 KB | 0,67 ms | 18.878 img/s |

A tabela completa (12 configurações, com testes estatísticos) está em `resultados/resultados_finais.csv`
e no relatório. O relatório em LaTeX fica em `relatorio/` (compile com `pdflatex main.tex` duas vezes).
