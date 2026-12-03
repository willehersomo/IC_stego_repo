# Um Modelo para Esteganografia em Imagens Digitais utilizando WGAN: da Ocultação Profunda ao Custo de Distorção Aprendido

Artefato do artigo homônimo (Breno W. B. Correia e Kleber M. Trevisani, IFSP – Câmpus Presidente
Epitácio), submetido ao SBSeg.

**Resumo do artigo.** Este trabalho constrói um modelo de esteganografia em imagens baseado em Redes
Adversárias Generativas de forma incremental, um componente por fase, com critérios de saída fixados
antes do treinamento, e o avalia com esteganalisadores treinados do zero. A ocultação profunda atinge
alta qualidade (um codificador–decodificador residual com crítico WGAN-GP recupera 99,98% dos bits com
PSNR de 38,27 dB no BOSSBase a 0,0625 bpp), mas nenhuma configuração preserva a mensagem enquanto
engana uma SRNet no laço, e detectores independentes separam essas estegos sem erro. O modelo foi então
reformulado para aprender um custo de distorção: um gerador corrige o mapa de custos do HILL e códigos
STC realizam a inserção. No BOSSBase, o custo aprendido eleva a probabilidade de erro P_E de SRNets e
EfficientNets treinadas do zero em 0,06 a 0,09 em relação ao HILL, com intervalos de confiança acima de
zero em todas as condições testadas, inclusive com detectores treinados por mais tempo, imagens de
256×256 e inserção real por STC. Ele também supera o S-UNIWARD em 0,07 a 0,11, enquanto um custo
aprendido do zero fica abaixo do HILL. Em imagens coloridas do DIV2K, o ganho é pequeno (0,01 a 0,02),
e a qualidade visual não prevê a segurança.

**O que o artefato permite.** (i) embutir e extrair mensagens com o custo aprendido (gerador
"híbrido") e com o HILL, por simulador e por STC real; (ii) refazer, em CPU e a partir dos resultados
salvos, todas as tabelas de P_E e as figuras do artigo; (iii) retreinar os esteganalisadores (GPU) e
medir de novo a vantagem do híbrido sobre o HILL; (iv) retreinar o gerador e todas as fases (Colab).

# Estrutura do readme.md

Este README segue o modelo do Comitê Técnico de Artefatos do SBSeg: Selos Considerados, Informações
básicas, Dependências, Preocupações com segurança, Instalação, Teste mínimo, Experimentos (uma
subseção por reivindicação) e LICENSE. O repositório está organizado assim:

```
modelo/                  código do modelo, um arquivo por fase (fonte única; os cadernos copiam daqui)
  fase0_codificador_decodificador.py   Fases 0/1: ocultação profunda, gerador denso
  fase2_wgan_gp.py                     Fase 2: crítico WGAN-GP
  fase25_residual.py                   Fase 2.5: gerador residual (STEGS2GAN)
  fase3_esteganalisador.py             Fase 3: SRNet no laço (resultado negativo)
  fase30_custo_wgan.py                 Fase 3.0: HILL, simulador de embutimento e custo aprendido (híbrido)
  fase40_pe.py                         Fase 4.0: P_E com esteganalisadores treinados do zero + bootstrap
  fase45_stc.py                        Fase 4.5: inserção e extração reais com STC
  fase46_baselines.py                  Fase 4.6: S-UNIWARD, LSB e ocultação profunda como referência
reproducao/              tudo o que o revisor executa
  compilar_stc.py        baixa (commit fixo) e compila o pySTC, com autoteste
  teste_minimo.py        teste mínimo: HILL e híbrido, simulador e STC real (CPU, ~20 s)
  resumir.py             R1: refaz as Tabelas 5, 6 e 7 e os valores da Figura 8 a partir das notas salvas
  figuras/               R1: gera as Figuras 1–3, 4–8 e 9–12 do artigo (gerar_figuras_artigo.py)
  rodar_pe.py            R2: treina esteganalisadores do zero e mede o ΔP_E do híbrido (GPU)
  resultados/phase40/    resultados brutos das Fases 4.0–4.6: P_E por semente e pontuação por imagem
  resultados/cenas/      nome da cena de cada imagem de teste do DIV2K (bootstrap por cena)
  pesos/                 recebe os pesos do gerador baixados do Zenodo (não versionados)
notebooks/               cadernos do Google Colab usados nos treinos, um por fase
ferramentas/             scripts que geram os cadernos a partir de modelo/
runs/                    logs e CSVs de métricas dos treinos das Fases 0 a 3
Dockerfile, requisitos.txt, LICENSE
```

# Selos Considerados

Os selos considerados são: **Disponíveis (SeloD), Funcionais (SeloF), Sustentáveis (SeloS) e
Experimentos Reprodutíveis (SeloR)**.

- **D:** código, resultados brutos e pesos em repositórios estáveis (GitHub e Zenodo, com DOI).
- **F:** dependências com versão fixa, Dockerfile e um teste mínimo que embute e extrai mensagens.
- **S:** um arquivo por fase em `modelo/`, cada arquivo e cada função usada nos experimentos com
  docstring; a tabela da seção [Experimentos](#experimentos) liga cada reivindicação do artigo ao
  script e ao código que a produz.
- **R:** as tabelas e figuras principais são refeitas em CPU a partir dos resultados salvos (R1), e a
  vantagem do híbrido sobre o HILL é medida de novo com esteganalisadores retreinados (R2).

# Informações básicas

| | Teste mínimo e R1 | R2 (retreino dos detectores) | R4 (treino completo) |
|---|---|---|---|
| Hardware | qualquer CPU x86-64, 4 GB de RAM | GPU NVIDIA com ≥ 16 GB (T4, L4, A100) | GPU do Google Colab (L4/A100) |
| Disco | ~2 GB (ambiente) | + 2 GB (BOSSBase) | + 8 GB (BOSSBase e DIV2K) |
| Tempo | ~20 s (teste) e ~2 min (R1) | ~15 min (A100/L4) a ~40 min (T4) por semente | dias de GPU |
| Sistema | Linux (testado no Ubuntu 22.04) ou Docker | Linux com CUDA, ou Google Colab | Google Colab |

Software: Python 3.10–3.12, PyTorch 2.8.0, e g++ com os headers do Boost para compilar o STC. O
artefato não precisa de rede durante a execução, exceto para baixar o pySTC (uma vez) e os conjuntos
de dados.

# Dependências

**Pacotes Python** (versões fixas em `requisitos.txt`): torch 2.8.0, torchvision 0.23.0, timm 1.0.30,
numpy 2.2.6, pillow 12.0.0 e matplotlib 3.10.9.

**Sistema:** `git`, `g++` e `libboost-dev` (Debian/Ubuntu), usados por `reproducao/compilar_stc.py`.

**Recursos de terceiros:**

| Recurso | Uso | Como obter |
|---|---|---|
| pySTC (D. Lerch), commit `9bad216` | inserção real (STC) | baixado e compilado por `reproducao/compilar_stc.py` |
| BOSSBase 1.01 (10.000 imagens 512×512, cinza) | R2, R3, R4 | <https://dde.binghamton.edu/download/> (arquivo `BOSSbase_1.01.zip`) |
| DIV2K, treino em alta resolução (800 fotos) | R4 (DIV2K) | <https://data.vision.ee.ethz.ch/cvl/DIV2K/> (`DIV2K_train_HR.zip`) |

Os conjuntos de dados não são redistribuídos aqui. O teste mínimo e a R1 não precisam deles.

**Pesos treinados neste trabalho:** os geradores híbridos que treinamos (Fase 3.0, época 30) no
BOSSBase (`gerador_hibrido_boss.pt`) e no DIV2K (`gerador_hibrido_div2k.pt`), 1,8 MB cada, ficam no
Zenodo, fora do git: DOI [10.5281/zenodo.24798521](https://doi.org/10.5281/zenodo.24798521). São usados
pelo teste mínimo e pela R2. Para baixá-los:

```bash
mkdir -p reproducao/pesos
wget -P reproducao/pesos https://zenodo.org/records/24798521/files/gerador_hibrido_boss.pt
wget -P reproducao/pesos https://zenodo.org/records/24798521/files/gerador_hibrido_div2k.pt
sha256sum -c reproducao/pesos.sha256
```

# Preocupações com segurança

Nenhuma. O artefato não abre portas de rede, não precisa de privilégios de administrador e só escreve
dentro do próprio repositório (`reproducao/_stc/`, `reproducao/saida/` e `reproducao/figuras/saida/`).
A compilação do STC baixa código C++ de um repositório público num commit fixo. Os pesos são
carregados com `torch.load`; use apenas os arquivos do registro do Zenodo indicado acima (confira o
SHA-256). Recomendamos executar dentro do contêiner Docker ou de um ambiente virtual.

# Instalação

**Opção A – ambiente virtual (Linux):**

```bash
git clone https://github.com/willehersomo/IC_stego_repo.git
cd IC_stego_repo
sudo apt install -y g++ git libboost-dev             # compilação do STC
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0   # CPU
pip install -r requisitos.txt
python reproducao/compilar_stc.py
# baixe os pesos para reproducao/pesos/ (seção Dependências)
```

Para GPU (R2), troque a primeira linha do `pip` pelo comando do site do PyTorch para a sua versão de
CUDA. Ao final, `compilar_stc.py` imprime `autoteste OK`.

**Opção B – Docker (CPU):**

```bash
docker build -t ic-stego .                     # ~5 min; já compila o STC
```

# Teste mínimo

Embute e extrai mensagens em 16 portadoras sintéticas de 128×128 com o HILL e com o híbrido, pelo
simulador e pelo STC real (CPU, ~20 s):

```bash
python reproducao/teste_minimo.py
# ou: docker run --rm -v "$PWD/reproducao/pesos:/repo/reproducao/pesos" ic-stego
```

Saída esperada (os números podem variar na última casa):

```
[dados] 16 portadoras (1, 128, 128) (sintéticas)
[   HILL] simulado: taxa 6.37%, PSNR 60.09 dB | STC real: 819 bytes/imagem, mensagem recuperada em 100% das imagens, taxa 7.12%, PSNR 59.61 dB, |Δ| máx 1  ->  OK
[hibrido] simulado: taxa 6.45%, PSNR 60.03 dB | STC real: 819 bytes/imagem, mensagem recuperada em 100% das imagens, taxa 7.20%, PSNR 59.56 dB, |Δ| máx 1  ->  OK
TESTE MÍNIMO: PASSOU
```

Exemplos (cobertura | estego | alterações em vermelho +1 e azul −1) ficam em
`reproducao/saida/teste_minimo/`. Sem os pesos, `--sem-hibrido` testa só o HILL.

# Experimentos

| Reivindicação do artigo | Onde no artigo | Comando | Código |
|---|---|---|---|
| R1. No BOSSBase o híbrido eleva o P_E em 0,06 a 0,09 sobre o HILL, com IC acima de zero em todas as condições; no DIV2K, 0,01 a 0,02; a ordem dos métodos de referência | Tabelas 5, 6 e 7; Figuras 7 e 8 | `resumir.py` + `figuras/gerar_figuras_artigo.py` | `fase40_pe.resumo` |
| R2. A vantagem se mantém com esteganalisadores retreinados do zero | Tabela 5, Figura 8 | `rodar_pe.py` | `fase40_pe.rodar`, `fase30_custo_wgan.embutir` |
| R3. O STC real recupera a mensagem em ≥ 99,6% das imagens | Seção 5.4, Tabela 6 | `teste_minimo.py --pasta` | `fase45_stc.embutir_stc` |
| R4. Treino do gerador e das Fases 0 a 3 | Seções 5.1 e 5.2 | cadernos em `notebooks/` | `modelo/fase*.py` |

## Reivindicações #1 – tabelas e figuras de P_E a partir dos resultados salvos (CPU)

O treino de cada esteganalisador gravou a pontuação de cada imagem de teste
(`reproducao/resultados/phase40/<rodada>/notas/*.npy`) e o P_E por semente (`resultados_fase40.csv`).
`resumir.py` refaz, a partir disso, o P_E médio, o ΔP_E contra o HILL e o IC 95% por bootstrap pareado
(1.000 reamostras; por imagem no BOSSBase e por cena no DIV2K) das oito rodadas do artigo, e imprime as
Tabelas 5, 6 e 7. Em seguida, `gerar_figuras_artigo.py` lê esses CSVs e desenha as figuras.

```bash
python reproducao/resumir.py                          # ~1 min, 1 GB de RAM
python reproducao/figuras/gerar_figuras_artigo.py     # ~15 s
```

- **Arquivos de configuração:** nenhum. `--reamostras N` altera o número de reamostras do bootstrap.
- **Saída:** `reproducao/saida/resumo_<rodada>.csv` e `.log`; figuras em `reproducao/figuras/saida/`
  (`graf_floresta.pdf` = Figura 8, `graf_psnr_pe_cargas.pdf` = Figura 7, `mapas_custo_denso.pdf` =
  Figura 9, `fig_cobertura_*.pdf` = Figuras 10 e 12, diagramas e curvas das Fases 0 a 3).
- **Resultado esperado** (trecho; compare com as Tabelas 5–7 do artigo):

```
Tabela 5 - ΔP_E do híbrido contra o HILL [IC 95%]
  BOSSBase srnet_cur   20 ép.  0,4: +0,089 [0,077; 0,100]      0,2: +0,090 [0,079; 0,101]
  BOSSBase effnet      20 ép.  0,4: +0,064 [0,053; 0,074]      0,2: +0,072 [0,063; 0,082]
  DIV2K    srnet_cur   20 ép.  0,4: +0,020 [0,008; 0,029]      0,2: +0,020 [0,008; 0,029]
  DIV2K    effnet_cur  20 ép.  0,4: +0,037 [0,019; 0,052]      0,2: +0,025 [0,011; 0,041]
  BOSSBase srnet_cur   60 ép.  0,4: +0,077 [0,063; 0,092]      0,2: +0,082 [0,067; 0,095]
  DIV2K    srnet_cur   60 ép.  0,4: +0,010 [−0,000; 0,018]     0,2: +0,006 [−0,007; 0,020]
...
Tabela 7 - P_E dos métodos de referência (BOSSBase 128)
                         SRNet 0,4     0,2  0,0625  EffNet 0,4     0,2
  LSB por substituição       0,017   0,029   0,077          --      --
  ±1 uniforme                0,046   0,089   0,202       0,061   0,113
  custo do zero              0,107   0,183      --       0,128   0,217
  S-UNIWARD                  0,153   0,267      --       0,218   0,371
  HILL                       0,186   0,296   0,424       0,243   0,367
  híbrido                    0,263   0,378   0,477       0,307   0,438
```

Os P_E médios e os ΔP_E coincidem com o artigo. Os limites dos ICs podem diferir em até ±0,002,
porque o sorteio do bootstrap depende da ordem em que as células são processadas.

## Reivindicações #2 – retreinar os esteganalisadores e medir o ΔP_E de novo (GPU)

Gera as estegos do HILL e do híbrido (pesos do Zenodo) a 0,4 bpp em todo o BOSSBase, treina do zero
uma SRNet com currículo de carga para cada método (8.500 pares de treino, 1.000 de validação, 20
épocas) e mede o P_E nas 500 imagens de teste, que o gerador não viu no treino.

```bash
python reproducao/rodar_pe.py --bossbase CAMINHO/BOSSbase_1.01                 # 1 semente (1234)
python reproducao/rodar_pe.py --bossbase CAMINHO/BOSSbase_1.01 --sementes 1234 1235 1236   # Tabela 5
python reproducao/rodar_pe.py --bossbase CAMINHO/BOSSbase_1.01 --rapido        # só confere o encadeamento, em CPU
```

- **Parâmetros:** `--sementes`, `--cargas` (0.4 e/ou 0.2), `--detectores` (`srnet_cur`, `effnet`),
  `--epocas` (20 ou 60), `--saida`. A execução é retomável: as combinações já medidas são puladas.
- **Tempo e recursos:** por semente e carga, ~15 min numa A100/L4 ou ~40 min numa T4; ~6 GB de memória
  de GPU e ~3 GB de disco para o cache das estegos. Também roda no Google Colab.
- **Resultado esperado:** com a semente 1234, P_E do HILL ≈ 0,21 e do híbrido ≈ 0,29, ΔP_E entre
  +0,06 e +0,10 com IC 95% acima de zero. Com as três sementes, +0,089 [0,078; 0,100] (Tabela 5). O
  treino em GPU não é determinístico; o P_E de uma semente pode variar cerca de ±0,01.

## Reivindicações #3 – inserção real com STC em imagens do BOSSBase (CPU)

```bash
python reproducao/teste_minimo.py --pasta CAMINHO/BOSSbase_1.01 --n 200 --processos 4    # ~5 min
```

Embute uma mensagem própria de 819 bytes (0,4 bpp) em cada uma das 200 primeiras imagens com o HILL e com o
híbrido e a extrai. **Resultado esperado:** mensagem recuperada em ≥ 99% das imagens nos dois métodos
(no conjunto completo, 99,66% no HILL e 99,97% no híbrido, Tabela 6); taxa de alteração cerca de 11%
maior que a do simulador; |Δ| máximo 1. As imagens em que a mensagem não cabe são as mais planas.
Saída obtida por nós (4 processos):

```
[dados] 200 portadoras (1, 128, 128) (pasta .../BOSSbase_1.01)
[   HILL] simulado: taxa 8.43%, PSNR 58.87 dB | STC real: 819 bytes/imagem, mensagem recuperada em 100% das imagens, taxa 9.33%, PSNR 58.43 dB, |Δ| máx 1  ->  OK
[hibrido] simulado: taxa 8.51%, PSNR 58.83 dB | STC real: 819 bytes/imagem, mensagem recuperada em 100% das imagens, taxa 9.39%, PSNR 58.40 dB, |Δ| máx 1  ->  OK
TESTE MÍNIMO: PASSOU
```

## Reivindicações #4 – treinamento completo (opcional, Google Colab)

Os cadernos em `notebooks/` são autossuficientes: cada um escreve os módulos de `modelo/` no ambiente
do Colab, baixa os dados e grava os resultados no Google Drive. A ordem e o que cada um produz:

| Caderno | Produz | Tempo aproximado (L4/A100) |
|---|---|---|
| `fase0_colab`, `fase2_colab`, `fase25_colab`, `fase3_colab` | Tabelas 3 e 4, Figuras 4–6 | 2–6 h cada |
| `fase30_hibrido_colab` | gerador híbrido (os pesos do Zenodo) | ~3 h por conjunto |
| `fase40_pe_colab`, `fase31_pe_colab`, `fase31_40_div2k_colab` | `resultados/phase40/{boss,7b,…}` | 3–10 h cada |
| `fase45_stc_colab`, `semente1236_stc_colab` | rodadas `boss_stc` e `7b_stc` | ~4 h |
| `fase46_baselines_colab`, `fase46_effnet_colab`, `fase46_256s2_colab` | Tabela 7 | 4–8 h cada |
| `mapas_custo_colab` | `reproducao/figuras/dados/*.npz` (Figuras 9–12) | ~10 min |

As curvas das Fases 0 a 3 (Figuras 4–6) são desenhadas a partir dos CSVs em `runs/`, já incluídos.

# LICENSE

Código sob a licença MIT (arquivo [`LICENSE`](LICENSE)). Os conjuntos de dados BOSSBase e DIV2K
seguem as licenças dos respectivos autores e não são redistribuídos. O pySTC é baixado do repositório
original e segue a licença dele.
