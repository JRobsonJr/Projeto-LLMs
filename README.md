# Projeto LLMs: Treinamento e Comparação de Arquiteturas baseadas em GPT-2

Repositório com o notebook de treinamento/análise de modelos treinados sobre um corpus de introduções da UFCG. Inclui logs e script para avaliação de Bits por Byte (BPB) dos modelos treinados.

## Estrutura do repositório

```text
README.md
requirements.txt              # Bibliotecas necessárias para execução do script de avaliação
evaluate.py                   # Script para cálculo de BPB e verificação de SHA-256
projeto_llms_oficial.ipynb    # Notebook com benchmark, treinos e análises
tokenizer_16k/                # Tokenizador BPE (16k) de referência
logs/                         # Logs em CSV dos treinos e da utilização de especialistas
```

## Configuração do ambiente

Crie um ambiente virtual e instale as dependências necessárias para rodar a avaliação:

```bash
# 1. Criar ambiente virtual
python -m venv .venv

# 2. Ativar ambiente virtual
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 3. Instalar dependências; llms-from-scratch é instalada separadamente para conseguir usar o parâmetro --no-deps
pip install -r requirements.txt
pip install --no-deps llms-from-scratch
```

## Checkpoints e Hashes SHA-256

Os arquivos `.pt` finais estão hospedados externamente [no Google Drive](https://drive.google.com/file/d/1Wz0zS58CJDVyQkpscCqaRbK7XDuGMwf3/view?usp=sharing) devido à sua extensão. Para utilizá-los na avaliação, baixe a pasta completa e adicione-a à raiz do repositório.

| Experimento | Arquitetura | BPB (val) | PPL (val) | SHA-256 |
| :--- | :--- | :---: | :---: | :--- |
| Treino 0 | Vanilla (não otimizado) | 1.494 | 178.3 | `4cb38a50f57c26876dcb85eb8b2a59e9caa40216856b8ee5b76b96129594fe14` |
| Treino 1 | Vanilla (otimizado) | 1.494 | 178.5 | `9e0d48ce65dd54f0a715674f08aed3c379c46fcc41ebc288f7eae942dd06389b` |
| Treino 2 | MoE (mesmos ativos) | 1.460 | 158.9 | `dcb55be30100e4047f1bbb1be99681eefd945459cd49dd5dce41d443f5d7b160` |
| Treino 3 | MoE (mesmo total) | 1.521 | 195.7 | `3e7840a31b5b1503ae56edfb983d1e9cb50813dcab3daf45bd6e91878610a60f` |
| Treino 4 | RMSNorm + SwiGLU | 1.473 | 166.0 | `edcdd99007f123d9454b298df09a79d7912e360a4c4d4a1864afcc98958cd61d` |

## Avaliação (`evaluate.py`)

O script `evaluate.py` carrega um checkpoint `.pt`, calcula o hash SHA-256 do arquivo e avalia o BPB sobre um arquivo `.txt`. Na definição abaixo, utiliza-se o arquivo `val.txt` disponibilizado anteriormente para verificar os valores. O valor de `x` pode ser qualquer um entre 0 e 4.

```bash
python evaluate.py --checkpoint checkpoints/treino_x_final.pt --texto corpus/val.txt --modelo treino_x
```

## Treinamento e Análises

Todo o pipeline de pré-tokenização, benchmark de 200 passos, treinamento dos modelos e análise de roteamento/especialização dos especialistas (MoE) está documentado e reproduzível no notebook `projeto_llms_oficial.ipynb` (executado em GPU Tesla T4 no Google Colab).
