# ELPV Deep Learning — ResNet-18 com Transfer Learning

Este projeto implementa uma abordagem de **Deep Learning** para classificação de células fotovoltaicas do dataset **ELPV — Electroluminescence Photovoltaic Dataset**, utilizando **ResNet-18 com Transfer Learning**.

O objetivo é classificar as imagens em duas classes:

- `0` — Funcional
- `1` — Defeituosa

Este README contém as instruções necessárias para preparar o ambiente e executar o projeto.

---

## Estrutura esperada do projeto

A estrutura principal do projeto deve estar organizada assim:

```text
elpv-dp/
│
├── dataset/
│   ├── images/
│   └── labels.csv
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluation.py
│   └── utils.py
│
├── outputs/
│   ├── correct_predictions/
│   └── wrong_predictions/
│
├── main.py
├── requirements.txt
└── README.md
```

A pasta `dataset/images/` deve conter as imagens do dataset ELPV.

O arquivo `dataset/labels.csv` deve conter os rótulos das imagens.

---

## Requisitos

Para executar o projeto, é necessário ter instalado:

- Python 3.10 ou superior;
- pip;
- Ambiente virtual Python;
- PyTorch;
- Torchvision;
- Scikit-learn;
- Pandas;
- NumPy;
- Matplotlib;
- Pillow;
- tqdm.

Caso tenha uma placa NVIDIA compatível e o PyTorch com CUDA instalado, o treinamento será executado na GPU. Caso contrário, será executado na CPU.

---

## Arquivo `requirements.txt`

O arquivo `requirements.txt` deve conter:

```txt
torch
torchvision
numpy
pandas
matplotlib
scikit-learn
pillow
tqdm
```

---

## Como executar o projeto

### 1. Abrir o terminal na pasta do projeto

Entre na pasta principal do projeto:

```bash
cd elpv-dp
```

---

### 2. Criar o ambiente virtual

No Windows:

```bash
python -m venv .venv
```

No Linux ou macOS:

```bash
python3 -m venv .venv
```

---

### 3. Ativar o ambiente virtual

No Windows:

```bash
.venv\Scripts\activate
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

---

### 4. Instalar as dependências

Com o ambiente virtual ativado, execute:

```bash
pip install -r requirements.txt
```

---

## Instalação do PyTorch com GPU NVIDIA

Se o computador tiver placa NVIDIA e o objetivo for usar GPU, instale o PyTorch com suporte a CUDA.

Primeiro, remova versões anteriores do PyTorch, se necessário:

```bash
pip uninstall torch torchvision torchaudio -y
```

Depois instale a versão com CUDA:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Para verificar se o PyTorch reconheceu a GPU, execute:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Se aparecer `True` e o nome da placa NVIDIA, o projeto poderá usar GPU.

Se aparecer `False`, o treinamento será feito na CPU.

---

## 5. Executar o projeto

Com o ambiente virtual ativado, execute:

```bash
python main.py
```

No Linux ou macOS, caso o comando `python` não funcione, utilize:

```bash
python3 main.py
```

Durante a execução, o código exibirá no terminal o dispositivo utilizado:

```text
Dispositivo utilizado: cuda
```

ou

```text
Dispositivo utilizado: cpu
```

Se aparecer `cuda`, o treinamento está usando a GPU NVIDIA.

Se aparecer `cpu`, o treinamento está usando o processador.

---

## Configuração final utilizada

A melhor configuração utilizada no experimento foi:

```text
Arquitetura: ResNet-18
Estratégia: Transfer Learning com fine-tuning completo
Backbone congelado: Não
Épocas: 30
Learning rate: 0.00001
Função de perda: CrossEntropyLoss com pesos de classe
```

No arquivo `main.py`, essa configuração aparece como:

```python
NUM_EPOCHS = 30
LEARNING_RATE = 0.00001
```

E na criação do modelo:

```python
model = create_resnet18_model(
    num_classes=2,
    freeze_backbone=False
)
```

---

## Saídas geradas

Após a execução, os resultados serão salvos automaticamente na pasta `outputs/`.

A estrutura esperada é:

```text
outputs/
├── resnet18_elpv_model.pth
├── metrics_resnet18.txt
├── confusion_matrix_resnet18.png
├── training_loss.png
├── training_accuracy.png
├── correct_predictions/
└── wrong_predictions/
```

Onde:

- `resnet18_elpv_model.pth`: modelo ResNet-18 treinado;
- `metrics_resnet18.txt`: arquivo com Accuracy, Precision, Recall e F1-score;
- `confusion_matrix_resnet18.png`: matriz de confusão;
- `training_loss.png`: gráfico de loss durante o treinamento;
- `training_accuracy.png`: gráfico de accuracy durante o treinamento;
- `correct_predictions/`: exemplos classificados corretamente;
- `wrong_predictions/`: exemplos classificados incorretamente.

---

## Como verificar os resultados

Depois de rodar o projeto, abra o arquivo:

```text
outputs/metrics_resnet18.txt
```

Esse arquivo apresenta as métricas finais do modelo no conjunto de teste:

- Accuracy;
- Precision;
- Recall;
- F1-score;
- Relatório completo de classificação.

Também é possível visualizar a matriz de confusão abrindo:

```text
outputs/confusion_matrix_resnet18.png
```

---

## Resultado obtido

Com a configuração final, o modelo obteve:

```text
Accuracy: 0.8038
Precision Macro: 0.7993
Recall Macro: 0.7990
F1-score Macro: 0.7991

Precision Classe Defeituosa: 0.7703
Recall Classe Defeituosa: 0.7668
F1-score Classe Defeituosa: 0.7685
```

No relatório de classificação, o F1-score macro foi arredondado para `0.80`.

---

## Observações importantes para entrega

Não é necessário enviar a pasta `.venv`, pois ela pode ser recriada usando o arquivo `requirements.txt`.

Evite enviar arquivos temporários ou caches do Python, como:

```text
.venv/
__pycache__/
.pytest_cache/
.vscode/
.idea/
*.pyc
```

Para entregar o projeto, envie apenas os arquivos e pastas principais:

```text
dataset/
src/
outputs/
main.py
requirements.txt
README.md
```

---

## Resumo do fluxo

O projeto executa o seguinte pipeline:

```text
Leitura do dataset
   ↓
Conversão das classes para problema binário
   ↓
Separação treino/validação/teste
   ↓
Data augmentation
   ↓
Carregamento da ResNet-18 pré-treinada
   ↓
Fine-tuning do modelo
   ↓
Predição no conjunto de teste
   ↓
Cálculo das métricas
   ↓
Geração da matriz de confusão
   ↓
Análise visual de acertos e falhas
```
