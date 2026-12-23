# RetirBas 0.5 — ECRA (Datasetum v3, 3 слоя, 145 993 параметра)

**RetirBas 0.5** — сохранённая версия модели из задачи Studio `1359755aa3ab` (`Datasetum (1).txt`).
В `best.pt` также записано поле `model_name = "RetirBas 0.5"`.

## Метрики

| Метрика | Значение |
|---|---:|
| Параметров | 145 993 |
| Архитектура | `d=64`, `n_layers=3`, `dropout=0.15`, `seq_len=128`, `kernel_sizes=(3,5,9)`, `dilations=(1,2,4)`, `pw_hidden_mult=2` |
| BPE | vocab 266, 154 merge-правила (проходы 60/2 → 35/3) |
| Обучение | 270 эпох из 560 (early stopping), 2160 шагов, best checkpoint на шаге 2048 |
| Best val loss | 3.432468 |
| Test loss | 3.176706 |
| Test perplexity | 23.9677 |
| Test bits/token | 4.583019 |

Обучение: `batch_size=32`, `lr=3e-4`, `warmup_steps=100`, `eval_every=100`, `patience=15`, `seed=42`.

## Файлы

| Файл | Что это |
|---|---|
| `best.pt` | чекпоинт модели (веса лучшего val checkpoint, `model_config`, встроенный BPE-токенизатор) |
| `tokenizer.json` | BPE-токенизатор (словарь, merge-правила, статистика проходов) |
| `tokenized_ids.json` | id-последовательность всего корпуса |
| `metrics.json` | полная сводка обучения, test-метрики и история валидаций |
| `snapshot.json` | снимок задачи Studio (токенизация, логи, кривая обучения) |
| `version.json` | карточка версии, контрольные суммы SHA-256 |

## Генерация

Из корня проекта:

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.5/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 `
  --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Пример вывода с этими настройками:

```text
Lotatuna!
Ta aen unx res' sataquiolloal. Aen unx xieir Nieners. Boles no bexe ta nol luns jaffame sùl lum novoiolloal. Ral
```

## Python API

```python
import torch
from ecra import load_model_from_checkpoint, generate, tokenizer_from_dict

model, checkpoint = load_model_from_checkpoint(
    "saved_models/RetirBas-0.5/best.pt"
)
tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
prompt_ids = tokenizer.encode("Lotatuna")
torch.manual_seed(42)
new_ids = generate(prompt_ids, model, max_new_tokens=64,
                   temperature=0.9, top_k=40, top_p=0.95)
print(tokenizer.decode(prompt_ids + new_ids))
```

RetirBas 0.5 — независимая копия: удаление задачи `1359755aa3ab` в интерфейсе Studio или очистка `runs/web` её не затронет.
