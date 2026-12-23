# RetirBas 0.6 — ECRA (Datasetum, 1 слой, 60 099 параметров)

**RetirBas 0.6** — сохранённая версия модели из задачи Studio `26200e213618` (`Datasetum (1).txt`).
В `best.pt` также записано поле `model_name = "RetirBas 0.6"`.

## Метрики

| Метрика | Значение |
|---|---:|
| Параметров | **60 099** |
| Архитектура | `d=64`, `n_layers=1`, `dropout=0.15`, `seq_len=128`, `kernel_sizes=(3,5,9)`, `dilations=(1,2,4)`, `pw_hidden_mult=2` |
| BPE | vocab 266, 154 merge-правила (проходы 60/2 → 35/3) |
| Обучение | 274 эпохи из 560 (early stopping), 1644 шага, best checkpoint на шаге 1560 (эпоха 260) |
| Best val loss | **3.347796** |
| Test loss | **3.151258** |
| Test perplexity | **23.3655** |
| Test bits/token | **4.546305** |

Обучение: `batch_size=38`, `lr=3e-4`, `warmup_steps=100`, `eval_every=100`, `patience=15`, `seed=42`, время обучения около 251 с.

По сравнению с RetirBas 0.5 модель почти в 2.4 раза меньше (60 099 против 145 993 параметров), обучалась примерно в 2.9 раза быстрее и улучшила `val_loss` на 0.085 и `test_loss` на 0.025.

## Файлы

| Файл | Что это |
|---|---|
| `best.pt` | чекпоинт модели (веса лучшего val checkpoint, `model_config`, встроенный BPE-токенизатор, `model_name`) |
| `tokenizer.json` | BPE-токенизатор (словарь, merge-правила, статистика проходов) |
| `tokenized_ids.json` | id-последовательность всего корпуса |
| `metrics.json` | полная сводка обучения, test-метрики и история валидаций |
| `snapshot.json` | снимок задачи Studio (токенизация, логи, кривая обучения) |
| `version.json` | карточка версии, контрольные суммы SHA-256 |

## Генерация

Из корня проекта:

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.6/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 `
  --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Пример вывода с этими настройками:

```text
Lotatuna!
Ta jarr no guj ju lumiolloal.
Ta aen unx zylger cutiol. luns litoj, xje luns unx mrjaro no luvum lumiolloal. Ta zylger
```

## Python API

```python
import torch
from ecra import load_model_from_checkpoint, generate, tokenizer_from_dict

model, checkpoint = load_model_from_checkpoint(
    "saved_models/RetirBas-0.6/best.pt"
)
print(checkpoint["model_name"])          # RetirBas 0.6
tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
prompt_ids = tokenizer.encode("Lotatuna")
torch.manual_seed(42)
new_ids = generate(prompt_ids, model, max_new_tokens=64,
                   temperature=0.9, top_k=40, top_p=0.95)
print(tokenizer.decode(prompt_ids + new_ids))
```

RetirBas 0.6 — независимая копия: удаление задачи `26200e213618` в интерфейсе Studio или очистка `runs/web` её не затронет.
