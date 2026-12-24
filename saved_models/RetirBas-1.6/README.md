# RetirBas 1.6 — новая лучшая одиночная модель

**RetirBas 1.6** — экспериментальная ECRA **d=256, 1 слой**, `dropout=0.10`,
с **RMSNorm вместо всех LayerNorm** и **тремя головами multi-token prediction**
(+1/+2/+3). Параметров: **867,587**. Словарь — 266 BPE-токенов
(токенизация RetirBas 0.8). В генерации/валидации используется основная tied-голова +1;
две дополнительные головы нужны только на обучении.

Модель получена двумя шагами:
1. исходный вариант RMSNorm+MTP3 обучен с нуля с hard-лоссом (seed 42):
   `val=3.214895`, `test=3.034839`, PPL 20.798;
2. веса сконвертированы из vocab265 в vocab266 (токенизатор 0.8): 264 общих токена
   перенесены во все головы, `sin`/`res` — среднее старых подтокенов, `ert` отброшен;
   после конвертации `val=3.212894`, `test=3.025890`;
3. дистилляция от ансамбля **RetirBas 0.8** (5 моделей, средняя softmax-вероятность):
   основная голова — `0.8 soft CE + 0.2 hard CE`, дополнительные головы — hard CE с весами
   0.5/0.25; `temperature=1`, `lr=3e-4`, cosine без warmup, 60 эпох максимум,
   `batch_size=28`, `seed=50`, early stopping на 39-й эпохе; лучший checkpoint — эпоха 24.

| Модель | Val loss | Test loss | Test PPL |
|---|---:|---:|---:|
| RetirBas 1.5 — ансамбль | **2.97519** | **2.83552** | **17.039** |
| RetirBas 0.8 — ансамбль | 3.02889 | 2.85047 | 17.296 |
| **RetirBas 1.6 — одна модель** | **3.12425** | **2.93880** | **18.893** |
| RetirBas 0.9 — прежняя лучшая одиночная | 3.14342 | 2.95055 | 19.117 |
| RetirBas 1.1 | 3.16927 | 2.99151 | 19.916 |
| RetirBas 1.1.5 | 3.18296 | 3.03189 | 20.736 |

**RetirBas 1.6 — новая лучшая одиночная модель**: она лучше RetirBas 0.9
на `0.01917` val и `0.01176` test loss, но всё ещё хуже ансамблей 0.8/1.5.
Обучение дистилляции — 163.9 с CPU.

## Файлы

`best.pt`, `tokenizer.json`, `tokenized_ids.json`, `metrics.json`,
`distillation_result.json` (полная история KD), `distillation_pipeline.json`,
`version.json` (SHA-256), README. `best.pt` содержит `arch_variant="mtp_rmsnorm"`,
`mtp_n_heads=3`, `model_name="RetirBas 1.6"`.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-1.6/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```
