# RetirBas 1.7 — новая лучшая одиночная модель (KD seed 53)

**RetirBas 1.7** — экспериментальная ECRA `d=256`, 1 слой, `dropout=0.10`,
с **RMSNorm** и **тремя головами multi-token prediction** (+1/+2/+3),
словарь 266 BPE-токенов, **867 587 параметров**. На инференсе используется
основная tied-голова; две дополнительные MTP-головы — только на обучении.

Получена из независимого варианта:
1. hard-обучение RMSNorm+MTP3 с нуля, **seed 45**, vocab265:
   `val=3.156096`, `test=2.970294`, PPL 19.498,
   72 эпох, best step 522;
2. конвертация в vocab266 (`sin`/`res` — среднее подтокенов, `ert` отброшен):
   `val=3.145630`, `test=2.975826`;
3. дистилляция от ансамбля **RetirBas 0.8**, KD seed 53, alpha=0.8,
   lr=3e-4, до 60 эпох; лучшая эпоха 21, всего 36 эпох,
   334.5 с CPU.

| Модель | Val loss | Test loss | Test PPL |
|---|---:|---:|---:|
| RetirBas 1.5 — ансамбль | **2.97519** | **2.83552** | **17.039** |
| RetirBas 0.8 — ансамбль | 3.02889 | 2.85047 | 17.296 |
| **RetirBas 1.7 — одна модель** | **3.06256** | **2.88533** | **17.910** |
| RetirBas 1.6 — прежняя лучшая одиночная | 3.12425 | 2.93880 | 18.893 |
| RetirBas 0.9 | 3.14342 | 2.95055 | 19.117 |

**Среди сохранённых версий RetirBas 1.7 — третья по качеству** после ансамблей
1.5 и 0.8, и **лучшая одиночная модель**. Экспериментальный 8-модельный ансамбль
из независимых seed (test `2.78737`, PPL 16.238) пока не оформлен в `saved_models`.

Файлы: `best.pt`, `tokenizer.json`, `tokenized_ids.json`, `metrics.json`,
`distillation_result.json` (история KD), `distillation_pipeline.json`,
`version.json` (SHA-256), README.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-1.7/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```
