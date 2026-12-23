# RetirBas 0.9 — дистиллированная одиночная ECRA

**RetirBas 0.9** — одна модель (60 099 параметров, `d=64`, 1 слой), полученная
дистилляцией ансамбля **RetirBas 0.8** (5 моделей: RetirBas 0.6 + 0.8 A–D).
Ученик инициализирован лучшим одиночным участником **RetirBas 0.8 C (seed 45)**.

| | Val loss | Test loss | Test PPL |
|---|---:|---:|---:|
| RetirBas 0.6 (было) | 3.3478 | 3.1513 | 23.37 |
| RetirBas 0.8 C — старт ученика | 3.2786 | 3.0771 | 21.70 |
| **RetirBas 0.9 — дистиллят** | **3.1434** | **2.9506** | **19.12** |
| RetirBas 0.8 — ансамбль 5 моделей | 3.0289 | 2.8505 | 17.30 |

Дистилляция улучшила test loss относительно 0.6 на **0.2007** (PPL −18.2%),
относительно seed 45 — на **0.1266** (PPL −11.9%). До ансамбля 0.8 одна модель
недотягивает: остаётся разрыв **0.1001** по test loss (PPL 19.12 против 17.30).

## Метод

* teacher: RetirBas 0.8 = RetirBas 0.6 + RetirBas 0.8 A–D; цель —
  арифметическое среднее softmax-вероятностей пяти моделей на train-окнах;
* student: RetirBas 0.6-архитектура, инициализация весами RetirBas 0.8 C (seed 45);
* loss: `0.8 * soft_CE(p_teacher, p_student) + 0.2 * CE(правильный_next_token)`;
* temperature 1.0, AdamW, `weight_decay=0.01`, `batch_size=38`, cosine LR,
  финальный этап: lr 1e-4, 80 эпох, лучший checkpoint на эпохе 69;
* обучение только на train-окнах (228), val — выбор checkpoint, test — финальная оценка.

Подробности и история этапов: `distillation_pipeline.json`, `distillation_result.json`.
Скрипт: `experiments/distill_ensemble.py`. Это одиночная модель: для запуска не
нужны пять forward-проходов, в отличие от ансамбля 0.8.

## Использование

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.9/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

В Yttrium она появится после обновления списка моделей (`⟳` в веб-интерфейсе или
`python yttrium.py list`).
