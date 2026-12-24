# RetirBas 2.0 — модель на объединённом корпусе

**RetirBas 2.0** — новая модель из Studio-задачи `fe3e68ea8d60`, обученная на
трёх объединённых `.txt`:

`вфефыуеь (1).txt + datasetum_synthetic_v1.txt + datasetum_v4_mixed.txt`

Это **новый, более крупный корпус** и новый BPE-словарь, поэтому метрики 2.0
нельзя напрямую сравнивать с RetirBas 1.5/1.6/1.7: у них был другой корпус
(36.5–36.8 тыс. токенов) и словарь 266, а здесь 149 522 токена и словарь 798.

## Параметры

- Архитектура: ECRA **d=96, 2 слоя**, `dropout=0.15`, `seq_len=128`;
- **267 078 параметров**;
- корпус: 421 011 символов, 111 символов алфавита, 149 522 токена;
- BPE: 798 токенов, 687 merges, 2.8157 символа/токен;
- окна: 934 train / 116 val / 116 test; сплит 119 617 / 14 952 / 14 953 токена.

## Обучение

- 285 эпох, 8550 шагов, `batch_size=32`, `lr=3e-4`, `warmup_steps=100`;
- `weight_decay=0.01`, `grad_clip=1.0`, `patience=15`, `eval_every=100`, `seed=42`;
- early stopping не сработал: `stopped_early=False`;
- заняло **6700.2 с** (~111.7 мин) на CPU.

## Метрики

| Модель | Val loss | Test loss | Test PPL |
|---|---:|---:|---:|
| **RetirBas 2.0** | **1.449360** | **1.469051** | **4.3451** |

Дополнительно: `val_bits_per_token=2.0910`,
`test_bits_per_token=2.1194`,
`train_loss` последней записи = `1.1757`.

**Переобучения не видно:** val снижался до последнего шага (best checkpoint — шаг 8550),
разрыв train–val держался около 0.27 и не увеличивался, test loss лишь на 0.0197
выше val.

**Сравнение со старыми версиями:** эти цифры выглядят намного лучше (val 1.449 против
~3 у старых моделей), но это **другой корпус и другой словарь**, поэтому прямой
сравнительной таблицы рейтинга здесь нет — 2.0 относится к отдельному бенчмарку.

## Файлы

`best.pt`, `tokenizer.json`, `tokenized_ids.json`, `metrics.json`,
`training_result.json` (история эпох), `job_snapshot.json`, `version.json`, README.
Checkpoint содержит `model_name="RetirBas 2.0"`, `model_version="2.0"`.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-2.0/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```
