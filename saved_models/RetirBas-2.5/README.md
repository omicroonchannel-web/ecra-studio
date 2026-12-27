# RetirBas 2.5 — Studio-модель на расширенном корпусе

**RetirBas 2.5** — модель из завершённой Studio-задачи `aa8676d23bb2`,
обученная на пяти объединённых `.txt`:

`вфефыуеь (1).txt + Datasetum (1).txt + ungvar_text_ull_128kb.txt + datasetum_synthetic_v1.txt + datasetum_v4_mixed.txt`

Это отдельный бенчмарк по сравнению с 2.0: корпус больше, BPE-словарь другой
(969 против 798), архитектура — **1 слой** d=96 вместо 2 слоёв. Метрики ниже
лучше, но прямое сравнение с 2.0 не вполне строгое именно из-за другого
токенизатора и другого корпуса.

## Параметры

- Архитектура: ECRA **d=96, 1 слой**, `dropout=0.15`, `seq_len=128`;
- **188 355 параметров**;
- корпус: 615 910 символов, 111 символов алфавита, **213 990 токенов**;
- BPE: **969 токенов**, 858 merges, 2.8782 символа/токен;
- окна: **1337 train / 167 val / 167 test**;
- токены сплитов: 171 192 / 21 399 / 21 399.

## Обучение

- 200 эпох, 16 800 шагов, `batch_size=16`, `lr=3e-4`, `warmup_steps=100`;
- `weight_decay=0.01`, `grad_clip=1.0`, `patience=15`, `eval_every=100`, `seed=42`;
- early stopping не сработал: `stopped_early=False`;
- заняло **6697.9 с** (~111.6 мин) на CPU.

## Метрики

| Модель | Параметров | Vocab | Val loss | Test loss | Test PPL |
|---|---:|---:|---:|---:|---:|
| RetirBas 2.0 | 267 078 | 798 | 1.449360 | 1.469051 | 4.3451 |
| **RetirBas 2.5** | **188 355** | **969** | **1.278704** | **1.269917** | **3.5606** |

Дополнительно: `val_bits_per_token=1.8448`,
`test_bits_per_token=1.8321`,
`train_loss` последней записи = `0.9815`.

## Файлы

`best.pt`, `tokenizer.json`, `tokenized_ids.json`, `metrics.json`,
`training_result.json` (история эпох), `job_snapshot.json`, `version.json`, README.
Checkpoint содержит `model_name="RetirBas 2.5"`, `model_version="2.5"`.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-2.5/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```
