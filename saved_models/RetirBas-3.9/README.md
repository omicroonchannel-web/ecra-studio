# RetirBas 3.9 — QA Strong (SwiGLU + conv15 + LayerScale)

**RetirBas 3.9** — лучшая QA-модель проекта по test F1/EM. Обучена **с нуля**
(не warm-start): 12 эпох `conv4_swiglu_v2`, затем 10 эпох продолжения
(`cont1` 1 эпоха + length-bucketed `cont2_bucket` 9 эпох).

## Архитектура

- `ECRA_MTP_RMSNormLayerScale`: **d=384, 4 слоя, 4 MTP-головы**, RMSNorm,
  dropout 0.15, `seq_len=192`, **8 380 816 параметров**;
- расширенная свёртка: kernels `3,5,9,15`, dilations `1,2,4,8`;
- SwiGLU gated pointwise MLP вместо SiLU MLP;
- LayerScale: обучаемые conv/GRU residual scales (инициализация 1);
- токенизатор RetirBas 2.0, vocab798.

## Данные

- QA v1 train 556; QA v2 train 4664; QA v3 detailed train 1002;
  QA v4 simple train 1346 — всего **7568 QA-пар**;
- raw replay **2469 окон**: 934 original + 1079 simple non-QA + 305
  `ungvar_text_ull_128kb` train + 151 `ungvar_dialogues_v1_54kb` train.
- QA-batch 32, raw-batch 8; QA answer-only loss по 4 MTP-головам + raw MTP;
- суммарно 22 эпохи, **5214 шагов**: 2844 (база) + 237 + 2133 (продолжение).
  Последнее продолжение использовало length-bucketed QA batches (в 3.05 раза
  меньше padding по числу токенов).

## Test-метрики

| Датасет | F1 | EM | answer NLL |
|---|---:|---:|---:|
| QA v1 | **0.7775** | **0.3030** | 0.48987 |
| QA v2 | **0.8867** | **0.4948** | 0.17112 |
| QA v3 detailed | **0.6765** | 0.0000 | 0.49552 |
| QA v4 simple | **0.8716** | **0.5449** | 0.10788 |

Validation answer NLL v1/v2/v3/v4: `0.27869 / 0.16721 / 0.45969 / 0.10794`.
Raw LM loss val/test: `1.78044 / 1.80519`.

**Сравнение с RetirBas 3.7.5:** test F1/EM вырос на всех QA-датасетах
(v1 +0.0350 F1 / +15.15 п.п. EM; v2 +0.0131 / +4.47 п.п.; v3 +0.1047 F1;
v4 +0.0416 / +10.90 п.п.). Все QA answer NLL ниже. Но raw-текст хуже
(`1.7804/1.8052` против `1.64144/1.67892`),
поэтому общий selection loss `2.0599` против
`1.9760` у 3.7.5. **QA-модель лучше, общая LM-цель — хуже.**

## Использование

В Yttrium выбери **RetirBas 3.9** (QA-режим, поля «Контекст» и «Вопрос»).
CLI:

```powershell
python experiments/ungvar_qa_ask.py --checkpoint saved_models/RetirBas-3.9/best.pt --id qa2-00002
```

Файлы: `best.pt`, `tokenizer.json`, `version.json`, `metrics.json`,
`training_result.json`, `stage1_result.json`, `predictions.jsonl`, README.
