# QA Strong — ECRA с усиленной свёрткой, SwiGLU и LayerScale

Статус: **обучение завершено** — 12 эпох с нуля
(`conv4_swiglu_v2`) + 10 эпох дообучения (`cont1` 1 эпоха +
`cont2_bucket` 9 эпох). Итог: по всем QA test-метрикам модель лучше
RetirBas 3.7.5, по raw-тексту — хуже (подробности ниже).

## Что изменено в архитектуре

| Улучшение | Было у 3.7.5 | Стало в QA Strong |
|---|---|---|
| Свёрточные ветви | kernels `3,5,9`, dilations `1,2,4` | **kernels `3,5,9,15`, dilations `1,2,4,8`** |
| Pointwise MLP | SiLU MLP: `pw2(SiLU(pw1(x)))` | **SwiGLU:** `pw2(SiLU(a) * b)` из одного `pw1(d → 2h)` |
| Residual-ветви | обычные `x + branch` | **LayerScale:** обучаемые per-channel `conv_scale`, `gru_scale` (init=1) |
| Параметров | 7 170 444 | **8 380 816** |

Новый 15-wide depthwise kernel с dilation 8 добавляет дальнобойную свёртку
(рецептивное поле до ~113 токенов на одну ветвь), SwiGLU даёт gated MLP
адаптацию, LayerScale позволяет каждому слою подстроить вклад conv/GRU.

Поддержка SwiGLU — опциональный флаг `swiglu` в `ECRAConfig`/`ECRABlock`
(по умолчанию `False`, поэтому старые checkpoint совместимы). LayerScale —
вариант `ECRA_MTP_RMSNormLayerScale`, `arch_variant="mtp_rmsnorm_layerscale"`.
Новый checkpoint может содержать `swiglu=true` в `model_config`; loader
передаёт флаг в модель.

## Данные

Все доступные датасеты, QA и non-QA:

- QA v1 train 556;
- QA v2 train 4664;
- QA v3 detailed train 1002;
- QA v4 simple train 1346;
- raw replay: original 934 окна + simple non-QA 1079 окон + новые
  **ungvar_text_ull_128kb** (train-сплит: 39 058 токенов / 305 окон) и
  **ungvar_dialogues_v1_54kb** (train-сплит: 19 371 токен / 151 окно) =
  **2469 окон**. Из новых данных взяты только train-сплиты, validation/test
  не используются в обучении.

На каждом шаге: QA-batch 32 (answer-only 4-head loss) + raw-batch 8
(4-head MTP loss). Validation — token-weighted QA mean + raw loss.

## Обучение

- **с нуля** (не warm-start), seed 42;
- d=384, 4 слоя, 4 MTP-головы, `seq_len=192`, `dropout=0.15`;
- **12 эпох**, 2844 шага; `lr=3e-4`, warmup 400, cosine до 5%;
- 4 потока CPU;
- артефакты: `runs/qa_strong/conv4_swiglu_v2/`;
- скрипт: `experiments/ungvar_qa_strong.py`.

## Оценка

После обучения: test F1/EM по QA v1–v4, answer NLL по всем QA, raw val/test
loss, статистика выученных `conv_scale/gru_scale`. Сравнение — с RetirBas
3.7.5 (QA v2 test F1 0.8736 / EM 0.4502) и с предыдущими меньшими моделями.

## Результат `conv4_swiglu_v2`

12 эпох, 2844 шага, best — последний шаг; early stopping не сработал;
8 380 816 параметров. Итоговые test-метрики:

| Test | RetirBas 3.7.5 | QA Strong |
|---|---:|---:|
| QA v1 F1 / EM | **0.7425 / 0.1515** | 0.7321 / **0.2121** |
| QA v2 F1 / EM | **0.8736 / 0.4502** | 0.8490 / 0.3385 |
| QA v3 detailed F1 / EM | 0.5719 / 0 | **0.6164 / 0** |
| QA v4 simple F1 / EM | **0.8299 / 0.4359** | 0.8196 / 0.3910 |

Answer NLL v1/v2/v3/v4: `0.55853 / 0.24436 / 0.59298 / 0.18372`.
Raw val/test loss: `1.96149 / 2.01091` (у 3.7.5 — `1.64144 / 1.67892`).

**Вывод:** архитектурные изменения не дали общего выигрыша при обучении с
нуля за 12 эпох. Улучшились только QA v3 F1 (0.5719 → 0.6164) и QA v1 EM
(0.1515 → 0.2121); F1 v1, обе метрики v2/v4 и raw заметно хуже 3.7.5.
Часть отставания может быть из-за cold-start против warm-start 3.7.5;
проверка требует дообучения/дольшего обучения или сравнения с 3.7.

LayerScale инициализировался единицами и выучил небольшие поправки:
средние conv-масштабы по блокам 0.984 / 0.951 / 0.962 / 0.974,
GRU-масштабы 1.038 / 1.053 / 1.055 / 1.092.
Чекпоинт: `runs/qa_strong/conv4_swiglu_v2/best.pt`; результат:
`experiments/ungvar_qa_strong_result.json`. Промежуточный чекпоинт; финальная
версия после продолжения сохранена как **RetirBas 3.9** (см. конец документа).

## Продолжение (10 эпох)

Запущено дообучение `runs/qa_strong/conv4_swiglu_v2_cont1` из
`runs/qa_strong/conv4_swiglu_v2/best.pt`: те же все QA v1–v4 и все non-QA
данные, **10 эпох** (2370 шагов), новый cosine-цикл `lr=1e-4`, warmup 200,
QA-batch 32, raw-batch 8. Стартовые validation NLL совпадают с итогом
предыдущего запуска: QA v1 0.3530, QA v2 0.2367, QA v3 0.5617, QA v4 0.1786,
raw 1.9615.

### Ускорение: length-bucketed QA batches

В `experiments/ungvar_qa_strong.py` добавлены `--length-bucketed` и
`--bucket-width 16`. Примеры QA группируются по длине (перемешивание внутри
бакета), набираются в обычные батчи по 32 и порядок батчей перемешивается
каждую эпоху. Каждый train-пример посещается ровно один раз за эпоху; меняется
только порядок и состав батчей.

Замер по train-выборке (7568 пар, `bucket-width=16`, QA-batch=32):
случайные батчи дают **1 137 840** padded token/epoch, bucketed — **373 184**
(в **3,05 раза меньше**). Первые 10 шагов нового запуска прошли за 51,2 с
против 85,4 с до ускорения (≈**1,67×** по wall-time на этом коротком замере).

Остановленный `cont1` дошёл до эпохи 1 (шаг237), сохранён
`conv4_swiglu_v2_cont1/best.pt`. Без потери этого прогресса обучение
перезапущено как `conv4_swiglu_v2_cont2_bucket` из него на оставшиеся
**9 эпох** (2133 шага, тот же `lr=1e-4`). Системный сон/простои по-прежнему
могут останавливать обучение; bucketing ускоряет только активное CPU-время.

## Итог после +10 эпох

Лучший чекпоинт — последний, шаг 2133. Итоговые test-метрики:

| Test | RetirBas 3.7.5 | QA Strong +10 эпох | Изменение |
|---|---:|---:|---:|
| QA v1 F1 / EM | 0.7425 / 0.1515 | **0.7775 / 0.3030** (20/66) | +0.0350 / +15.15 п.п. |
| QA v2 F1 / EM | 0.8736 / 0.4502 | **0.8867 / 0.4948** (288/582) | +0.0131 / +4.47 п.п. |
| QA v3 detailed F1 / EM | 0.5719 / 0 | **0.6765 / 0** | +0.1047 |
| QA v4 simple F1 / EM | 0.8299 / 0.4359 | **0.8716 / 0.5449** (85/156) | +0.0416 / +10.90 п.п. |

QA test answer NLL v1/v2/v3/v4: `0.48987 / 0.17112 / 0.49552 / 0.10788`
(у 3.7.5 — `0.53928 / 0.19810 / 0.57776 / 0.15822`).
**Все QA-метрики улучшены.**

Raw val/test loss: `1.78044 / 1.80519` (у 3.7.5 — `1.64144 / 1.67892`), то
есть raw ухудшился. Общий selection loss (QA mean + raw) —
**2.0599 против 1.9760**, поэтому по старой суммарной цели модель всё ещё
хуже; но как QA-модель она стала лучшей. Параметров 8 380 816 против
7 170 444 у 3.7.5.

Финальный чекпоинт:
`runs/qa_strong/conv4_swiglu_v2_cont2_bucket/best.pt`;
результат: `experiments/ungvar_qa_strong_cont2_result.json`.
Сохранён как **RetirBas 3.9**: `saved_models/RetirBas-3.9/` и
`saved_models/RetirBas-3.9.zip`, доступен в Yttrium. LayerScale после дообучения:
conv-means по блокам 0.981 / 0.945 / 0.957 / 0.968; GRU-means
1.041 / 1.061 / 1.069 / 1.120.
