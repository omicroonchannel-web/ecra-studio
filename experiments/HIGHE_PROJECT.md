# HighE — предельный Extreme Conv

**HighE** — новый эксперимент: максимально «конволюционная» ECRA. Без GRU,
с двумя большими мультимасштабными свёрточными стадиями в каждом блоке и с
полноконтекстным causal-ядром 193 на окне 192 токена.

## архитектура

`ECRA_HighE` (`ecra/highe.py`) = MTP-интерфейс ECRA + 6 блоков HighE, в каждом
**две** residual-стадии:

- **Stage A — local/dilated bank**: depthwise causal conv
  kernels `(3, 5, 9, 17, 33)`, dilations `(1, 2, 4, 8, 16)`;
- **Stage B — global/full-context bank**: kernels `(65, 129, 193)`, dilation 1.
  Ядро **193** при окне 192 видит весь доступный прошлый контекст;
- в каждой стадии: RMSNorm → мягкое смешивание всех свёрток через обучаемый
  `gate` → SwiGLU pointwise MLP (`pw_hidden_mult=2`) → LayerScale → residual;
- **GRU отсутствует полностью**, осталась чистая свёрточная сеть;
- 4 MTP-головы, d=384, `seq_len=192`, dropout 0.15;
- **12 939 696 параметров** (для сравнения: RetirBas 3.9 — 8 380 816; здесь
  ровно 12 свёрточных стадий = 2 × 6).

HighE реализует интерфейс `forward_all_heads`, поэтому обучается тем же
скриптом, что и QA Strong. Модель работает в полном окне, без потокового
кэша (огромные ядра не хранят conv-tail states).

## обучение

Запущено **с нуля** в `runs/highe/highe_v1`:

- все QA v1–v4: **7568 train-пар**;
- raw replay **2469 окон**: original 934 + simple non-QA 1535
  (включая train-сплиты `ungvar_text_ull_128kb` и `ungvar_dialogues_v1_54kb`);
- 12 эпох, 2844 шага, `lr=3e-4`, warmup 400, cosine до 5%, dropout 0.15,
  QA-batch 32, raw-batch 8, **length-bucketed** QA batches (bucket 16), seed 42;
- старт случайный; initial eval ≈6.9 по всем QA и raw (sel 13.83).

```powershell
python experiments\ungvar_qa_strong.py --arch highe --out runs\highe\highe_v1 `
  --epochs 12 --qa-batch-size 32 --raw-batch-size 8 --length-bucketed --bucket-width 16 `
  --d 384 --layers 6 --heads 4 --kernels 3 5 9 17 33 65 129 193 `
  --dilations 1 2 4 8 16 1 1 1 --swiglu --dropout 0.15 `
  --lr 3e-4 --warmup-steps 400 --min-lr-ratio 0.05 --eval-every 200 `
  --patience 10 --min-delta 1e-4 --seed 42 --threads 4
```

Проверено: загрузка через `load_model_from_checkpoint`
(`arch_variant="highe"`), наличие 12 свёрточных стадий и 0 GRU-параметров,
работа `forward_all_heads`, совпадение числа параметров.

Статус: **обучение идёт**. Первые 10 шагов заняли ~191 с (≈19 с/шаг на CPU) —
HighE специально гораздо тяжелее предыдущих моделей. Результатов валидации
пока нет; после обучения сравнить QA test F1/EM и raw с 3.9.
