# Ungvar Synthetic v1 — синтетический корпус для ECRA

Датасет создан 2026-12-24 по материалам:

* `ungvar_reference/slovar_ungvar.txt` — словарь Ùngwhar Voj;
* `ungvar_reference/ungvar_table.csv` — таблица «Язык Унгвар» (грамматика,
  числительные, примеры);
* `ungvar_reference/ull.txt` — «Унгварские произведения» (ÙLL);
* `ungvar_reference/datasetum_v3_decoded.txt` — Datasetum v3, декодированный
  из `saved_models/RetirBas-1.6/tokenized_ids.json` (совпадает с исходным
  `Datasetum (1).txt` по SHA-256).

## Файлы

| Файл | Что это |
|---|---|
| `datasetum_synthetic_v1.txt` | основной готовый корпус для ECRA: 144,965 символов, UTF-8, без BOM, записи перемешаны (см. ниже) |
| `datasetum_synthetic_v1.jsonl` | 3485 записей с `id`, `section`, `text` и метаданными; у 8 авторских текстов есть русский перевод |
| `datasetum_v4_mixed.txt` | *необязательный* вариант: Datasetum v3 (115 произведений) + synthetic v1, перемешано целыми произведениями/записями; 208,750 символов |
| `stats.json` | статистика, проверки, хеши |
| `preview.md` | образцы по разделам |

## Состав

* **8 авторских оригинальных текстов** (`literary`): диалог на рынке, басня
  «Akesćet luns Tnyba», предание «Lomvo lĺa Ĩwa», стихотворение «Xa luns Ret»,
  письмо другу, диалог учителя и ученика, городская заметка, свод «ARIKAD NO ONĆITA».
* **Шаблонно-грамматические данные** (около 3477 записей):
  * `transitive` — переходные предложения (16 глаголов: `vojlitis`, `notalitis`,
    `novur`, `gajausis`, `novèbas`, `jemos`, `moros`, `totas`, `tatu`, `brajun`,
    `orcet`, `litoj`, `xeruse`, `ylym`, `xelvoj`, `gajatotas`);
  * `ditransitive` — `sataqu` с дативом `veks` и аккузативом `unx`;
  * `imperative` / `imperative_negative` — `ću … -iijkip`, `Niel … -iijkip`;
  * `locative` — `lĺa` (место), `veks` (направление), `or` (источник);
  * `possession` — `unx … lumeje-`;
  * `nominal` — именные предложения с тире;
  * `question` — общие вопросы и вопросы с `zels`, `utts`, `rjers`, `guj`, `ĝo`;
  * `conditional` — `Hatan … -nion`;
  * `sul_infinitive` — `sùl` + инфинитив + `gajatotas` / `ferstas`;
  * `numbers` — числительные las, bunt, nint, nintlunslas, messe, lurnu, lurnulunslas, giapso, dys, vorx, qarat, unus, apsar, opesia, gesas, ineds, ljexy с исчисляемыми существительными;
  * `pronoun_object` — личные местоимения в роли дополнения и `veks … mratos’`.

## Грамматика, которую покрывает генератор

* SOV: `ta SUBJ … unx OBJ … veks RECIPIENT … V`.
* Падежные ганглы: `ta`, `unx`, `veks`, `lĺa`, `or`, `no` (в рукописных текстах),
  `ću`, `sùl`.
* Порядок аффиксов глагола: корень + наклонение (`iol`, `nion`, `iij`) + время
  (`loal`, `mojr`, `hiew`, `kip`; настоящее — нулевой суффикс).
* Множественное число `-inozj` и исключения `loum → leminozj`, `mamok → mameti`.
* Притяжательные `zyl-` + местоимение (`zylaen`, `zylnaenu`, `zylger`, `zylan`,
  `zylbul`, `zylbededo`).
* Отрицание `niel` перед финитным глаголом; вопросы оформляются знаком `?`
  и/или словами `zels`, `utts`, `rjers`, `guj`, `ĝo`.

## Почему записи перемешаны

ECRA (`ecra/training.py`, `split_contiguous`) режет поток токенов на
непрерывные блоки 80/10/10. Если сгруппировать данные по разделам, val/test
получатся нерепрезентативными. Поэтому основной `datasetum_synthetic_v1.txt`
состоит из тех же 3485 записей, но в детерминированно перемешанном
порядке (seed 20261325). JSONL сохраняет исходный порядок и разделы.

## Проверки

* орфография: **0 неизвестных словоформ** по словарю
  из словаря, таблицы, ÙLL и Datasetum v3 (с учётом регулярных форм множественного
  числа и финитных глаголов);
* дубликатов записей: **0**;
* символов вне алфавита Datasetum v3: **0**;
* BPE RetirBas 1.6 кодирует новый корпус без ошибок: 77,830 токенов,
  обратимость `decode(encode(text)) == text`: **True**;
* токенов в старом Datasetum v3 — 37,454; при 80/10/10 из
  synthetic v1 выходит ≈ 62,264 / 7,783 / 7,783 токенов.

Подробности и перекрытие n-грамм с исходным корпусом — в `stats.json`.

## Как использовать в ECRA

```powershell
# только синтетика (BPE обучится заново на этом файле)
python train_bpe.py --input ungvar_synthetic/datasetum_synthetic_v1.txt --out runs/ungvar_synth_v1

# либо расширенный корпус v3 + synthetic v1
python train_bpe.py --input ungvar_synthetic/datasetum_v4_mixed.txt --out runs/ungvar_v4
```

Или загрузить `datasetum_synthetic_v1.txt` в ECRA Studio как `.txt`.

## Ограничения

* Шаблонные блоки — это учебные предложения, а не связные литературные
  произведения; главная ценность — вариативность лексики, морфологии и падежных
  моделей. 8 авторских текстов дают связную речь и диалоги.
* Источники содержат варианты написания и опечатки; генератор нормализован
  к формам словаря/таблицы, апострофы в корпусе — типографские `’` (как в
  словаре для `fars’ar`, `mratos’`, `s’i`, `bors’`).
* Это не переводческий корпус: русских переводов для шаблонных предложений нет
  (они понятны из соответствующих разделов и словаря). В JSONL переведены только
  8 авторских текстов.
