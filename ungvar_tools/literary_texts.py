# -*- coding: utf-8 -*-
"""Curated original Ungvar texts written for the synthetic corpus v1.

Every text is new: none of the pieces repeats a text of Datasetum v3 or of
the Google Doc ``Унгварские произведения``.  The texts intentionally cover
several registers: dialogue, fable, legend, song/poem, letter, school
dialogue, city notice and a short law code.
"""

LITERARY_TEXTS = [
    {
        "id": "lit-001",
        "genre": "dialogue",
        "title": "Ta aen lĺa tapkret",
        "ru_title": "Я на рынке",
        "body": '''Yniz ta aen veks tapkret cutrictiolloal luns ta aen unx zylaen amos novuriolloal.

— Lotatuna, zylaen amos! Buffs lumiol?
— Lotatuna! Xelosnj lumiol. Aen unx jablokinozj luns begene sindètotasiol.
— Ta aen unx tarmar luns xerjbać gajatotasiol. Lĺa òlj rjaro xelosnj jemnawhnoh lumiol?
— Xie! Aen setek lĺa òlj jemnawhnoh jemosiol.
— Hans ta bul veks jemnawhnoh cutrictiolkip.
— Xie. Aen unx oqu jemosiolkip.
— Aen unx sow luns ridza jemosiolkip. Tanam, zylaen amos!
— Tanam! Ćunol!''',
        "ru": '''Вчера я пошёл на рынок и увидел своего друга.

— Привет, мой друг! Как дела?
— Привет! Хорошо. Я покупаю яблоки и ячменный хлеб.
— А я хочу пирог и сок. В том месте есть хорошая харчевня?
— Да! Я часто ем в той харчевне.
— Тогда мы пойдём в харчевню.
— Да. Я буду есть суп.
— А я буду есть рыбу и рис. Спасибо, мой друг!
— Спасибо! Пока!''',
    },
    {
        "id": "lit-002",
        "genre": "fable",
        "title": "Akesćet luns Tnyba",
        "ru_title": "Волк и заяц",
        "body": '''Ta Akesćet lĺa ulawhnoh luminiolloal luns abej lumiolloal. Ta ger unx Tnyba novuriolloal. Ta Tnyba unx xerj luns sće lumejeiolloal.

Ta Akesćet veks Tnyba veletiolloal:
— Ću naenu veks aen ifcutiijkip luns veks aen unx zylnaenu jemna sataquiijkip!

Ta Tnyba veksvojiolloal:
— Niel! Aen unx zylaen jemna veks naenu niel sataquiolkip.

Ta Tnyba veks zylger harajhy cutculjiolloal. Ta Akesćet unx Tnyba niel diègariolloal. Ger lĺa ulawhnoh uleĝi abej lumiolloal.''',
        "ru": '''Волк жил в лесу и был голоден. Он увидел Зайца. У Зайца были вода и зерно.

Волк сказал Зайцу:
— Приди ко мне и дай мне свою еду!

Заяц ответил:
— Нет! Я не дам тебе свою еду.

Заяц побежал к своей норе. Волк не поймал Зайца. Он остался в лесу только голодным.''',
    },
    {
        "id": "lit-003",
        "genre": "legend",
        "title": "Lomvo lĺa Ĩwa",
        "ru_title": "Предание об Иве",
        "body": '''Lĺa olod losar ta Ĩwa niel lumiolloal. Lĺa òlj rjaro ta ĝeralinozj unx keĺtir dut lumejeiolloal. Lĺa bere ta utts unx klos nopul aenènovuriolloal. Ta ger unx xerj luns sće veks òlj rjaro sataquiolloal. Luns lĺa òlj vaĺpao ta Ĩwa novakiolloal! Ta xerj lĺa drisalde cutrictiolloal. Lĺa enom ta xerj veks cutxerj jakrasiolloal.''',
        "ru": '''В древние времена реки Ивы не было. В той земле князья владели северной землёй. Однажды кто-то почувствовал большой страх. Он дал воду и зерно тому месту. И в тот день Ива появилась! Вода пошла в пустыню. После вода стала рекой.''',
    },
    {
        "id": "lit-004",
        "genre": "poem",
        "title": "Xa luns Ret",
        "ru_title": "Свет и ночь",
        "body": '''Ta xaks lĺa reun xasiol.
Ta xaks unx zylbul dut rejiol.
Ta ret or poĺa ifcutiol.
Ta ret veks bul unx zylbul sak sataquiol.

Lĺa ret ta oteninozj xasiol.
Lĺa ret ta bul unx bafalj lumejeiol.
Ta bul unx zylaen amos lumbasiol.
Ta bul unx zylaen dut gajausisiol.

Niel ùlùs! Niel kje!
Ta bul unx luvum lumejeiol.
Ta xaks akaz novakiolloal.
Ta bul unx zylbul xalos uhharsiol.''',
        "ru": '''Солнце светит в небе.
Солнце греет нашу землю.
Ночь приходит издалека.
Ночь даёт нам сон.

Ночью светят звёзды.
Ночью у нас есть счастье.
Мы помним нашего друга.
Мы любим нашу землю.

Нет страха! Нет грусти!
У нас есть жизнь.
Солнце снова появилось.
Мы ждём наш день.''',
    },
    {
        "id": "lit-005",
        "genre": "letter",
        "title": "Vojlita veks zylaen amos",
        "ru_title": "Письмо моему другу",
        "body": '''Lotatuna, zylaen amos!

Aen lĺa baskret lumiol. Lomlosis ta ofu unx nakaèprj luns lita sataqubasiol. Aen unx nobo loum sindètotasiolloal. Bede - xelosnj loum! Aen unx naenu lumbasiol.

Erwhovenlos ta aen veks kret ifcutiolkip. Lĺa hans ta bul veks ulawhnoh sùl cut gajatotasiol.

Ću naenu unx zylnaenu nota notalitisiijkip luns veks aen ifcutiijkip!

Ćunol,
zylaen amos''',
        "ru": '''Привет, мой друг!

Я в школе. Сегодня учитель преподаёт литературу и письменность. Я купил новую книгу. Это хорошая книга! Я помню тебя.

Завтра я приду домой. Тогда мы захотим пойти в лес.

Напиши в свою тетрадь и приходи ко мне!

Пока,
твой друг''',
    },
    {
        "id": "lit-006",
        "genre": "dialogue",
        "title": "Ta ofu luns ta fars’ar",
        "ru_title": "Учитель и ученик",
        "body": '''Ta ofu luns ta fars’ar lĺa baskret lumiolloal.

— Lotatuna, zylaen ofu!
— Lotatuna, zylaen fars’ar! Buffs lumiol?
— Xelosnj lumiol, tanam. Aen lomlosis unx birr no nobo bas novèbasiolloal.
— Ta naenu lomlosis unx zels novèbasiolloal?
— Aen unx nobo klosvoj luns olod lomval novèbasiolloal.
— Xelosnj! Ta bas - galehh klos niq.
— Xie, zylaen ofu. Aen unx bas gajausisiol.
— Ta naenu erwhovenlos unx zels sùl kùl gajatotasiol?
— Aen unx nakaèprj sùl vojlitis gajatotasiol.
— Xelosnj! Ćunol!
— Ćunol!''',
        "ru": '''Учитель и ученик были в школе.

— Здравствуй, мой учитель!
— Здравствуй, мой ученик! Как дела?
— Хорошо, спасибо. Сегодня я узнал много нового знания.
— Что ты сегодня узнал?
— Я узнал новую песню и древнюю историю.
— Хорошо! Знание — величайшее богатство.
— Да, мой учитель. Я люблю знание.
— Что ты хочешь делать завтра?
— Я хочу читать литературу.
— Хорошо! Пока!
— Пока!''',
    },
    {
        "id": "lit-007",
        "genre": "city_notice",
        "title": "Noborot lĺa Zena",
        "ru_title": "Праздник в Зене",
        "body": '''Lomlosis ta ćeaćo no Zena unx noborot wacasiol. Ta whnoh - mmop luns lakasar. Lĺa tapkret ta birr ćećèinozj gaafiol. Ta estininozj unx begene, jablokinozj luns xilokinozj lumejeiolloal. Ta naratinozj unx klosvoj frùksiol luns ta curetinozj unx tarmarinozj jemosiol.

Ta skahqer veletiol: "Ta bul unx zylbul whnoh gajausisiolhiew!" Hans ta bahq ćeaćo veletiol: "Xie!"''',
        "ru": '''Сегодня народ Зены празднует праздник. Город красивый и оживлённый. На рынке стоит много людей. У торговцев были ячменный хлеб, яблоки и товары. Дети поют песню, а женщины едят пироги.

Царь говорит: «Мы будем вечно любить наш город!» Тогда весь народ говорит: «Да!»''',
    },
    {
        "id": "lit-008",
        "genre": "law",
        "title": "ARIKAD NO ONĆITA",
        "ru_title": "Заповеди общины",
        "body": '''Olalo 1. Ću naenu unx zylnaenu onćita tatuiijkip!
Olalo 2. Ću naenu veks ćećèinozj mratos’iijkip!
Olalo 3. Ću naenu unx zylnaenu bafata luns barata lumbasiijkip!
Olalo 4. Niel nanjaasiijkip!
Olalo 5. Niel caarfaciijkip!
Olalo 6. Ću naenu unx zylnaenu hars orcetiijkip!
Olalo 7. Ću naenu veks abej ćećèinozj unx jemna sataquiijkip!
Olalo 8. Ću naenu unx zylnaenu bas veks naratinozj sataquiijkip!
Olalo 9. Ću naenu unx zylnaenu dut luns ćeaćo gajausisiijkip!
Olalo 10. Ću naenu lĺa bahq losar xelosnj lumiijkip!''',
        "ru": '''Заповедь 1. Храни свою общину!
Заповедь 2. Помогай людям!
Заповедь 3. Помни своих мать и отца!
Заповедь 4. Не лги!
Заповедь 5. Не кради!
Заповедь 6. Защищай свой дом!
Заповедь 7. Давай еду голодным людям!
Заповедь 8. Давай детям своё знание!
Заповедь 9. Люби свою землю и свой народ!
Заповедь 10. Будь всегда хорошим!''',
    },
]
