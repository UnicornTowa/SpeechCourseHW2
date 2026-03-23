# Assignment 2. ASR Decoding

### Task 1

Реализация greedy search получила 13.15% WER и 4.71% CER.

### Task 2

Для beam результаты получились следующие:

![beam](task_2.png)

Были протестированы beam_width={1,3,10,50}. 
Время на обработку закономерно увеличивается с ростом beam width. 
Метрики качества сначала снижаются, достигая минимума на beam width 10, а затем начинают расти. 
Наилучший результат по WER (12.89%) и CER (4.63%).

Результат при beam_width=1 аналогичен greedy search (что радует т.к. косвенно указывает на корректность реализации).
Тем не менее разница между различными запусками довольна мала и составляет десятые доли процента.

### Task 3

Greedy search оказался инвариантен к температуре, т.к. деление на положительные числа не меняет argmax последовательности.

![img.png](task_3.png)

### Task 4

Добавление Shallow Fusion к beam search (beam_width=3, reference WER 13%, CER 4.67%) позволяет поднять WER до 12.8% в лучшей конфигурации.
Для довольно широкого диапазона значений параметров WER/CER даже портятся, например при alpha=5 метрики проседают вполне существенно.
Среди оптимальных областей можно выделить alpha=1, beta=1 и alpha=0.05-0.1, beta=0.5.

![img.png](task_4.png)

### Task 5

Сравним лучшие конфигурации параметров alpha/beta для shallow fusion 3-gram модели с 4-gram моделью.

| Model  | Alpha | Beta | WER, % | CER, % |
|--------|-------|-----|--------|--------|
| 3-gram | 1     | 1   | 12.82  | 4.63   |
| 4-gram | 1     | 1   | 12.92  | 4.65   |
| 3-gram | 0.05  | 0.5 | 12.84  | 4.63   |
| 4-gram | 0.05  | 0.5 | 12.87  | 4.64   |
| 3-gram | 0.1   | 0.5 | 12.84  | 4.63   |
| 4-gram | 0.1   | 0.5 | 12.84  | 4.63   |

Несмотря на то, что 4-gram модель в 40000 раз больше 3-gram — никакого прироста метрик не наблюдается. 
Они в целом такие же, либо чуть-чуть хуже. Это говорит либо о том, что в данном замере разница в целом невелика, либо, 
что оптимальные параметры для 4-gram модели будут другими.

### Task 6

Для параметров lm rescore картина несколько отличается. Теперь оптимальная область одна и составляет alpha=0.01-0.5, beta=1-1.5.
При этом наилучшие значения метрик примерно такие же, как и ранее и составляют 12.9% WER и 4.63% CER.
Также следует отметить что в целом разница для различных параметров менее заметна, чем в случае shallow fusion

![img.png](task_6.png)

Логично предположить, что трех гипотез маловато, чтобы рескоринг давал заметное преимущество, так что я повторил замер 
для beam_width=10, немного ограничив область перебора.

![img.png](task_6_2.png)

Данный шаг позволил получить лучшие значения метрик 12.78% WER и 4.61% CER при alpha=1, beta=1.

Сравним вывод greedy, beam, shallow fusion и lm rescore на нескольких примерах (по CER):


*  REF:  a fellow who was shut up in prison for life might do it he said but not in a case like this
*  BEAM: a fellow who as shut up in prison for life might doit he said but not in a case like this
*  SF:   a fellow who as shut up in prison for life might do it he said but not in a case like this  ✓ improved
*  RS:   a fellow who as shut up in prison for life might do it he said but not in a case like this  ✓ improved

Языковая модель подсказала что между do и it должен быть пробел

*  REF:  and why did andy call mister gurr father
*  BEAM: and why did andy call mister gurfather
*  SF:   and why did andy call mister gur father ✓ improved
*  RS:   and why did andy call mister gur father ✓ improved

Слипшееся слово разделилось, но вторая r в слове gurr не появилась (и вряд ли могла бы таким способом учитывая что это какая-то редкая фамилия) 

*  REF:  that's right of course well armed
*  BEAM: that's right of course willamed
*  SF:   that's right of course will amed  ✓ improved
*  RS:   that's right of course will amed  ✓ improved

Модели поставили нужный пробел, но слова услышали не до конца. Кстати, WER бы тут наоборот ухудшился.

*  REF:  awkward bit o country sir six miles row before you can find a place to land
*  BEAM: alkward but a country sir six miles oro before you cand find a place to land
*  SF:   alkward but a country sir six miles or o before you cand find a place to land  ✗ degraded
*  RS:   alkward but a country sir six miles oro before you cand find a place to land  = unchanged

Тут из-за прелестей английского языка модели не расслышали слова как надо, и fusion даже запутался еще больше.

*  REF:  i dunno muttered dick and a man can't be sure
*  BEAM: i donknow muttered dick and im en can't be sure
*  SF:   i don know muttered dick and im en can't be sure    ✗ degraded
*  RS:   i donknow muttered dick and im en can't be sure     = unchanged

По dunno вообще тяжело судить об ошибках, т.к. одному богу известно как по беглому произношению отличить dunno от don't know. 
Мне кажется все модели справились с этим словом неплохо. Далее модели опять запутались, что вероятно, связано с акцентом или 
неудачным для моделей набором звуков - im явно встречается часто, с чем, вероятно, связана ошибка.

*  REF:  nevertheless at all adventures they rang the bells ad capitulum capitulantes
*  BEAM: nevertheless at all venters they rang the bells ad cap pitulum capitulantdes
*  SF:   nevertheless at all venters they rang the bells ad cap pitulum capitulandes  ✗ degraded
*  RS:   nevertheless at all venters they rang the bells ad cap pitulum capitulantdes  = unchanged

Тут все модели не справились со словом adventures и уж тем более не уловили латинскую грамматику по фразе из романа 16 века.

В целом, как мы помним, разница между beam и beam + lm довольно небольшая (десятые доли процентов на датасете из 200 семплов).
Поэтому, выделить какой-то четкий паттерн ошибок и их коррекций сложно.
Тем не менее можно заметить, что в отдельных случаях языковые модели позволяют разделить слова, которые сливались в одно, 
при использовании чистого beam search.

### Task 7

В качестве лучшей рассмотрим конфигурацию beam_width=10, alpha=1, beta=1.

| Method                         | LibriSpeech WER, % | LibriSpeech CER, %  | Earnings22 WER, %  | Earnings22 CER, %  |
|--------------------------------|------------------|---------------------|--------------------|--------------------|
| Greedy                         | 13.15            | 4.71                | 62.31              | 31.28              |
| Beam search                    | 12.89            | 4.63                | 62.36              | 31.19              |
| Beam + 3-gram (shallow fusion) | 12.80            | 4.60                | 62.64              | 31.11              |
| Beam + 3-gram (rescoring)      | 12.78            | 4.61                | 62.29              | 31.16              |

Метрики на финансовом датасете сильно деградируют. Помимо более сложной лексики, нельзя не отметить худшее качество аудио,
а также некоторые косяки в разметке (например ref: 'is around', fact: 'with around' или долгое 'a' в конце записи которого нет в разметке).

Что же касается прироста от lm моделей, то он и на libri был не слишком выразительным, так что ожидать от него чего-либо 
серьезного на данных со значительно более сложной лексикой не приходится. Фактически же в данном случае прироста от lm моделей
либо нет, либо он весьма незначителен.

Рассмотрим как на финансовых данных меняется WER в зависимости от температуры.

![img.png](task_7.png)

Отчетливо виден тренд на увеличение ошибки с ростом температуры (и ту же плоскую кривую для greedy).
Как подмечено в самом задании, модель финансовой речи особо не видела, поэтому когда мы сглаживаем распределение повышая температуру,
мы потенциально усиливаем пути, в которых модель и так не уверена, что приводит к росту ошибки. Понижение температуры в данном контексте 
дает обратный эффект. Тем не менее ошибки огромны во всех случаях.

### Task 8 

Натренировал :)

### Task 9

Сравним WER и CER для конфигурации beam_width=10, alpha=1, beta=1 для in/out of domain lm на обоих датасетах:

| Method                  | in-domain lm, WER, % | in-domain lm, CER, % | out-of-domain lm, WER, % | out-of-domain lm, CER, % |
|-------------------------|----------------------|----------------------|--------------------------|--------------------------|
| Beam-SF Earnings22      | 55.74                | 30.73                | 62.64                    | 31.11                    |
| Beam-Rescore Earnings22 | 59.66                | 30.92                | 62.29                    | 31.16                    |
| Beam-SF Libri           | 12.80                | 4.60                 | 14.55                    | 4.89                     |
| Beam-Rescore Libri      | 12.78                | 4.61                 | 13.48                    | 4.75                     |

Как было замечено ранее, метрики на earnings в разы хуже, что вероятно связано с тем, что акустическая модель
плохо справляется с такими данными.

In-domain ожидаемо показывает себя лучше, чем out-of-domain, что говорит о том, что языковая модель все-таки помогает,
если она обучена на сходных данных.

Также интересно как ведут себя метрики shallow fusion vs rescoring при прочих равных. На libri они примерно равны внутри домена
(rescore чуть лучше), а не в домене преимущество rescore усиливается. Вероятно, это связано с тем, что при rescore мы меньше 
полагаемся на более слабую (в контексте использования) языковую модель и не учитваем ее на каждом шаге декодирования.

Для eanings22 ситуация отличается. В out-of-domain случае языковая модель не помогает вовсе и, как было показано ранее,
метрики практически идентичны для разных методов декодирования (включая и greedy, и beam).
В случае же in-domain оба способа, использующих lm модель, дают ощутимое преимущество, однако преимущество shallow fusion сильнее.
Так как языковая модель хоть как-то понимает домен, а акустическая работает на нем довольно плохо, 
имеет смысл полагаться на lm на каждом шаге. 

![img.png](task_9.png)