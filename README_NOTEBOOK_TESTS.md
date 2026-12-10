# FNBM 0.2.0rc2 — тести на основі ноутбуків

Каталог tests/notebook_cases містить дев'ять Python-модулів із постановками задач
та незалежними BVP-функціями, параметризовані тести, збережені контрольні
дані для одного представника кожного ноутбука. Colab, Jupyter, графіки,
встановлення з GitHub та автоматичні багатостадійні перебори не потрібні.

## Встановлення (Linux / Xubuntu)

```bash
conda create -n fnbm-tests python=3.11 -y
conda activate fnbm-tests
python -m pip install -e '.[test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Виконувати з кореня репозиторію. Для CPU-only PyTorch за потреби
попередньо встановіть відповідний CPU wheel PyTorch.

## Запуск

```bash
python -m pytest tests/notebook_cases/test_physics.py -v
python -m pytest tests/notebook_cases/test_physics.py -k '7_2' -v
python -m pytest tests/notebook_cases -m 'regression and not bvp' -v
python -m pytest tests/notebook_cases -m integration -v
python -m pytest tests/notebook_cases -m bvp -v
python -m pytest tests -v
python -m pytest tests/notebook_cases --collect-only -q
```

HTML-звіт:

```bash
python -m pip install pytest-html
mkdir -p reports
python -m pytest tests/notebook_cases -v --html=reports/notebooks.html --self-contained-html
```

XML: `python -m pytest tests/notebook_cases --junitxml=notebooks.xml`.
Для зупинки після першої помилки додайте `-x`, для детального traceback
`--tb=long`, для часу виконання `--durations=10`.

## Критерії

- 79 фізичних конфігурацій: 4 параметризовані перевірки кожної (316),
  плюс 8 перевірок матеріалу, кільця та початкового наближення.
- 9 тестів відновлення збереженого розв'язку, 9 нових розрахунків першого
  додатного навантаження, 9 незалежних BVP-порівнянь.
- Для ponding нульове значення параметра навантаження не означає
  відсутності початкового тиску gammaP: тест враховує ненульову R2.
- Для RFG перевіряється похідна матеріальних характеристик центральною
  різницею та інтеграл згладженої реакції кільця.
- Для регресії: прогини та інші спостережувані величини 1e-5 relative,
  1e-8 absolute; RMS 2% relative, 1e-8 absolute; BC за конфігурацією.
- Для нового розрахунку: прогин 5% relative, 1e-4 absolute; для BVP
  10% relative, 1e-3 absolute. Це попередні інженерні допуски,
  не доведені оцінки похибки. Не послаблювати автоматично при падінні.
- Дані 3.1, 3.2, 4 збережені rc1, решта rc2; перевірка rc1 на rc2
  є також перевіркою сумісності. Метадані джерел збережені.
- Не відтворюються всі етапи AutoSequential, seed sweep, row-policy
  sweep та повні криві навантаження з нуля. BVP і нові розрахунки
  виконуються для одного представника на задачу. Це не повна валідація
  наукових результатів статей.

Для задачі 5 BVP отримує навантаження у нормуванні `physics.normalization`; при `Mh_over_D` параметр FNBM множиться на h/a. Використовуються 20 приростів від нуля.
