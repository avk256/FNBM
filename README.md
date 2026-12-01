# FNBM 0.2.0rc1 — Fixed Neural Basis Method

Універсальне CPU-ядро для одновимірних лінійних і нелінійних крайових задач та змішаних систем ODE. Параметри нейронного словника фіксовані; обчислюються коефіцієнти базису. Версія є кандидатом v0.2.0; повна верифікація дев'яти задач пластин ще не виконана. Див. REQUIREMENTS_STATUS.md.

## Локальне оновлення (Linux, Conda)

Розпакуйте ZIP в окремий каталог, не перезаписуючи попередню версію до перевірки.

```bash
unzip FNBM_v0.2.0rc1.zip
cd FNBM_v0.2.0rc1
conda activate fnbm
python -m pip install -e '.[test]'
python -m pip check
python -c 'import fnbm; print(fnbm.__version__, fnbm.__file__)'
```

Очікувана версія: `0.2.0rc1`; шлях імпорту має вести до `src/fnbm` нового каталогу. Якщо старе середовище працювало, PyTorch перевстановлювати не потрібно. Для нового незалежного середовища:

```bash
conda env create -n fnbm020 -f environment.yml
conda activate fnbm020
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
```

## Тестування

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest tests/test_fnbm.py -v
python -m pytest tests/test_v020.py -v
python -m pytest -v --junitxml=test-report.xml
```

Швидкі тести: `python -m pytest -q -m 'not integration'`. Інтеграційні: `python -m pytest -q -m integration`. Звіт попередньої версії збережено як `test-report-v010.xml`; новий фактичний звіт — `test-report.xml`, текстовий — `TEST_RESULTS.txt`. 18 попереджень PyTorch щодо `torch.jit.script` у перевіреному середовищі не приховано. Сумісність із Conda Python 3.11 треба перевірити локально; фактичний тест виконано на Python 3.13.5.

## Короткий API

```python
from fnbm import FNBM, FNBMConfig, FNBMBratu, FNBMAdapter, AdaptationPlan
cfg = FNBMConfig(corrector_method='damped_gauss_newton', continuation='secant')
solver = FNBM(FNBMBratu(), cfg)
path = solver.solve([0.25, 0.5, 1.0])
print(path.to_dataframe())
print(path.validate().to_dataframe())
path.export('runs/bratu')
```

Збережено старі `fnbm_solve`, `fnbm_predict`, `fnbm_export`, `fnbm_restore`. `fnbm_solve` повертає solver, `solve` повертає FNBMPath. Не змішуйте їхні типи результату.

## Автоматична конфігурація

```python
from fnbm import (FNBMConfig, FNBMAdapter, FNBMPoisson, BasisConfig,
                  CorrectorConfig, ContinuationConfig, AdaptationConfig,
                  AdaptationPlan)
cfg = FNBMConfig(
    basis=BasisConfig(raw_features='Auto', keep_features='Auto', dictionary='Auto',
                      svd_rcond='Auto', seed=42),
    corrector=CorrectorConfig(method='Auto', damping='Auto'),
    continuation=ContinuationConfig(method='Auto', max_step='Auto'),
    adaptation=AdaptationConfig(locked=('basis.seed',)))
adapter = FNBMAdapter(FNBMPoisson(), cfg, plan=AdaptationPlan.default())
result = adapter.adapt([0.5, 1.0])
WORKING_CFG = result.final_config
print(result.stage_table())
print(result.candidate_table())
print(result.holdout_metrics.to_dataframe())  # лише після вибору конфігурації
result.export('runs/poisson_adaptation')
```

Плоска конфігурація залишається сумісною з v0.1.0: поля можуть змінюватися адаптером, якщо вони не в `locked`. Вкладені явні значення блокуються; `Auto` дозволяє перебір відповідного поля, `Inherit` залишає поточне значення. Фізичні tolerances не послаблюються. `FNBMConfig.auto(...)` підтримує псевдоніми `corrector`, `basis_dimension`, `local_enrichment`. Не всі налаштування мають автоматичні сітки кандидатів.

Stage 0: validation; 1: continuation; 2: basis/SVD; 3: corrector; 4: spatial adaptation; 5: seed robustness (без вибору найкращого seed за замовчуванням); 6: final calculation. Можна передати `grids={stage: [dict(...), ...]}` для перевизначення кандидатів. `AdaptationPlan` також підтримує декларативні `ValidationStage`, `ContinuationSweep`, `BasisSweep`, `CorrectorSweep`, `SpatialAdaptationStage`, `SeedRobustnessStage`, `FinalCalculationStage`.

```python
adapter = FNBMAdapter(FNBMPoisson(), FNBMConfig())
adapter.fnbm_stage(0, [0.5, 1.0])
adapter.fnbm_checkpoint('runs/checkpoint')
adapter = FNBMAdapter.fnbm_resume(FNBMPoisson(), 'runs/checkpoint')
result = adapter.adapt([0.5, 1.0])
```

Відновлення продовжує ще не пройдені етапи. Використовуйте той самий набір цільових навантажень, постановку задачі та план; для нового експерименту створіть новий adapter. Selection використовується для ранжування, holdout — для незалежної верифікації після фіксації конфігурації. Не передавайте аналітичні або BVP-профілі як initial guess під час blind adaptation.

## Інтерфейс задачі

`FNBMProblem`: `interval`, `nfields`, `order`, `linear`; `fnbm_mask(s,field[,load])`, `fnbm_lift(s,field[,load])`, `fnbm_residual(x,fields,load)` або `fnbm_residual_blocks(x,fields,load[,physics])`, `fnbm_bc`, `fnbm_admissible`, `fnbm_prepare_physics`, `fnbm_residual_scales`, `fnbm_bc_scales`, `fnbm_initial_state`, `fnbm_field_names`, `fnbm_control_quantity`, `fnbm_observables`, `fnbm_critical_points`, `fnbm_metadata`. `x` — фізичні координати, `s` — нормалізовані [0,1], `fields[k]` — похідні порядку k у фізичних координатах, розмір (N,nfields). Використовуйте torch.float64 і диференційовні torch-операції. Масштаби нев'язок — додатні множники. `bc_tol` контролює немасштабовані BC. `initial_equilibrium=True` вмикає окрему перевірку початкової рівноваги.

`GridSpec` використовує нормалізовані координати, `CriticalPoint` — фізичні. Для сингулярного r=0 використовуйте внутрішні сітки та регулярні BC. `input_mode='even'/'odd'` забезпечує парність/непарність відносно нормалізованого нуля базису, а не довільної фізичної точки. `LocalEnrichment(center,width,kind='hermite')` додає детерміновані локальні функції.

## Google Colab

Після завантаження ZIP у Colab:

```python
!unzip -q -o /content/FNBM_v0.2.0rc1.zip -d /content
%pip install -e '/content/FNBM_v0.2.0rc1[test]'
```

Перевірка:

```python
%cd /content/FNBM_v0.2.0rc1
!OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

Після публікації вихідного коду у власному репозиторії та створення Git-тега `v0.2.0rc1` можна використовувати `%pip install git+https://github.com/avk256/FNBM.git@v0.2.0rc1`. Тег не створено і код не опубліковано від імені користувача. Реальний Colab не тестувався. Для поточного ядра CPU достатньо.

## Файли результатів

`config.json`, `basis.json` (ваги та SVD), `grids.npz`, `coefficients.npy`, `history.npz`, `metadata.json`, `run.json`, `solution.csv`, `solution_path.csv`, `continuation_trace.csv`, `holdout_metrics.csv`. Адаптація додатково зберігає `initial_config.json`, `final_config.json`, `config_history.json`, `adaptation_stages.csv`, `candidate_results.csv`, `basis_diagnostics.csv`.

`FNBM.fnbm_restore(problem, path)` потребує тієї самої постановки задачі, фізичних параметрів і custom callbacks. Для старих архівів без basis.json виконується повторна генерація. Не використовуйте неперевірені чужі файли як наукові еталони.

## Межі версії

Плоскі модулі замість глибокої ієрархії підпакетів; реалізовано основні розширення ядра, але не перенесено 9 ноутбуків Plaut/Golmakani. Не підтверджено точність їхніх кривих і таблиць. Псевдодугове продовження, 2D/3D, weak formulation, R-функції, domain decomposition, operator-aware SVD і GPU optimization відкладено згідно з планом. Повний статус див. REQUIREMENTS_STATUS.md.
