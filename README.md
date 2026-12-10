# FNBM 0.2.0rc2 — Fixed Neural Basis Method

FNBM (Fixed Neural Basis Method) — бібліотека чисельного розв’язання одновимірних лінійних і нелінійних крайових задач та змішаних систем ODE. Параметри нейромережевого словника фіксовані; обчислюються коефіцієнти базису. Версія 0.2.0rc2 є кандидатом до релізу. Підтримуються NumPy, SciPy і PyTorch; тестування виконується засобами pytest.

## Локальне оновлення

Клонувати репозиторій або розпакувати архів, перейти в кореневий каталог бібліотеки та виконати:

```bash
conda activate fnbm
python -m pip install -e '.[test]'
python -c 'import fnbm; print(fnbm.__version__, fnbm.__file__)'
python -m pip check
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest tests -v
```

Для нового середовища: `conda env create -f environment.yml`, `conda activate fnbm`, потім за потреби встановити CPU PyTorch (`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`) і виконати команди вище. Для локальної перевірки лише нових функцій: `python -m pytest tests/test_rc2.py -v`.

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


## Незалежні пороги

```python
from fnbm import FNBMConfig
cfg = FNBMConfig(basis_svd_rcond=1e-9,
                 corrector_lstsq_rcond=1e-13,
                 tangent_lstsq_rcond=1e-13,
                 projection_lstsq_rcond=None)
```

`None` успадковує `svd_rcond`; `'backend'` для МНК означає NumPy default (`rcond=None`). SVD базису має окремий поріг. Якщо legacy-поріг відрізняється від стандартного 1e-9 та одночасно задано інший явний поріг базису, конфігурація відхиляється. SciPy TRF/LM не використовують NumPy-поріг МНК: зміна `corrector_lstsq_rcond` впливає на прямі МНК/Gauss–Newton, а не внутрішній SciPy solver. 1e-13 — експериментальний кандидат, не новий default.

## Подвійна корекція

```python
from dataclasses import replace
cfg = replace(cfg, corrector_method='damped_gauss_newton',
              first_step_iterations=8, next_step_iterations=8,
              final_iterations=8, final_correction_mode='always')
```

`on_rejection` (default), `always`, `adaptive`. Останній режим використовує евристики RMS до/після корекції, відстань predictor–corrector та зміну контрольної величини. Бюджети обчислюються заново для кожної спроби; повторна спроба першого ненульового інкременту зберігає first budget. У журналі `first_budget`, `final_budget`, `first_iterations`, `final_iterations`, `first_corrector`, `final_corrector`. Для SciPy лічильник означає nfev, для GN — ітерації, для лінійної задачі — один МНК. Початковий рівноважний стан, якщо увімкнено, коригується окремо за legacy-поведінкою.

## Початкове поле та проєкція

Default `initial_guess_strategy='legacy'` зберігає rc1. Доступні `zero`, `previous_state`, `tangent`, `secant` (перший крок використовує наявний predictor), `user_defined`, `linearized_problem`, `transferred_solution` (передати уже проєктовані коефіцієнти `initial`), `auto`. Стратегія застосовується на першому ненульовому інкременті та всіх його повторах. Далі — звичайний continuation. Auto порівнює попередній стан, predictor і доступне користувацьке поле за training RMS; якщо hook недоступний, fallback до predictor з поясненням.

У прикладному класі `FNBMProblem` перевизначити `fnbm_initial_guess(x, parameters)` і за потреби `fnbm_initial_guess_derivatives(x, parameters, order)`. Значення — numpy-масив `(len(x), nfields)` на фізичних координатах; похідні — за фізичною координатою. `parameters['load']` — поточне пробне навантаження. `fnbm_linearized_guess(x, parameters, order)` — альтернативний hook для зовнішнього лінеаризованого поля. `fnbm_initial_guess_source()` декларує походження; дозволено `user_approximation`, `linearized_problem`, `transferred_solution`. Не передавати нелінійний еталон; бібліотека не може самостійно встановити фактичне походження довільного callback.

```python
cfg = replace(cfg, initial_guess_strategy='user_defined',
              projection_orders=(0,1), projection_weights=(1.,.25))
# або окреме проєктування:
c = solver.project(lambda x,p,k: field(x,p,k),
                   derivative_orders=(0,1), derivative_weights=(1.,.25),
                   regularization=0., parameters={'load':.1})
```

Множники рядків: `weight[k] * (b-a)**k / field_scale[j]`. У функціоналі вони входять у квадраті. `fnbm_field_scales()` задає додатні масштаби полів. Проєкція враховує lifting і маску; діагностика `solver.projection_diagnostics`. `fnbm_transfer_solution` використовує той самий механізм. Залежність lifting від матеріальних параметрів визначає прикладний об'єкт, не довільні ключі словника `parameters`.

## Контроль гілки

Перевизначити `fnbm_admissible(x,fields,load)` і `fnbm_admissible_transition(previous,candidate)`; другий hook отримує два FNBMSolution. Для прикладної задачі перевіряти знак поля та монотонність фізичної величини лише там, де це обґрунтовано. Наприклад, `candidate.predict(x)` та `previous.predict(x)`. Задати `acceptance_grid=GridSpec('midpoint', 201)` або іншу фіксовану сітку; без явної сітки перевірка при перевизначеному transition hook використовує selection. Holdout не використовується. Відхилення не змінює прийнятий стан.

## Адаптація

```python
from fnbm import FNBMAdapter, FNBMPoisson, FNBMBratu
adapter=FNBMAdapter(FNBMPoisson(), cfg)
adapter.fnbm_update_config({'collocation':200, 'max_step':.025})
# ручні параметри блокуються за замовчуванням; попередні етапи архівуються,
# наступний adapt починає новий цикл.
paths=adapter.fnbm_adapt_cases(
    {'P':FNBMPoisson(), 'B':FNBMBratu()},
    {'P':[.25,.5], 'B':[.25,.5]}, stage=3,
    candidates=[{}, {'row_equilibration':True}, {'column_equilibration':True}])
```

Multi-case — окремий sweep одного етапу, не автоматично весь план. Кожен випадок повинен досягти цільових навантажень і пройти selection/BC/admissibility та, якщо ввімкнено, rank gate. Оцінка нормована на residual_tol; середнє/максимум по навантаженнях, потім по випадках. `near_best_rel`/`near_best_abs` для додаткового вибору меншого базису та часу. Повертає FNBMBatchResult, конфігурацію — через adapter.WORKING_CFG, метрики — adapter.logs. Збереження кожного path окремо; багатовипадковий checkpoint не реалізовано. Для ручного оновлення використовувати `fnbm_update_config`, а не присвоєння WORKING_CFG.

## Google Colab

```python
# Після завантаження архіву:
!unzip -q -o FNBM_github.zip -d /content
%pip install -e '/content/FNBM-master[test]'
```

Після власної публікації та тегу: `%pip install git+https://github.com/avk256/FNBM.git@v0.2.0rc2`. Тег повинен існувати в репозиторії.

## Контрольовані експерименти Plaut 5

Зафіксувати базис (ваги, SVD), сітки, seed, фізичні допуски. Початкова конфігурація для порівняння з v9: `max_step=.025, collocation=200, derivative_weight=.2, first_step_iterations=8, next_step_iterations=8, final_iterations=8, final_correction_mode='always'`. Спочатку змінювати одну групу параметрів за раз: пороги МНК, режим корекції, крок, equilibration, ініціалізацію. Зберігати training/selection метрики й конфігурацію до незалежного BVP. Зовнішнє лінійне поле має залишитися у EdgeMomentProblem. A/B/C/D: zero/tangent/user_defined з orders=(0,)/user_defined з orders=(0,1); E — окрема математична постановка з lifting. Почати з xi=45,60,75, далі всі 8 кривих. Після перегляду holdout для нового підбору потрібна нова незалежна сітка. Повне повторне обчислення всіх кривих не є частиною стандартного набору pytest.

## Структура та тестування

- `src/fnbm/` — обчислювальне ядро та публічний API.
- `tests/` — тести ядра та прикладних постановок.
- `tests/notebook_cases/data/` — контрольні дані для регресійних тестів (зберігати в репозиторії).
- `pyproject.toml` — метадані пакета, залежності та конфігурація pytest.
- `environment.yml` — базове середовище Conda.

```bash
python -m pytest tests --collect-only -q
python -m pytest tests -v
python -m pytest tests/notebook_cases -m bvp -v
```

Докладні команди, допуски й обмеження: [README_NOTEBOOK_TESTS.md](README_NOTEBOOK_TESTS.md).
Історія змін: [CHANGELOG.md](CHANGELOG.md).

## Межі застосування

Поточний набір тестів охоплює дев'ять прикладних задач, але не повторює всі конфігурації та повні криві навантаження. Псевдодугове продовження, 2D/3D, weak formulation, R-функції, domain decomposition, operator-aware SVD та оптимізація GPU не входять до цієї версії.
