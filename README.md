# FNBM 0.2.0rc2 — Fixed Neural Basis Method

Експериментальне оновлення rc1 для стійкості нелінійного продовження. Старий API збережено; попередній опис API — `README_v0.2.0rc1.md`. Нові можливості не залежать від механічної постановки. Ціль Fig. 12 (L2 ≤ 1%) ще не верифікована.

## Локальне оновлення

Розпакувати ZIP в окремий каталог, перейти в нього, виконати:

```bash
conda activate fnbm
python -m pip install -e '.[test]'
python -c 'import fnbm; print(fnbm.__version__, fnbm.__file__)'
python -m pip check
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -v --junitxml=test-report.xml
```

Для нового середовища: `conda env create -f environment.yml`, `conda activate fnbm`, потім за потреби встановити CPU PyTorch (`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`) і виконати команди вище. Для локальної перевірки лише нових функцій: `python -m pytest tests/test_rc2.py -v`.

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
!unzip -q -o FNBM_v0.2.0rc2.zip -d /content
%pip install -e '/content/FNBM_v0.2.0rc2[test]'
```

Після власної публікації та тегу: `%pip install git+https://github.com/avk256/FNBM.git@v0.2.0rc2`. GitHub не змінено; Colab не запускався в цій перевірці.

## Контрольовані експерименти Plaut 5

Зафіксувати базис (ваги, SVD), сітки, seed, фізичні допуски. Початкова конфігурація для порівняння з v9: `max_step=.025, collocation=200, derivative_weight=.2, first_step_iterations=8, next_step_iterations=8, final_iterations=8, final_correction_mode='always'`. Спочатку змінювати одну групу параметрів за раз: пороги МНК, режим корекції, крок, equilibration, ініціалізацію. Зберігати training/selection метрики й конфігурацію до незалежного BVP. Зовнішнє лінійне поле має залишитися у EdgeMomentProblem. A/B/C/D: zero/tangent/user_defined з orders=(0,)/user_defined з orders=(0,1); E — окрема математична постановка з lifting. Почати з xi=45,60,75, далі всі 8 кривих. Після перегляду holdout для нового підбору потрібна нова незалежна сітка. Ціль L2 ≤ 1% не підтверджено в цьому релізі.
