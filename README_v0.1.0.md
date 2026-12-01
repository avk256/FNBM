# FNBM 0.1.0 — Fixed Neural Basis Method

Бібліотека чисельного ядра для одновимірних крайових задач (включно з багатокомпонентними радіальними постановками). Python, NumPy, SciPy, PyTorch float64, pytest. Без Jupyter, UI та GPU. Назва класу `FNBM`, публічні методи `fnbm_*`.

## 1. Локальне розгортання (Linux, Conda)

Розпакуйте ZIP, відкрийте термінал у корені FNBM. Conda має бути встановлена.

```bash
cd FNBM
conda env create -f environment.yml
conda activate fnbm
# CPU-версія PyTorch; на Linux не потрібна CUDA
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
python -m pip check
python -c "import fnbm, torch; print(fnbm.__version__, torch.__version__)"
```

Щоб уникнути надлишкового паралелізму BLAS/PyTorch на малих матрицях, для цієї сесії термінала:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -m 'not integration'
python -m pytest -q -m integration
python -m pytest -v
```

Запуск конкретного сценарію: `python -m pytest -v -k B04`. Після редагування вихідного коду переінсталяція не потрібна (editable installation). Вихід із середовища: `conda deactivate`. Відтворюваність середовища після установки: `conda env export > environment-resolved.yml` та `python -m pip freeze > requirements-resolved.txt`.

## 2. Математичне ядро

Для кожної компоненти поля використовується `u_j(s)=lift_j(s)+mask_j(s)*sum_i c_ji phi_i(s)`, де `s=(x-a)/(b-a)`. Заморожені ознаки tanh генеруються локальним RNG; доступні також sin/mixed (для експериментів v8, не строгий v10). Розподіл ваг — нормальний, bias — рівномірний. Багатомасштабний і локальний POU-словники, гаусові локальні enrichment-функції; поліноми не використовуються. `FNBMBasis` формує derivative-aware SVD із матриці `[H; gamma H_s]`, відсікає малі сингулярні значення та нормалізує залишені моди. Просторові похідні обчислюються автоматично з урахуванням маски та переходу до фізичної координати. Коефіцієнти обчислюються МНК для лінійних задач або scipy least_squares (trust-region reflective, аналітичний AD-якобіан) для нелінійних; ridge необов'язковий. Ваги словника не оптимізуються.

## 3. API

```python
from fnbm import FNBM, FNBMConfig, FNBMPoisson, FNBMBratu, FNBMAdapter

# Без перебору конфігурацій
m = FNBM(FNBMPoisson(), FNBMConfig()).fnbm_solve([1.0])
print(m.fnbm_metrics(m.c, m.load))
print(m.fnbm_diagnostics())
m.fnbm_export('runs/poisson')

# Повністю автоматичне налаштування всіх семи етапів
adapter = FNBMAdapter(FNBMBratu())
m = adapter.fnbm_run([0.5, 1.0], final_targets=[0.25, 0.5, 0.75, 1.0])
print(adapter.WORKING_CFG)
m.fnbm_export('runs/bratu')

# Відновлення (та сама фізична задача, той самий програмний стек)
r = FNBM.fnbm_restore(FNBMBratu(), 'runs/bratu')
print(r.fnbm_predict([0.25, 0.5, 0.75]))
```

Окремі етапи: `adapter.fnbm_stage(2, [0.5,1.0])`. Для автоматичного циклу `fnbm_run` є опція `grids={2:[{'svd_rcond':1e-9,'derivative_weight':1.0}, ...]}`. Усі незафіксовані параметри, які входять до сітки етапу, підлягають відбору автоматично. Це заміна notebook-рядків `"Auto"`: робоча конфігурація завжди містить конкретні числові значення. Наприклад `FNBMConfig(seed=123, locked=('seed','family'))` забороняє адаптації змінювати seed і family. За замовчуванням Stage 5 лише перевіряє стійкість до seed; `select_seed=True` явно дозволяє вибір. `fnbm_local_retry` і `fnbm_basis_sweep` — окремі додаткові експерименти. Координати center/width для enrichment задаються у [0,1].

### Інтерфейс постановки задачі

Створіть підклас `FNBMProblem`: `interval`, `nfields`, `order`, `linear`; реалізуйте `fnbm_residual(x, fields, load)`, `fnbm_bc(x, fields, load)`. `fields[k]` — torch.Tensor (n, nfields) похідних порядку k у фізичних координатах. Поверніть нормовані фізичні нев'язки (torch.Tensor); BC можуть бути hard через `fnbm_mask(s,field)` та `fnbm_lift(s,field)` або soft через `fnbm_bc`. Маска і lift не залежать від load у цій версії. Для нетривіального старту задайте `fnbm_initial(x,load)` (NumPy n×nfields) або проектуйте профіль через `fnbm_project`. Для перевірки фізичної допустимості перевизначте `fnbm_admissible`. Система повинна бути диференційовною за коефіцієнтами та коректно визначеною в усіх вузлах; фізичні масштаби, матеріальні закони, рівняння і нормування — відповідальність постановки, а не ядра. Приклад mixed-задачі є у тесті `test_mixed_physical_coordinates`.

### Контроль продовження

`fixed_load`: попередній стан як початкове наближення; `petrov_tangent`: МНК для J dc/dλ = −∂R/∂λ, з центральною різницею за λ, predictor + corrector; `solution_controlled`: обмеження зміни поля на крок і повторне зменшення кроку. Це не повний метод псевдодуги і не оригінальний спеціалізований displacement-control із невідомим навантаженням. Для всіх режимів є перевірка RMS, BC і допустимості, відхилення кроку, зменшення кроку, обмежена кількість повторів. Не прийнятий крок не змінює стан. Продовження лише за зростаючим параметром; для верхньої гілки Bratu окремий початковий профіль (див. B04). На першому кроці стартовий стан користувача є припущенням, не сертифікованим розв'язком.

## 4. Етапи і походження

Див. `NOTEBOOK_ANALYSIS.md`. Стандартний Stage 0 — sanity; Stage 1 — continuation; Stage 2 — SVD; Stage 3 — resolution; Stage 4 — dictionary + enrichment; Stage 5 — seed; Stage 6 — фінальний розрахунок. Адаптація порівнює 0.5*mean+0.5*max RMS за всіма цільовими навантаженнями на спільній selection-сітці. Train використовується для МНК і прийняття кроку. Holdout не визначає переможця; `run.json` містить його метрики та прапори прийняття для кожного стану. BVP/точні розв'язки доступні лише у модулі benchmarks і викликаються окремо тестами. Якщо holdout не пройдено, стан не можна вважати верифікованим; пакет не маскує цей результат. Стадії логують усі оцінені конфігурації та відмови. Для складних випадків можна повторити адаптацію локально, але не підлаштовувати під holdout або BVP.

## 5. Тестування за FNBM_Poisson_Bratu_Testing_Guide_UA

| ID | Перевірка |
|---|---|
| P01 | Точний Poisson, AD другого порядку, BC |
| P02 | Базис, лінійна матриця нев'язок, МНК, незалежна похибка |
| B01 | Чотири аналітичні профілі Bratu |
| B02 | Нелінійний розв'язок, якобіан проти скінченної різниці, BVP |
| B03 | Усі три режими continuation |
| B04 | Верхня гілка Bratu при λ=2, точний профіль та BVP; нижня гілка окремим тестом |
| X01 | Сім етапів, lock seed, зміна WORKING_CFG, CSV/JSON, restore, незалежність сіток |
| Додатково | Заморожені ваги, похідні tanh, soft BC, відхилення кроку, mixed-система, локальний retry та sweep |

Математичні допуски 1e-10–1e-12 залежно від операції; для solver — RMS < 1e-3, L∞ < 1e-2 для Poisson, L2 < 1e-3 для Bratu. Тести не потребують доступу до мережі. Верифікаційний BVP незалежний від FNBM. Зауваження: поки не перевірено стабільність порогів на CI та інших версіях залежностей.

## 6. Артефакти розрахунку

`config.json`, `coefficients.npy`, `history.npz`, `solution.csv`, `run.json` (етапи, кроки, нев'язки). Restore регенерує базис за seed і конфігурацією; бітова тотожність між різними BLAS/PyTorch не гарантується. Не використовуйте restore із іншою фізичною задачею. Окремий `fnbm_diagnostics` повертає спектр якобіана, ранги та нев'язки; `fnbm_spatial_residual` — нев'язки по координатах.

## 7. Межі цієї версії

Це узагальнена реалізація спільного ядра, не дослівний порт усіх прикладних функцій дев'яти ноутбуків. Не включено постановки пластин Plaut/RFG, їхні фізичні BVP, параметризацію матеріалу, окреме grading-continuation, ring force regularization, відтворення рисунків і таблиць. Не реалізовано повну псевдодугу, справжню дво-/багатовимірну геометрію, повну адаптацію всіх специфічних параметрів ноутбуків або незалежний BVP для довільної задачі. Ponding-повтори та RFG fallback узагальнено через явні локальні повтори, сітки кандидатів і callback-інтерфейс задачі. Ці обмеження істотні: перед розрахунками пластин потрібні окремі адаптери постановок та їхня регресійна перевірка. Conda-інструкцію підготовлено для Python 3.11; фактичні тести виконані у наявному Python 3.13, не в новому Conda-середовищі.
