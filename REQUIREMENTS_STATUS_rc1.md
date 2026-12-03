# Відповідність FNBM 0.2.0rc1 плану розвитку v0.2.0

Вихідна версія: FNBM-master(3).zip, Git commit 665ba2e2e23dc6dd7ccad53a82878e1cb6782a1d. План: FNBM_v0.2.0_Development_Plan(3).pdf, розділи 3–19. Цей пакет є release candidate, а не твердженням про виконання всіх 19 критеріїв релізу.

| Розділ | Реалізація | Статус |
|---|---|---|
| 3 | `basis.py`, deep_tanh, composite, parity, custom features/transform, Gaussian/Hermite enrichment, SVD values/d1/d2/weighted, field_basis | Реалізовано; перевірено модульними тестами. Operator-aware відкладено за планом. |
| 4 | `problem.py`, named blocks, scales, cached physics, lifting, initial state, observables, critical points | Реалізовано універсальні hooks. Початковий стан задається профілем або коефіцієнтами; початкову рівновагу вмикають `initial_equilibrium=True`. Спеціальні фізичні постановки не перенесено. |
| 5 | `correctors.py`, linear least squares, TRF, LM, GN, damped GN, equilibrated GN, augmented least squares, backtracking | Реалізовано, перевірено на Брату та МНК. Повна механічна верифікація відсутня. |
| 6 | `solver.py`, load continuation, secant, tangent, physical quantity control, warmup, bounded retries, material parameter continuation | Реалізовано; похідна за load через AD/аналітичний hook/central FD. Для load-dependent masks/lifts використовується FD. Псевдодугове продовження відкладено за планом. |
| 7 | `adaptation.py`, stage plan, configurable candidates, Auto/explicit/locked settings, checkpoint | Реалізовано основну схему. `Inherit` у вкладеній конфігурації залишає поточне значення; автоматичний перебір не охоплює всіх полів. `ResolvedConfig` є alias, а історія — список записів, не окремий клас. |
| 8 | `solver.py`, `adaptation.py`, separate grids and physical criteria | Перевірено відсутність викликів holdout-метрик під час адаптації. BVP не передається контролеру. Користувач має застосувати новий holdout seed при повторній адаптації після перегляду незалежних результатів. |
| 9 | Critical points, selection-residual peak, local dictionaries, cluster grids, derivative-weighted transfer | Частково: визначення піка нев'язки та перебір локальних кандидатів реалізовано; перенесення між базисами є окремим методом, не обов'язковим кроком кожного кандидата. Автоматичне виявлення зон за градієнтом/спектром ще не реалізовано. |
| 10 | `grids.py` | Реалізовано типи сіток і виключення точок. Residual-adaptive використовує задані центри, які можна отримувати з selection residual. Число точок у кластерних сітках може перевищувати points. |
| 11 | `results.py`, `solver.py` | Result views, tables, exact basis/coefficients/grid persistence, export/restore. Експорт зберігає плоску структуру файлів, а не всі запропоновані підкаталоги. Custom callbacks і прикладна фізика надаються користувачем при restore. |
| 12–13 | Модульний пакет, короткий і старий API | Модулі пласкі, а не вкладені підпакети. Приклади в README. GitHub/Colab не запускалися. |
| 14–15 | Етапи 1–7 розробки | Чисельне ядро розширено; етап 8 (дев'ять ноутбуків) не виконано. |
| 16 | 17 старих + 34 нових pytest tests | 51 passed. Механічні регресійні експерименти та перевірка всіх кривих/таблиць відсутні. |
| 17 | Відкладені функції | Не включено 2D/3D, weak formulation, R-functions, domain decomposition, operator-aware SVD, pseudo-arclength і GPU optimization. |

## Контроль готовності (розділ 19)

- № 1: пакет має pyproject.toml, але GitHub-інсталяцію в реальному Colab не перевірено.
- № 2–7, 14–15, 18–19: не підтверджено, бо не виконано перенесення дев'яти механічних ноутбуків.
- № 8: частково, автоматизовано основні чисельні параметри; tolerance і фізичні параметри не підбираються.
- № 9–13: реалізовано в тестованих сценаріях (оновлення конфігурації, blind ranking, holdout, local enrichment, material continuation).
- № 16: реалізовано для підтриманих базисів; для custom callbacks потрібна вихідна реалізація задачі.
- № 17: 51 pytest case пройдено в середовищі розробки.

Важливо: тести не є доказом загальної збіжності методу або точності для всіх осесиметричних задач. Після локального запуску pytest наступний контрольний крок — перенесення Plaut 3.1 і порівняння з вихідним notebook/BVP, після чого інші вісім постановок.
