# Аналіз вихідних ноутбуків та відповідність бібліотеці

Прочитано дев'ять різних ноутбуків (дублікати повторних завантажень не враховано). Аналізовано вихідний код, а не виконувалися всі довгі експерименти з пластинами.

| Ноутбук | Етапи / особливості | Відповідність |
|---|---|---|
| Circle_plate_uniform_pressure_Sec3_1 … v8 | Автоматичні етапи порівняння continuation, SVD, чисельної роздільності, словника, seed, фінальна валідація | FNBMAdapter 0–6 |
| Annular_plate_uniform_pressure_Sec3_2 … v8 | 0–6, дві сім'ї крайових умов | FNBMAdapter; BC через інтерфейс задачі |
| Circular_plate_central_point_load_Sec4 … v8 | 0–6; змішані поля u,w,phi,S,p_u,kappa_phi; регуляризація центральної особливості | mixed fields, кластеризація, enrichment; специфічні рівняння не перенесено |
| Circle_plate_edge_moment_5 … v9 | 0–6, continuation і вибір кроків, контроль нев'язок | FNBMAdapter, backtracking; власні сітки кандидатів |
| Circle_plate_full_ponding_6_1 … v8 | stage0_literal_check, stage1_fixed_physics, stage2_simply_supported, stage3_clamped, stage4_final_fig14; tightening | фізика в FNBMProblem; окремі запуски контролера для BC; local retry |
| Annular_plate_full_ponding_6_2 … v8 | stage0_article_setup, stage1_fixed_physics, stage2_representative_validation, stage3_all_fig16_curves, stage4_final_validation; local_retry_overrides | контролер 0–6 та fnbm_local_retry, окремі задачі |
| Plaut_Section7_1_Rigid_Hub … v10 | 0–6; frozen tanh, strict residual gate, multiscale/local POU, fixed selection grid, seed robustness | основа спільного ядра |
| Plaut_Section7_2_Foundation … v10 | аналогічні 0–6, фундамент; derivative-aware SVD, v9_strict_curve, v10_case_metrics | основа спільного ядра |
| RFG_ring_stiffened_Table2 … v8 | 0 sanity, 1 continuation, 2 SVD, 3 resolution/ring localization, 4 enrichment, 5 dictionary, 6 seed, 7 final; v6 Jacobian spectrum, v7 center fallback | stage 3–4, fnbm_local_retry, fnbm_basis_sweep, fnbm_diagnostics, spatial residual; матеріальні закони і grading-continuation не перенесено |

## Важливі рішення перенесення

- Strict v10: `FrozenBank` використовує tanh, ваги заморожені; `CompositeFrozenDictionary` складає single, multiscale, local_pou, multiscale_local. `SelectedFrozenNeuralBasis` застосовує derivative SVD та нормування. У бібліотеці збережено цю структуру математично; відмінні RNG/розмірності означають, що коефіцієнти не бітово ідентичні.
- `v9_correct_with_backtracking` перевіряє фізичну нев'язку на кожному кроці та зменшує крок після відмови; перенесено принцип, не точний код повторних GN-ітерацій. Використано SciPy trust-region least squares замість авторського GN-проєктування.
- `v9_selection_residual` використовує окрему детерміновану сітку з offset 0.391. Збережено offset, кількість 127 за замовчуванням замість 257 для швидкого CPU-прототипу; її можна змінити до запуску. Сітка однакова для всіх кандидатів. Holdout відокремлено від selection і train. BVP не входить до адаптера.
- У v8 можливе автоматичне обрання seed; у цій версії за замовчуванням він не обирається, лише перевіряється. Набір seed та сітки чисельних параметрів скорочено для малих задач; користувач може передати власні.
- П'ять ponding-етапів та вісім RFG-етапів не перенесено як окремі жорстко закодовані конвеєри: їхні загальні операції доступні через семиетапний контролер та локальні допоміжні методи. Фізичні процедури залежать від постановки і залишені для наступної версії.
- Лінійний і нелінійний тести за PDF виконуються на справжньому чисельному ядрі, а не на підставленому точному розв'язку. У верхній гілці Bratu стартовий профіль — парабола, не точний розв'язок.
