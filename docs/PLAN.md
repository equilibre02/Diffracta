# План разработки Diffracta

Живой план поэтапного создания локального приложения для полнопрофильного уточнения PXRD на базе `GSASIIscriptable`.

---

## Этап 1. Инфраструктура, парсер ДРОН-8Т и конвертер `.irf` → `.instprm`
- [x] Создать целевую структуру каталогов (`data/`, `core/`, `ui/`, `tests/`, `docs/`, `workspace/`), пустые `__init__.py`, `.gitignore`, `README.md`, `docs/PLAN.md` и инициализировать локальный Git.
- [x] Реализовать `core/dron_parser.py`:
  - парсер сырых `.txt` дифрактометра ДРОН-8Т (автоопределение UTF-8 / Windows-1251, поддержка разделителей `.` и `,`, извлечение `Lambda1`, `Lambda2`, `Lambdam`, `R`);
  - парсер стандартных `.xy` / `.xye` и экспорт в GSAS-II-совместимый `.xye` в `workspace/`;
  - парсер FullProf `.irf` (`IRESO=1`, `NPROF=7`) и математически точный конвертер в GSAS-II `.instprm` (`U, V, W, X, Y, Z, SH/L, Polariz.`) с приоритетом длин волн из экспериментального `.txt`.
- [x] Реализовать и прогнать `tests/test_stage1.py` на реальных файлах (`data/samples/`, `data/instruments/`) с проверкой математики пересчета и загрузкой гистограммы в реальный проект `.gpx` через `GSASIIscriptable`.

## Этап 2. Расчетный движок GSAS-II (`core/gsas_engine.py`)
- [x] Реализовать обертку над `GSASIIscriptable`: создание/загрузка `.gpx`, добавление 1 или нескольких фаз `.cif`, режимы **Le Bail** и **Rietveld**.
- [x] Реализовать управление параметрами по шагам (обрезка $2\theta$, фон Чебышева + фоновые пики для аморфного гало, Scale/QPA с ESD, ячейка, Zero-shift / опциональный Sample displacement, Size/Mustrain, SH/L, March-Dollase, атомные параметры $x, y, z, \text{frac}, U_{iso}/B_{iso}$).
- [x] Реализовать систему снапшотов Undo / Checkpoints в `workspace/history/`.
- [x] Написать и пройти автотест Этапа 2 (`tests/test_stage2.py`) на реальных данных ZIF-8.

## Этап 3. Научный справочник и «Критик» (`core/glossary.py`, `core/diagnostics.py`)
- [x] Наполнить `core/glossary.py` строгими научными карточками на русском языке (`physics`, `visual_cue`, `when_to_refine`, `risks_and_correlations`) для всех параметров и метрик ($R_{wp}, R_p, R_{exp}, GOF/\chi^2$).
- [x] Реализовать `core/diagnostics.py`: анализ роста $R_{wp}$, пределов `Zero` ($|Zero| > 0.15^\circ / 0.25^\circ$), отрицательных $U_{iso}$ / нефизичного уширения (`Mustrain < 0`, `Size`), сильных корреляций ($> 0.85 / 0.92$) из ковариационной матрицы с человекочитаемым переводом и предохранителя легких атомов (C, N, O, H, ...).
- [x] Проверить диагностику на реальных прогонах `GSASIIscriptable` (`tests/test_stage3.py`).

## Этап 4. Экспорт публикационного качества (`core/exporter.py`)
- [x] Реализовать генерацию графиков `Matplotlib` (300/600 DPI, PNG/SVG, стиль IUCr / ACS / Elsevier) с $Y_{obs}$, $Y_{calc}$, разностной кривой и штрихами Брэгга по фазам.
- [x] Реализовать форматирование параметров с погрешностями в стандарте `val(esd)` (например, `16.9912(4)`), экспорт таблиц (CSV/Markdown/LaTeX), `.gpx` и уточненных `.cif`.
- [x] Проверить экспорт автотестом (`tests/test_stage4.py`).

## Этап 5. Интерактивный веб-интерфейс (`ui/plots.py`, `ui/components.py`, `app.py`)
- [x] Реализовать адаптивные к тёмной/светлой теме интерактивные графики `Plotly` в `ui/plots.py` ($Y_{obs}$, $Y_{calc}$, разность, цветные $hkl$-штрихи по фазам, подсветка исключенных областей $2\theta$, зум, подсказки).
- [x] Реализовать UI-компоненты в `ui/components.py` (KPI-карточки, поатомная таблица и групповое уточнение $U_{iso}$/$B_{\text{overall}}$, виджеты научных справок, отображение предупреждений «Критика», управление Undo/Checkpoints).
- [x] Собрать главное приложение `app.py` (Streamlit + `.streamlit/config.toml` + `ui/styles.py`) с тёмной темой `shadcn/ui Dashboard` по умолчанию, переключателем тем/акцентов и расширенным набором параметров уровня FullProf (`Excluded Regions`, `Transparency`, `U/V/W/X/Y`, `Damping`, групповой `U_iso`), и проверить через `tests/test_stage1..5.py`.

## Этап 6. Финальная сборка, автономность и приемочное тестирование
- [x] Подготовить `run.bat` (автопоиск локальной `.\env\` после `conda-pack` и conda-среды `rietveld_app` на Windows 11) и `environment.yml`.
- [x] Провести сквозное приемочное тестирование (`tests/test_stage6_validation.py`): стресс-тест всех образцов `data/samples/` (`ZIF-8 1.1 / 2.1 / 3.1`), математическая эквивалентность `.gpx` в «голом» `GSASIIscriptable`, контрольный эталон `PbSO4` и полная регрессия `tests/test_stage1..5.py`.
- [x] Обновить `README.md` (инструкция по запуску, памятка кристаллографа и руководство по переносу через `conda-pack`) и `docs/PLAN.md`, обновить `.gitignore` и проверить отсутствие абсолютных путей и чистоту репозитория.

## Этап 7. Персистентность сессий, сходимость, структурные метрики и полировка архитектуры
- [x] Реализовать повторное открытие сохранённых сессий из `workspace/` и импорт внешних проектов `.gpx` (`history_meta.json`, `list_saved_sessions`, `load_gpx`, `load_existing_session`) с UI-управлением и версионированием ключей виджетов.
- [x] Добавить извлечение показателей сходимости МНК (`Max Δ/σ`, статус `converged`), структурных факторов по фазам ($R_F$, $R_F^2$), карточку `"max_shift_esd"` в `core/glossary.py` и диагностику `NOT_CONVERGED` в `core/diagnostics.py`.
- [x] Исправить извлечение атомных ESD (`x, y, z, frac, U_iso`), добавить связанное групповое ограничение `Общий U_iso (Equiv)` через `gpx.add_EquivConstr`, а также экспорт атомных таблиц (`CSV`, `Markdown`, `LaTeX`) и включение `atoms_<phase>.*` в `ZIP`-пакет статьи.
- [x] Вынести боковую панель в `ui/sidebar.py`, расширить парсер FullProf `.irf` поддержкой `NPROF=5` (TCH-проекция) и диагностикой TOF/`IRESO!=1`, а также адаптировать все тесты `tests/test_stage1..7.py` для единого прогона через `pytest`.

## Этап 8. Полноценная поддержка `.dat`, выбор излучения и сводные отчёты
- [x] Реализовать `parse_dat()` в `core/dron_parser.py` и интеграцию в `load_and_convert_diffraction_data()`: защита от бинарных `.dat`, фортрановские `D/d`, кириллические имена файлов с уникальным ASCII-хэшем (`spectrum_<6hex>`), диалекты ДРОН-8Т `.dat`, GSAS `BANK` (`CONST`/`FXYE`), FullProf `INS=0/1` (включая округлённый шаг как в `Li3V2(PO4)3.dat`), табличные 2/3-колоночные `.dat`, а также автоматический разворот убывающих углов.
- [x] Добавить пресеты и ручной выбор рентгеновского излучения в `ui/sidebar.py` и параметр `radiation_override` в `RietveldSession.load_data()` с безопасным исключением подмешивания чужой $\lambda_2$ в `.instprm`.
- [x] Реализовать `export_fit_curves_csv()`, `export_analysis_report_markdown()` и автономный печатный `export_analysis_report_html()` со встроенным `base64` PNG в `core/exporter.py`, включить их в `export_article_bundle()` (ZIP), Шаг 5 (`ui/sidebar.py`) и панель быстрого скачивания во вкладке «Результаты и фазы» (`ui/components.py`).
- [x] Создать и пройти приёмочный тест `tests/test_stage8_dat_and_reports.py`, обновить документацию и подтвердить прохождение всего набора `pytest tests/`.

## Этап 9. Фазовый скрининг, предпросмотр штрихов `.cif` и диагностика текстуры
- [x] Реализовать `core/phase_analysis.py`: робастный поиск экспериментальных пиков `detect_experimental_peaks()` (устойчивый к высокому флуоресцентному фону ~25 000 имп.), сопоставление со штрихами активных фаз, экспорт `export_peaks_csv()` и анализ текстуры `analyze_reflection_texture()` по отношениям $F_o^2 / F_c^2$.
- [x] Расширить `core/gsas_engine.py`: добавить `f_obs_sq`/`f_calc_sq` в `BraggReflection` (извлечение реальных столбцов `RefList` GSAS-II) и метод `preview_phase_reflections()` на базе `GSASIIlattice`/`GSASIIspc` без мутации модели и истории Undo.
- [x] Интегрировать в `core/diagnostics.py`, `ui/plots.py`, `ui/components.py` и `app.py`: подсказка `TEXTURE_DETECTED_HINT`, штрихи Брэгга на графике до запуска уточнения, подсветка «Непокрытые пики» и новая вкладка «Фазовый скрининг и текстура» с быстрым выбором оси `[h k l]` для `March–Dollase`.
- [x] Создать и пройти приёмочный тест `tests/test_stage9_phase_and_texture.py`, обновить документацию и подтвердить прохождение всего набора `pytest tests/`.

## Этап 10. Ребрендинг Diffracta v1.0.0, очистка prod UI, фикстуры, аудит-багфиксы и геометрия съёмки
- [x] Создать `core/version.py` (`APP_NAME = "Diffracta"`, `APP_VERSION = "1.0.0"`, `ENV_SCHEMA_VERSION = 1`, `GITHUB_REPO`) и провести полный ребрендинг (`RietveldPilot` → `Diffracta`) в `app.py`, `ui/`, `core/`, `run.bat`, `README.md`, `docs/PLAN.md`.
- [x] Перенести тестовые образцы из `data/samples/` в `tests/fixtures/samples/` (удалив `data/samples/`), полностью убрать демо-кнопку, выбор `.cif` из `data/samples/` и упоминания ZIF-8 из prod UI; адаптировать UI-тесты к программной загрузке фикстур.
- [x] Исправить 5 найденных на аудите багов: `math.arcsin` → `math.asin` в `preview_phase_reflections()`; честный режим «Без файла `.irf` (базовый профиль)» (`use_default_irf=False`, `use_instruments_dir=False`); однопроходный экспорт `build_export_bundle_artifacts()`; авторазворот убывающих $2\theta$ в `parse_dron_txt()`, пониженный порог слабых примесных пиков в `detect_experimental_peaks()`, единицы `Transparency` (`см`, $1/\mu_{\text{eff}}$) и `abs(max_shift_esd)` в `core/exporter.py`; устранение предупреждений `pk_prom_sigma`/`pk_match_tol`, уведомление при разрыве `Equiv`, отображение объёма $V$ для некубических фаз в KPI-карточке и `save_state()` при изменении параметров в сайдбаре.
- [x] Исправить терминологию в `core/glossary.py` (поправка Берара–Лелана, Bérar & Lelann, 1991; унификация `ё`), добавить переключение 3 геометрий дифрактометра (`get_sample_geometry` / `set_sample_geometry` и селектор на Шаге 2) и подтвердить всё автотестом `tests/test_stage10_audit_and_rebrand.py` + полным прогоном `pytest tests/`.

## Этап 11. Визуальная доводка Diffracta Dark / Light и 100% исправление светлой темы
- [x] Переработать `THEME_TOKENS`, `THEME_LABELS` и `brand_logo_svg()` в `ui/styles.py`, обновить `.streamlit/config.toml` под новую двусистемную палитру (`Diffracta Dark` на базе `#0D1117`/`#121721`/`#161C27` со стально-голубым акцентом `#3898EC` и «фарфоровую» `Diffracta Light` на `#F4F6FA`/`#EBF0F6`/`#FFFFFF` с акцентом `#1D78D1`), задать `color-scheme` и 100% CSS-покрытие системных виджетов Streamlit (`stAlert`, `stFileUploaderDropzone`, `stSlider`, `stCodeBlock`, `[data-baseweb="tag"]`, `stExpander`, кнопки сворачивания сайдбара, `stDataEditor` в светлой теме) без внешних CDN.
- [x] Реализовать нативный HTML-компонент таблиц `render_styled_table()` / `build_styled_table_html()` в `ui/components.py` с липкой шапкой, `tabular-nums`, HTML-экранированием данных и научными индексами в заголовках (`R<sub>F</sub>`, `U<sub>iso</sub>`, `F<sub>o</sub>²/F<sub>c</sub>²`), заменив все read-only `st.dataframe()`, и добавить HTML-индексы в KPI-карточки (`R<sub>wp</sub>`, `R<sub>p</sub>`, `R<sub>exp</sub>`, `N<sub>vars</sub>`).
- [x] Убрать цветные эмодзи из `app.py`, `ui/sidebar.py` и `ui/components.py`, оформить стартовый экран-онбординг Diffracta (4 шага маршрута и чипы поддерживаемых форматов), структурировать Шаг 5 экспорта по 4 логическим секциям и обновить палитры и отступы графиков Plotly в `ui/plots.py`.
- [x] Обновить `tests/test_stage5.py`, создать `tests/test_stage11_visual_and_light_theme.py` и подтвердить прохождение всего набора `pytest tests/ -v` (0 ошибок, 0 пропусков).
- [x] **Этап 11.1 (фикс светлой темы под Streamlit 1.68 и научные формулы):** исправлены вложенные селекторы `st.expander` (`details`/`summary`/`stExpanderDetails`), все слои `stTextInputRootElement` / `stNumberInputContainer` / `[data-baseweb="input"]` / `select` + `placeholder`, кнопки `st.popover` (`[data-testid="stPopover"] button` / `button[data-testid="stPopoverButton"]`), невыбранные чекбоксы/радио (`[aria-checked="false"]`), `:disabled` для secondary/download-кнопок, адаптивная сетка онбординга (`@media` 1120px / 640px) и `code` внутри `stAlert`; реализован `format_scientific_html()` для карточек справочника, «Критика» и печатного `report.html`.

## Этап 12. Фоновая проверка обновлений и безопасный CLI-апдейтер (GitHub Releases)
- [x] Реализовать `core/updater.py` на стандартной библиотеке Python: `parse_semver`, `is_newer_version`, `UpdateCheckResult`, `check_for_updates` (GitHub Releases API с 100% устойчивостью к офлайну и `unconfigured` без сетевых запросов) и неблокирующий фоновый запуск `start_background_update_check`.
- [x] Интегрировать неблокирующий индикатор доступного обновления в шапку `app.py` (popover со статус-точкой, версиями, release notes, ссылкой на релиз и инструкцией `update.bat`, без загромождения шапки при `unconfigured`/`offline`), стили в `ui/styles.py` и кэш в `ui/sidebar.py`.
- [x] Реализовать безопасный CLI-апдейтер `scripts/apply_update.py` и обёртку `update.bat` с проверкой `SHA256` и `ENV_SCHEMA_VERSION` (без `exec`), строгим белым списком `MANAGED_FILES`/`MANAGED_DIRS` (жёсткая защита `env/`, `workspace/`, `data/`, `.git/`, `.update_backup/`), бэкапами (хранение до 3), `self-check` импорта в подпроцессе, автоматическим откатом при сбое и ручным `--rollback`; добавить `.update_backup/` в `.gitignore`.
- [x] Создать и пройти автотест `tests/test_stage12_updater.py` и подтвердить прохождение всего набора `pytest tests/ -v` (0 ошибок, 0 пропусков).

## Этап 13. Финальная подготовка к публичному релизу Diffracta v1.0.0 на GitHub
- [x] Исправлены замечания аудита Этапа 12: добавлен `.gitattributes` (жёсткий `crlf` для `*.bat` и `lf` для `*.py`), переведены все `.bat` в CRLF без BOM, исправлена хронологическая сортировка бэкапов в `scripts/apply_update.py` (`_backup_sort_key` по `created_at`/суффиксу времени вместо лексикографической сортировки версий), добавлен контраст текста в `a[data-testid="stLinkButton"]` и вывод статуса проверки обновлений в поповере темы.
- [x] Созданы `LICENSE` (MIT + Third-Party Notice и цитирование GSAS-II Toby & Von Dreele, 2013), `CHANGELOG.md` (Keep a Changelog, `1.0.0`), расширен `.gitignore` (`/*.docx`, `/*.zip`, `/SHA256SUMS.txt`).
- [x] Реализован сборщик релизных архивов `scripts/build_release.py` (`Diffracta-v1.0.0-AppCode.zip`, `--with-portable` → `Diffracta-v1.0.0-Windows-Portable.zip` без `env/.unpacked`, `SHA256SUMS.txt` и `release_manifest.json`), создан установщик `install.bat` (с `--check-only`) и обновлён `run.bat`.
- [x] Обновлён финальный `README.md`, создан и пройден приёмочный тест `tests/test_stage13_release.py` (CRLF `.bat`, `install.bat --check-only`, сборка `AppCode.zip` и сквозная установка собранного архива через `apply_update.py`), подтверждён полный прогон `pytest tests/ -v` (0 ошибок, 0 пропусков).

### Этап 14: Волна 1 стабилизации перед v1.1.0 (все 9 блокеров P0-01..P0-09, P1-02, UX-01, UX-02)
- [x] **P0-01:** Явный флаг `monochromatic: bool` в `RadiationMetadata`, одноволновой `.instprm` (`Lam:`) без тихой подстановки Kα2 и синхронизация отчётов с фактическими `hist.InstrumentParameters`.
- [x] **P0-02:** Строгое разделение Le Bail и Ритвельда (`rf=rf2=f_calc_sq=QPA=None` в Le Bail, скрытие фиктивной таблицы текстуры и атомных разделов в UI, исключение `atoms_*` и `refined_*.cif` из ZIP-пакета Le Bail).
- [x] **P0-03:** Честный расчёт QPA в `_compute_weight_fractions_pct()` без фабрикации `50/50%` и подстановки массы `1.0`; диагностика `QPA_UNAVAILABLE` в «Научном критике».
- [x] **P0-04:** Флаг устаревания `rp_result_stale` с очисткой кэша экспорта при любой мутации модели и блокировкой публикационного/быстрого экспорта до повторного расчёта.
- [x] **P0-05 & P0-09:** Транслитерация + SHA-1 суффикс для не-ASCII имён сессий, staging-валидация и атомарное присваивание в `load_data()` / `load_gpx()` (с защитой от зависания `IndexGPX` и коллизии `gpxSize`), гварды `sess.hist is not None` и `tth.size > 0`.
- [x] **P0-06 & P0-08:** Атомарные бэкапы `.tmp_backup_*` с SHA-256 манифестом, полная верификация `restore_backup()` до удаления целевых каталогов, allowlist HTTPS GitHub URL, отказ от `zipball_url` fallback, обязательный `SHA256SUMS.txt` для сетевых обновлений, лимиты скачивания и zip-bomb, проверка блокировки файлов и безопасная отложенная замена `update.bat.new` в `update.bat` (CRLF без BOM).
- [x] **P0-07:** Корректный разбор 8-символьных полей `(I2, I6)` GSAS `CONST STD` и отказ от слепой эвристики FullProf `INS=1` с информативным `ValueError`.
- [x] **P1-02:** Вычисление `max_shift_esd` строго по последнему циклу (`lastShifts / sigma`) без смешивания с кумулятивным `Max shft/sig`.
- [x] **UX-01 & UX-02:** Поле «Начальный SH/L» на Шаге 3 и мягкое неблокирующее предупреждение (`P1_LARGE_ATOM_MODEL`) при добавлении фазы `P 1` с `> 50` атомами.
- [x] Создан и пройден регрессионный набор `tests/test_stage14_p0_hardening.py` (исключительно в `tmp_path`) и полный прогон `pytest tests/ -v` (0 failed).

### Этап 15: Волна 2 стабилизации перед v1.1.0 (все 22 пункта P1-01 и P1-03..P1-23)
- [x] **Группа A (`core/dron_parser.py`, `core/phase_analysis.py`, `core/diagnostics.py` — P1-01, P1-03, P1-09, P1-10, P1-11, P1-12):**
  - Оценка $\sigma^2/I$ методом вторых разностей (`estimate_noise_variance_ratio`) без искажения сырых интенсивностей и предупреждение `NON_POISSON_COUNTS`.
  - Парсеры: поддержка Fortran `D/d`, приоритетный якорь `Result vector:`, запрет смешанных 2/3-колоночных строк, чтение излучения из комментариев `.xy`, отклонение обрезанных GSAS `BANK` и 2-строчных `INS=0`, точность `:.12g`/`:.10g` в `save_as_xye()`; `CTHM=0` → `Polariz.=1.0`, запрет отрицательных `CTHM`/`S_L`/`D_L` и 2-строчных `.irf`, диагностические предупреждения для `NPROF=5` (`max|ΔH|`, `max|Δη|`), расхождения длин волн и `THRG`.
  - Фазовый анализ и «Научный критик»: маскирование `excluded_regions` до оценки фона/шума, учёт дублета $K\alpha_2$ и фильтр слабых $F_c^2$ в `detect_experimental_peaks()`; защита текстуры от единичного выброса ($\ge 2$ отклоняющихся рефлекса), критерий $3\sigma$ для `March–Dollase`, отключение подсказки текстуры при несходимости/ошибках; новые диагностики `NON_FINITE_VALUES`, `RWP_INCOMPARABLE_STEPS`, `PROFILE_DEGENERACY`, `NEGATIVE_TRANSPARENCY` и `NOT_CONVERGED` при `max_shift_esd=None`.
- [x] **Группа B (`core/gsas_engine.py`, `ui/sidebar.py`, `ui/components.py`, `app.py` — P1-04..P1-08, P1-13..P1-17):**
  - Анизотропные ADP: точное распространение ковариации $\sigma^2(U_{\text{eq}}) = J C J^T$ (`compute_ueq_esd_from_covariance`) без наивной формулы и автоперевод `A → I` в `set_atom_refinement()`; выборочный сброс `Equiv` только при отключении атома внутри ограничения и построчное применение изменений в `render_atoms_editor()`.
  - Согласованный $R_{\text{exp}} = R_{\text{wp}} / \text{GOF}$ для одиночной гистограммы; обнуление неактивных `Shift`/`DisplaceX`/`Transparency` при смене геометрии + предупреждение в UI; симметрийно фиксированные углы ячейки с `refined=False, esd=None`.
  - Надёжность сессий: потоковая блокировка `_GSAS_LOCK` (`RLock`), защита `add_phase()` бэкапом, атомарный `history_meta.json`, полный откат `run_refinement()` при сбое `get_results()`/`_record_checkpoint()`, персистентность `DiffractaRefineScale`, сохранение расчёта при `rollback(0)` загруженного `.gpx`, `export_gpx_path(save=False)`, `save_state()` и перехват ошибок на мутациях UI, изоляция фаз активной гистограммы в многогистограммном `.gpx` и сброс `newLeBail` при переключении `rietveld → lebail` и расширении `limits`.
- [x] **Группа C (`core/exporter.py`, `core/updater.py`, `scripts/apply_update.py`, `update.bat`, `environment.yml`, `ui/plots.py` — P1-18..P1-23):**
  - Однопроходный `_escape_latex()` (корректный math mode для $\chi^2$, $R_F^2$, $R_{\text{wp}}$, $10^{-6}$, без `\textbackslash\{\}`), экранирование `|` и переносов строк в Markdown; исключение `excluded_regions` из расчёта `ylim`, разрыв кривых и штриховка на Matplotlib-графике, столбцы `used_in_fit`, `sigma`, `weight` в `fit_curves.csv`; регистронезависимо уникальные имена CIF/`atoms_*`, `TemporaryDirectory`, пометка структурного `quickmode` CIF и научная нотация `format_val_esd()` при `prec_exp > 0` (Acta Cryst. C §2.15).
  - Апдейтер и стек: включение `run_self_check()` в блок автоотката, взаимоисключающая CLI-группа (`--check-only`/`--zip`/`--rollback`), SemVer 2.0.0 pre-release, защита гонки фоновых потоков по поколению, защита `move /y update.bat.new` условием `EXIT_CODE==0` в `update.bat`; закрепление `pyarrow>=15,<23` в `environment.yml`, проверка `pyarrow` + `load_gsasii_scriptable()` в `run_self_check()`, дружелюбный экран `EngineError` в `app.py`, динамический floor в log-шкале Plotly и определение `is_cubic` строго по `crystal_system`.
- [x] Создан и пройден регрессионный набор `tests/test_stage15_p1_fixes.py` (исключительно в `tmp_path`) и полный прогон `pytest tests/ -v` (0 failed).

### Этап 16: Волна 3 полировки и подготовка релиза v1.1.0 (все 7 пунктов P2-01..P2-07)
- [x] **P2-01 & P2-02:** Ленивый HTML-отчёт во вкладке «Результаты и фазы» (`btn_gen_quick_report_html`), лёгкий `get_ui_flags_snapshot()` в `core/gsas_engine.py` для сайдбара, переиспользование таблиц в `build_export_bundle_artifacts()` и автоинвалидация кэша Шага 5 по `settings_key` при смене настроек экспорта.
- [x] **P2-03:** Единый временный `_in_progress_backup.gpx` вместо накопления `pre_step_*.gpx`, очистка в `finally:` / `rollback()` и фильтрация только `step_\d+\.gpx` в `_ensure_project_healthy()`.
- [x] **P2-04 & P2-05:** Декомпозиция `ui/sidebar.py` (`render_sidebar()` → 7 модульных хелперов) и `core/diagnostics.py` (`RietveldCritic.analyze()` → 9 независимых чекеров); SVG `go.Scatter` для штрихов Брэгга и непокрытых пиков; удаление мёртвого CSS (`.rp-delta-good`/`.rp-delta-bad`) и `get_glossary_keys()`; уточнение формул Hill–Howard/GSAS-II (`phase_fraction`), Levenberg–Marquardt (`damping`) и Bérar–Lelann / $3\sqrt{2}\cdot\sigma$ (`esd`) в `core/glossary.py`.
- [x] **P2-06:** Единый `scripts/find_env.bat` (CRLF без BOM, без `EnableDelayedExpansion`, динамический поиск `mamba`/`conda` и автозапуск `conda-unpack`), рефакторинг `run.bat`, `update.bat` и `install.bat`, удаление `RietveldPilot_Portable` из `scripts/build_release.py` и чистка бренда в тестах Этапов 1–9.
- [x] **P2-07 & v1.1.0:** Полная изоляция всех тестов в `tmp_path` (`tests/conftest.py`, `DIFFRACTA_WORKSPACE_DIR`), `pytest.ini`, независимый от GSAS-II unit-набор `tests/unit/test_core_unit.py`, `.github/workflows/ci.yml`, `tests/test_stage16_p2_polish.py`, `APP_VERSION = "1.1.0"` при неизменном `ENV_SCHEMA_VERSION = 1`, обновление `CHANGELOG.md` и тестовая сборка `Diffracta-v1.1.0-AppCode.zip` + `SHA256SUMS.txt`.
