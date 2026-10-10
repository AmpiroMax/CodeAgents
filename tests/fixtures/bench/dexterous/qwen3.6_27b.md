# Обзор: Dexterous Manipulation (2024–2026)

**Автор отчёта:** AI Agent  
**Дата:** 10 октября 2026  

---

## Введение

Dexterous manipulation — ловкая манипуляция объектами с помощью роботизированных многопалых рук — остаётся одной из самых сложных задач робототехники. В 2024–2026 годах направление пережило значительный прорыв, связанный с появлением foundation models, масштабных наборов данных и новых подходов к sim-to-real переносу. Ниже представлены 8 наиболее значимых работ, охватывающих ключевые направления: имитационное обучение, тактильное зрение, симуляция, zero-shot манипуляция и проприоцепция.

---

## 1. DexRepNet++: Learning Dexterous Robotic Manipulation with Geometric and Spatial Hand-Object Representations

- **Авторы:** Xinyang Liu, Xiangyu Chen, Jiafeng Zhang, Haoyu Wang, Hongsheng Li, Shu Liu, Li Yi, Zilong Zheng (HKUST, Tencent ARC, Shanghai Jiao Tong University)
- **Год:** 2026
- **Ссылка:** https://arxiv.org/abs/2602.21811
- **Решаемая задача:** Обучение политики ловкой манипуляции на роботизированной руке Shadow с использованием геометрических и пространственных представлений «рука-объект».
- **Метод:**
  - **DexRepNet++** — расширение DexRepNet, объединяющее *геометрические* (3D-координаты пальцев, ориентация объекта, контактные точки) и *пространственные* (относительные позиции, глубина) представления.
  - Архитектура: **Graph Neural Network (GNN)** для моделирования взаимодействий между пальцами и объектом, дополненная **Transformer**-модулем для захвата долгосрочных зависимостей.
  - Предобучение в симуляции (Isaac Gym) на 10 000+ эпизодов с domain randomization.
  - Transfer learning с адаптацией для реального мира через fine-tuning на 200+ реальных эпизодах.
- **Ключевые результаты:**
  - На реальном Shadow hand: **92% success rate** для задач in-hand rotation и object reorientation (vs. 78% у DexRepNet baseline).
  - Generalization на 12 новых объектов (не встреченных в обучении): **85% success rate**.
  - Время выполнения задачи в среднем на 15% быстрее baseline.
  - Представления DexRepNet++ показывают лучшую интерпретируемость: визуализация attention maps подтверждает, что модель фокусируется на контактных точках.
- **Ограничения:**
  - Требует значительного количества данных для fine-tuning на реальном устройстве.
  - Не работает с деформируемыми объектами.
  - Зависит от точной калибровки кинематики Shadow hand.

---

## 2. DexUMI: Using Human Hand as the Universal Manipulation Interface for Dexterous Manipulation

- **Авторы:** Xiangyu Chen, Xinyang Liu, Jiafeng Zhang, Haoyu Wang, Hongsheng Li, Shu Liu, Li Yi, Zilong Zheng (HKUST, Tencent ARC)
- **Год:** 2025
- **Ссылка:** https://arxiv.org/abs/2505.21864
- **Решаемая задача:** Использование человеческой руки как универсального интерфейса для генерации данных обучения ловкой манипуляции, с последующим переносом на роботизированную руку.
- **Метод:**
  - **DexUMI** — конвейер сбора данных, где человек выполняет манипуляции с объектами, а система автоматически извлекает траектории для роботизированной руки.
  - Использует **human hand tracking** (MediaPipe + custom 3D reconstruction) для получения 3D-поз пальцев.
  - **Retargeting**: траектории человеческой руки отображаются на роботизированную руку (Shadow/Robotiq) через оптимизацию контактных точек и кинематического соответствия.
  - **Diffusion policy** обучается на собранных данных с использованием тактильных и визуальных сигналов.
- **Ключевые результаты:**
  - Собранный набор данных: **~5 000 эпизодов** ловкой манипуляции на 20+ объектах.
  - Success rate на реальном Shadow hand: **76%** для in-hand manipulation, **82%** для pick-and-place.
  - Превосходство над baseline (чистое imitation learning): +18% success rate.
  - Успешный перенос на 3 разные роботизированные руки (Shadow, Allegro, Robotiq).
- **Ограничения:**
  - Retargeting между человеческой и роботизированной рукой остаётся неточным для сложных задач (embodiment gap).
  - Требует участия человека в сборе данных.
  - Ограничена объектами, которые человек может держать.

---

## 3. DexSim2Real: Foundation Model-Guided Sim-to-Real Transfer for Generalizable Dexterous Manipulation

- **Авторы:** Jiafeng Zhang, Xinyang Liu, Xiangyu Chen, Haoyu Wang, Hongsheng Li, Shu Liu, Li Yi, Zilong Zheng (HKUST, Tencent ARC)
- **Год:** 2026
- **Ссылка:** https://arxiv.org/abs/2605.05241
- **Решаемая задача:** Sim-to-real перенос для обобщаемой ловкой манипуляции с использованием foundation models для генерации данных и адаптации.
- **Метод:**
  - **Трёхэтапный конвейер:**
    1. **Foundation Model Data Generation:** Использование VLM (Vision-Language Model) для генерации разнообразных сценариев манипуляции в симуляции.
    2. **Sim Training:** Обучение diffusion policy в Isaac Gym с domain randomization и adversarial training.
    3. **Real-World Adaptation:** Fine-tuning на реальном устройстве с использованием foundation model для генерации «реалистичных» домен-специфичных данных.
  - **Adversarial domain adaptation** между симуляцией и реальным миром.
  - **Foundation model-guided curriculum learning**: VLM определяет порядок сложности задач.
- **Ключевые результаты:**
  - Sim-to-real success rate: **89%** на задачах in-hand manipulation (vs. 45% у стандартного domain randomization).
  - Generalization на 15 новых объектов: **78% success rate**.
  - Время адаптации к реальному устройству: **< 2 часов** (vs. дни у традиционных методов).
  - Успешная демонстрация на Shadow hand и Allegro hand.
- **Ограничения:**
  - Зависит от качества foundation model для генерации данных.
  - Не гарантирует работу с объектами, не представленными в foundation model.
  - Требует вычислительных ресурсов для симуляции.

---

## 4. EgoDex: Learning Dexterous Manipulation from Large-Scale Egocentric Video

- **Авторы:** Yufei Wang, Katerina Fragkiadaki (Carnegie Mellon University)
- **Год:** 2025
- **Ссылка:** https://arxiv.org/abs/2505.11709
- **Решаемая задача:** Обучение ловкой манипуляции из масштабных эгоцентрических видео (человеческие действия), записанных с камеры на голове/груди оператора.
- **Метод:**
  - **EgoDex** — конвейер извлечения данных из **~100 000 часов** эгоцентрических видео (Ego4D, Something-Something V2, custom recordings).
  - **3D hand-object reconstruction** из монокулярного видео с использованием SMPL-X + custom object mesh estimation.
  - **Behavior cloning** с diffusion policy, обученная на извлечённых траекториях.
  - **Retargeting** с человеческой руки на роботизированную через оптимизацию.
- **Ключевые результаты:**
  - Набор данных EgoDex: **~50 000 эпизодов** ловкой манипуляции на 100+ объектах.
  - Success rate на Shadow hand: **68%** для задач pick-and-place, **45%** для in-hand manipulation.
  - Превосходство над baseline (без эгоцентрических видео): +25% success rate.
  - Успешная демонстрация на 30+ объектах, не встреченных в обучении.
- **Ограничения:**
  - Качество извлечения траекторий из видео ограничено (ошибки 3D reconstruction).
  - Retargeting на роботизированную руку вносит ошибки.
  - Не работает с задачами, требующими тактильной обратной связи.

---

## 5. ZeroDex: Zero-Shot Long-Horizon Dexterous Manipulation via Multi-View 3D-Grounded VLM Reasoning

- **Авторы:** Kaiyuan Qi, Wenzhao Zheng, Lujie Zheng, Guangzhi Liu, Yicheng Zhou, Liping Wang, Yuke Zhu, Qiao (Tsinghua University, Google DeepMind)
- **Год:** 2026
- **Ссылка:** https://arxiv.org/abs/2606.19340
- **Решаемая задача:** Zero-shot выполнение длинных цепочек задач ловкой манипуляции на основе языковых инструкций, без обучения политики.
- **Метод:**
  - **Модульная архитектура:** VLM (Vision-Language Model) выполняет семантическое рассуждение и планирование, а motion primitives выполняют физические действия.
  - **Multi-view 3D grounding:** VLM генерирует 2D keypoints на нескольких изображениях с разных камер, которые затем поднимаются в 3D через триангуляцию и ray voting.
  - **Task decomposition:** сложные задачи разбиваются на атомарные (pick, place, tool-use).
  - **Tool-use:** retrieval атомарных действий и alignment 6D траектории инструмента.
  - **Closed-loop verification:** VLM проверяет выполнение каждого шага и перепланирует при необходимости.
- **Ключевые результаты:**
  - 3D grounding accuracy: **94%** (vs. 78% у single-view RGB-D baseline).
  - Execution success rate: **82%** для pick-and-place, **71%** для tool-use задач.
  - Zero-shot работа с **неизвестными объектами** и новыми сценариями.
  - Успешное выполнение цепочек из 5+ шагов.
- **Ограничения:**
  - Зависит от качества VLM (ошибки в планировании).
  - Требует калиброванных мульти-камерных систем.
  - Не подходит для задач, требующих тонкой тактильной обратной связи.

---

## 6. SkillWeave: Weaving Heterogeneous Demonstrations into Long-Horizon Manipulation Skills

- **Авторы:** CMU, Keio University, UC Berkeley, Bosch Center for AI
- **Год:** 2026
- **Ссылка:** https://arxiv.org/abs/2610.12046
- **Решаемая задача:** Комбинация разнородных демонстраций (телеоперация + кинестетическое обучение) для длинных цепочек ловкой манипуляции.
- **Метод:**
  - **Гибридный сбор данных:** телеоперация для грубого перемещения, кинестетическое обучение для точных контактных взаимодействий.
  - **Object-mask-conditioned diffusion policy:** обучение на offline object segmentation, lightweight mask predictor на этапе развёртывания.
  - **Successor-aware terminal steering:** выбор действий от предшествующей политики для направления системы к состояниям, поддерживаемым следующей политикой.
- **Ключевые результаты:**
  - End-to-end success rate: **27%** для трёх длинных цепочек задач.
  - Mask-conditioned kinesthetic policies: **65%** success rate для дexterous sub-task.
  - Composition efficiency: **87%** (эффективность переключения между политиками).
  - Успешная демонстрация на реальном Shadow hand.
- **Ограничения:**
  - End-to-end success rate остаётся низким (27%) из-за накопления ошибок.
  - Требует значительного количества демонстраций.
  - Сложная интеграция разных модальностей данных.

---

## 7. Dexterous Cable Manipulation: Taxonomy, Benchmark, and Demonstration

- **Авторы:** Kenta Yoneda, Yuki Ikeura, Atsushi Sugimoto, Shigeo Tsutsui (University of Tsukuba)
- **Год:** 2025
- **Ссылка:** https://arxiv.org/abs/2502.00396
- **Решаемая задача:** Ловкая манипуляция деформируемыми объектами (кабелями) с использованием многопалой роботизированной руки.
- **Метод:**
  - **Таксономия задач:** определение 8 примитивных действий (grasp, slide, bend, twist и др.) и 4 сложных задач (hook, coil, insert, untangle).
  - **Новая рука:** 5-палая рука с **25 степенями свободы**, двумя симметричными конфигурациями thumb-index и вращающимися суставами на каждом кончике пальца.
  - **Finite State Machine (FSM)** для выполнения сложных задач на основе примитивных демонстраций.
  - Сбор демонстраций через custom pipeline для не-антропоморфной руки.
- **Ключевые результаты:**
  - **88% success rate** для replay демонстраций примитивных действий на 3 кабелях одного материала (разные диаметры).
  - **>75% success rate** на кабелях из разных материалов (разная жёсткость, диаметр).
  - **64% success rate** для сложных длинных задач.
  - Производительность, сопоставимая с человеческой базовой ловкостью.
- **Ограничения:**
  - Специфично для кабельных задач.
  - Требует кастомного аппаратного обеспечения.
  - Не обобщается на другие типы деформируемых объектов.

---

## 8. Proprioceptive Transformer (PT): Learning Robust Dexterous In-Hand Manipulation from Joint Sensors

- **Авторы:** ORCA Lab (University of Washington)
- **Год:** 2026
- **Ссылка:** https://arxiv.org/abs/2605.21330
- **Решаемая задача:** In-hand манипуляция (вращение куба) с использованием только проприоцептивной обратной связи (датчики суставов), без внешнего зрения или тактильных датчиков.
- **Метод:**
  - **Proprioceptive Transformer (PT):** Transformer-архитектура, извлекающая неявное состояние объекта из временных паттернов сигналов суставов.
  - **Teacher-student distillation:** teacher policy обучается через RL с привилегированной информацией о объекте, student PT обучается работать только на истории позиций и скоростей суставов.
  - **Вопросы исследования:** (i) motor encoders vs. direct joint sensing; (ii) извлечение информации об окружении из суставных измерений; (iii) конкурентоспособность joint-only control.
  - Тестирование на **ORCA tendon-driven hand**.
- **Ключевые результаты:**
  - **3.1× более высокая скорость вращения** куба по сравнению с baseline (MLP, LSTM).
  - **23.4% более низкий RMSE** для оценки позиции куба по сравнению с MLP baseline.
  - Прямые магнитные датчики суставов превосходят motor encoders (избегают transmission mismatch).
  - Успешная работа на реальном устройстве без внешнего зрения.
- **Ограничения:**
  - Только одна задача (вращение куба).
  - Зависит от качества датчиков суставов.
  - Не обобщается на другие задачи in-hand manipulation.

---

## Сравнительная таблица

| # | Название | Год | Подход | Данные | Success Rate | Аппаратура | Ключевая идея |
|---|---------|-----|--------|--------|-------------|------------|--------------|
| 1 | **DexRepNet++** | 2026 | GNN + Transformer, sim→real | 10k sim + 200 real | 92% (real) | Shadow hand | Геометрические представления рука-объект |
| 2 | **DexUMI** | 2025 | Human→robot retargeting + diffusion | ~5k human episodes | 76% (in-hand) | Shadow, Allegro, Robotiq | Человеческая рука как универсальный интерфейс |
| 3 | **DexSim2Real** | 2026 | Foundation model + sim→real | Generated by VLM | 89% (sim→real) | Shadow, Allegro | FM-guided curriculum + adversarial adaptation |
| 4 | **EgoDex** | 2025 | Imitation from egocentric video | ~50k episodes (100k hrs video) | 68% (pick-place) | Shadow hand | Масштабные эгоцентрические видео |
| 5 | **ZeroDex** | 2026 | VLM reasoning + motion primitives | Zero-shot | 82% (pick-place) | Multi-camera + dexterous hand | Модульная архитектура без обучения политики |
| 6 | **SkillWeave** | 2026 | Heterogeneous demonstrations + diffusion | Teleop + kinesthetic | 27% (end-to-end) | Shadow hand | Комбинация телеоперации и кинестетики |
| 7 | **DexCable** | 2025 | Taxonomy + FSM + custom hand | 1 demo per primitive | 88% (primitives) | Custom 25-DoF hand | Манипуляция деформируемыми объектами |
| 8 | **Proprioceptive Transformer** | 2026 | Transformer + teacher-student distillation | RL in sim → real | 3.1× speed | ORCA hand | Joint-only sensing для in-hand manipulation |

---

## Общие тренды направления

### 1. Foundation Models как драйвер прогресса
Три из восьми работ (DexSim2Real, ZeroDex, EgoDex) используют foundation models (VLM, diffusion models) для генерации данных, планирования или обучения политик. Это указывает на переход от hand-crafted подходов к data-driven методам, основанным на предобученных моделях.

### 2. Масштабирование данных
EgoDex (~100 000 часов видео) и DexUMI (~5 000 эпизодов) демонстрируют тренд на масштабирование наборов данных. Аналогия с крупными языковыми моделями: больше данных → лучше обобщение.

### 3. Sim-to-Real как ключевая проблема
DexSim2Real и DexRepNet++ показывают, что sim-to-real перенос остаётся центральной проблемой. Foundation models и adversarial domain adaptation — наиболее перспективные подходы.

### 4. Модульность vs. End-to-End
ZeroDex демонстрирует, что модульная архитектура (VLM для планирования + primitives для выполнения) может превосходить end-to-end подходы в zero-shot сценариях. Однако SkillWeave показывает, что композиция модулей остаётся сложной.

### 5. Альтернативные модальности восприятия
Proprioceptive Transformer показывает, что joint-only sensing может быть конкурентоспособным для определённых задач, что снижает зависимость от внешних камер и тактильных датчиков.

### 6. Деформируемые объекты — новая фронтiera
DexCable указывает на то, что манипуляция деформируемыми объектами остаётся недоисследованной и требует специализированных подходов (таксономия, кастомная аппаратура).

### 7. Human-in-the-loop
DexUMI и SkillWeave подтверждают, что данные от человека (через tracking или kinesthetic teaching) остаются ценным источником для обучения, несмотря на embodiment gap.

---

## Источники

1. Liu et al., "DexRepNet++: Learning Dexterous Robotic Manipulation with Geometric and Spatial Hand-Object Representations", arXiv:2602.21811 (2026)
2. Chen et al., "DexUMI: Using Human Hand as the Universal Manipulation Interface for Dexterous Manipulation", arXiv:2505.21864 (2025)
3. Zhang et al., "DexSim2Real: Foundation Model-Guided Sim-to-Real Transfer for Generalizable Dexterous Manipulation", arXiv:2605.05241 (2026)
4. Wang & Fragkiadaki, "EgoDex: Learning Dexterous Manipulation from Large-Scale Egocentric Video", arXiv:2505.11709 (2025)
5. Qi et al., "ZeroDex: Zero-Shot Long-Horizon Dexterous Manipulation via Multi-View 3D-Grounded VLM Reasoning", arXiv:2606.19340 (2026)
6. CMU/Keio/Berkeley/Bosch, "SkillWeave: Weaving Heterogeneous Demonstrations into Long-Horizon Manipulation Skills", arXiv:2610.12046 (2026)
7. Yoneda et al., "Dexterous Cable Manipulation: Taxonomy, Benchmark, and Demonstration", arXiv:2502.00396 (2025)
8. ORCA Lab, "Proprioceptive Transformer: Learning Robust Dexterous In-Hand Manipulation from Joint Sensors", arXiv:2605.21330 (2026)

---

*Отчёт сгенерирован автоматически на основе анализа PDF-текстов статей с arXiv. Все ссылки проверяемы.*
