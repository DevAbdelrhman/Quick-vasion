# Quick-Vasion

Quick-Vasion هو مشروع بايثون لفهم الفيديو واستخراج **Spatial-Temporal Scene Graphs**: الصور المتتالية والكائنات فيها والعلاقات بينها عبر الزمن. المشروع يحوّل الوصف النصي للفيديو إلى مواصفات منطقية، ويقارن محتوى المشهد بالكلام باستخدام CLIP، ثم يستخدم **Scallop** لربط الاحتمالات بنتائج منطقية قابلة للتفسير.

## الملكية

- **الفريق:** SCAR Group Team
- **البريد:** Dev.Abdelrhman@icloud.com
- **الجامعة:** Sphinx University

---

# 1. فكرة المشروع بالكامل

## 1.1 تجهيز الفيديو والكائنات

يتم قراءة الفيديو ثم:

1. استخراج الإطارات بمعدل FPS محدد.
2. اكتشاف الكائنات باستخدام SAM2 و/أو SAM2 مع GroundingDINO.
3. حفظ أقنعة كل كائن، صندوقه المحيط، ومعرّفه داخل كل إطار.
4. تتبع الكائنات عبر الإطارات حتى يتغير اسمها أو متغيرها بأقل قدر ممكن.

النتيجة النهائية هى أقنعة ثنائية لكل كائن في كل إطار، وليست فقط صناديق ثابتة.

## 1.2 تحويل الوصف النصي إلى منطق

يتم إدخال عنوان أو وصف مثل:

> person is picking a cup and then walking to the table

ثم GPT يحوله إلى مواصفات منطقية مكانية وزمنية، مثل:

- أسماء الكائنات أو الثوابت مثل `person` و`cup`.
- أفعال/صفات أحادية مثل `holding`.
- علاقات ثنائية مثل `next to` أو `on`.
- متغيرات تربط الكائنات خلال الإطارات.
- عبارات زمنية مثل `Global`, `Finally`, `Until`, و`Next`.

ملف `laser/preprocess/GPTSpecs_2.py` يحوّل الاستجابة إلى شجرة أو معاملات قابلة للتحويل إلى Scallop، بينما ملف `ltl.scl` يحدد قواعد ربط هذه الصيغة بالمشهد.

## 1.3 ترميز الكائنات والكلام بصرياً ولغوياً

موديل `PredicateModel` يستخدم عدة نسخ CLIP:

- نسخة للكائنات والأسماء مثل `person`, `cup`.
- نسخة للصفات والأفعال الأحادية مثل `holding`, `sitting`.
- نسخة للعلاقات الثنائية مثل `next to`, `on`, `touching`.

لكل كائن يتم:

1. قصه باستخدام mask/bbox.
2. إزالة أو تبييض الخلفية حسب الإعدادات.
3. إدخاله إلى CLIP للحصول على خصائص بصرية.
4. حساب التشابه بين الخصائص المرئية والخصائص النصية للكلمات والعلاقات.

النتيجة هى احتمالات للكلاسات والأفعال والعلاقات.

## 1.4 الدمج المنطقى بـ Scallop

يتم تجهيز بيانات احتمالية للمشهد:

- `sg_unary_atom(predicate, frame, object)`
- `sg_binary_atom(predicate, frame, subject, object)`
- `name(object, name)`
- `variable(variable)`
- `time(frame)`

بعد ذلك يطبق `ltl.scl` الشروط الزمنية والمنطقية ويولد منطق المطابقة، مثل:

- `Global`: الشرط يجب أن يحقق في كل الإطار.
- `Finally`: الشرط يجب أن يتحقق مرة على الأقل.
- `Until`: الشرط الأول يستمر حتى يتحقق الثاني.
- `Next`: الانتقال إلى الإطار التالي.
- `And`, `NegUnary`, `NegBinary`, `Neq`: المنطق الإضافي.

التدريب يعلم CLIP ويصعّد أو يخفض احتمالات التنبؤ بحسب نجاح أو فشل المطابقة المنطقية.

## 1.5 تدريب الموديل وإنتاج النتيجة

تمر عملية التدريب والتقييم عبر مراحل واضحة:

1. تحميل batch من الفيديو والأقنعة والمواصفات السلبية والإيجابية.
2. حساب تشابهات CLIP للكائنات والأفعال والعلاقات الثنائية.
3. إدخال النتائج واحتمالات المشهد إلى محرك الاستدلال Scallop.
4. مقارنة النتيجة المنطقية بالمواصفة المطلوبة وإنتاج درجات المطابقة.
5. تحديث أوزان CLIP بأخطاء المطابقة، أو حفظ أوزان الموديل عند التقييم.

بعد التدريب يستطيع المشروع:

- تصنيف الكائنات داخل المشهد.
- توقع الأفعال والصفات الأحادية.
- توقع العلاقات الثنائية مثل `holding` و`next to`.
- تحديد الإطارات الزمنية التي تحقق المواصفة.
- قبول أو رفض وصف نصى وفق توافقه مع الفيديو.

---

# 2. تدفق الملفات الأساسي

```text
الوصف/الفيديو
    ↓
preprocess_captions.py / GPTSpecs_1.py
    ↓
GPTSpecs_2.py
    ↓
NegativeSampler.py
    ↓
SAM2 / GroundingDINO preprocessing
    ↓
LLaVADataset / OpenPVSGDataset / VidVRD / ActionGenome
    ↓
PredicateModel + ltl.scl
    ↓
train_sgclip.py أو eval_sgclip.py
```

---

# 3. شرح المجلدات والملفات

## الملفات الرئيسية في الجذر

| الملف | وظيفته |
| --- | --- |
| `setup.py` | تعريف حزمة بايثون باسم `quick-vasion`; يحدد المكتبات الأساسية وبيانات ملكية الحزمة. |
| `test.py` | Smoke test بسيط يجرب استيراد حزمة `laser`. |
| `README.md` | دليل المشروع، المعمارية، أسماء الملفات، وشروط التشغيل. |
| `.gitignore` | يمنع تتبع بيانات التدريب والـ checkpoints والملفات المترجمة وبيئات النظام. |

## حزمة `laser/`

### ملفات المستوى الأعلى

| الملف | وظيفته |
| --- | --- |
| `laser/__init__.py` | يعرّف الحزمة الرئيسية `laser`. |
| `laser/loading.py` | قراءة الفيديو والإطارات، قراءة الأقنعة وتحويلها إلى bounding boxes. |
| `laser/utils.py` | ثوابت الكائنات والعلاقات، دوال القياس، العمليات العامة، وقوائم الكلمات المستخدمة في التدريب والتقييم. |

### `laser/models/`

| الملف | وظيفته |
| --- | --- |
| `llava_clip_model_v3.py` | الموديل الرئيسي PyTorch؛ يحتوي ثلاث نسخ CLIP للأسماء والصفات والعلاقات، ومعالجة Masks، حساب التشابه، Gradient checkpointing، وإنتاج logits. |
| `llava_clip_model_v3_jax.py` | نسخة JAX من منطق الموديل للتجارب التي تحتاج تشغيلاً أسرع أو متوافقة مع JAX. |
| `model_utils.py` | دوال معالجة الصور والـ masks: تبييض الخلفية، قص الكائن، تلوين subject/object، وتحويل bbox إلى crop. |
| `example_jax_usage.py` | مثال تنفيذي يوضح تحميل واستخدام نسخة JAX. |
| `__init__.py` | تعريف حزمة الموديلات. |

**منطق الموديل:**

1. تحويل أسماء الكائنات والكلمات النصية إلى text embeddings.
2. قص الكائن من الإطار إلى صورة مركزة عليه.
3. تحويل الصورة إلى image embeddings.
4. تطبيع المتجهات وحساب cosine similarity مضروباً بـ CLIP logit scale.
5. تمرير الاحتمالات إلى Scallop عند تدريب أو اختبار المواصفات المنطقية.

### `laser/training/`

| الملف | وظيفته |
| --- | --- |
| `llava_base_dataset.py` | يربط JSON الداتا بالمسارات الحقيقية للفيديو والأقنعة والمواصفات، ويتأكد من اكتمال العناصر المطلوبة. |
| `llava_dataset.py` | معالجة العينة الواحدة: تحميل الفيديو، أخذ عينات الإطارات، تغيير الحجم، تصفية الأقنعة، توليد object pairs، وإنشاء batch للعالم. |
| `scl/ltl.scl` | برنامج Scallop الذي يعرّف temporal/formula types وقواعد مطابقة المشهد المنطقي. |
| `__init__.py` | تعريف حزمة التدريب. |

منطق `LLaVADataset`:

- يختار نقطة بيانات ويقرأ mask `.pkl`.
- يختار حتى `max_video_len` إطاراً بشكل متساوي.
- يفلتر الأقنعة الفارغة والصغيرة.
- يحتفظ بأكبر عدد محدد من الكائنات في الإطار.
- يحول mask إلى bbox.
- ينشئ أزواج كل الكائنات لتوقع العلاقات الثنائية.
- يدعم negative specifications وnegative keywords عند تفعيلها.

### `laser/evaluation/`

| الملف | وظيفته |
| --- | --- |
| `openpvsg_base_dataset.py` | تجهيز ومشاركة بيانات مجموعة OpenPVSG، وتجزئة train/test، وفهارس الكلاسات والأشياء والعلاقات. |
| `openpvsg_dataset.py` | تحميل فيديو OpenPVSG ومختلف mask directories، قص الإطار الزمنى، وربط العلاقات بالحقيقة الأرضية. |
| `vidvrd_dataset.py` | تحميل فيديو VidVRD وفئات المشاهد والعلاقات الخاصة به للتحليل والتقييم. |
| `action_genome_dataset.py` | تحميل Action Genome، وتحويل object trajectories والعلاقات إلى صيغة dataset موحدة. |
| `__init__.py` | تعريف حزمة التقييم. |

آلية التقييم العامة:

1. تحميل Ground Truth للكلاسات والعلاقات.
2. تشغيل موديل التنبؤ.
3. ترتيب النتائج حسب الاحتمالية.
4. حساب Precision وRecall عند top-1 وtop-5 وtop-10 وغيرها.
5. مقارنة الكائنات والعلاقات بفترتها الزمنية.

### `laser/preprocess/`

| الملف | وظيفته |
| --- | --- |
| `MainData.py` | يقسم الفيديو إلى segments ويحسب start_frame/end_frame ويكتب وصف الداتا كـ JSON. |
| `GPTSpecs_1.py` | يرسل batch من الكابشنات إلى GPT ويطابق كل نتيجة بأقرب video ID ويوزع النتائج JSON/JSONL. |
| `GPTSpecs_2.py` | parser لـ STSL: يحول JSON إلى logical formulas، predicates، unary/binary atoms، temporal windows، ومنطق قابل للإرسال لـ Scallop. |
| `NegativeSampler.py` | يستخدم spaCy لإنشاء كلمات وكائنات وعلاقات سالبة دلالياً للتعلم الـ contrastive. |
| `prompts.py` | نماذج Pydantic وقوالب prompts المستخدمة في استخراج المواصفات. |
| `mask_generation.py` | التكامل مع SAM2: تحميل الفيديو، إنشاء masks، تتبعها عبر الإطارات، وحفظ نتائج التتبع والـ visualization. |
| `mask_generation_grounding_dino.py` | دمج GroundingDINO مع SAM2، واستخدام object detections وIoU للربط وتتبع الكائنات. |
| `mask_generators.py` | builder وحالات تشغيل بسيطة لـ SAM2 mask generators. |
| `parallel_gdsam2.py` | تجهيز parallel batch وGroundingDINO/SAM2 من عدة عمليات أو موارد. |
| `utils.py` | دوال رسم masks، الكتابة بالفيديو، تحويل mask إلى bbox، visualization، ويولع أدوات الصورة المستخدمة في preprocessing. |
| `README.md` | تعليمات قديمة التفصيلية لتجهيز Datasets وSAM2 وVideoLLaMA2 وGPT. |
| `__init__.py` | تعريف حزمة المعالجة المسبقة. |

**التدفق المنطقي للتجهيز:**

```text
caption
  -> GPTSpecPart1: استخراج أسماء وأفعال وعلاقات
  -> GPTSpecPart2: تحويل الاستجابة إلى STSL
  -> NegativeSampler: إضافة أمثلة سلبية
  -> SAM2/GroundingDINO: إضافة object masks
  -> Dataset: دمج النص والمنطق والرؤية
```

---

# 4. مجلد `scripts/`

| الملف | وظيفته |
| --- | --- |
| `preprocess_captions.py` | نقطة تشغيل لتجهيز captions والمواصفات وتجميع pipeline المعالجة النصية. |
| `preprocess_masks_sam2.py` | تشغيل SAM2 على مجموعة LLaVA: قراءة الفيديو، إنشاء masks، تتبعها، حفظ `.pkl`، وملفات visualization. |
| `preprocess_masks_gdsam2.py` | معالجة متعددة المجموعات بـ GroundingDINO وSAM2؛ يدعم ActionGenome, VidVRD, VidOR, ActivityNet, FineAction, LLaVA, وMSRVTT. |
| `train_sgclip.py` | التدريب الرئيسي: DDP، Scallop forward/reasoning، loading البيانات، negative losses، وcheckpoint/model saving. |
| `eval_sgclip.py` | التقييم PyTorch/Dataset: تحميل checkpoint، تشغيل inference، Precision/Recall، وحفظ تقرير. |
| `eval_sgclip_jax.py` | تقييم النسخة JAX ومقارنةها بالنتائج المنطقية للرؤية والنص. |
| `convert_model.py` | تحويل checkpoint كامل إلى weights-only أو state dict للاستخدام والتقليل من الملفات. |
| `llava_clip_model_v3.py` | compatibility wrapper لاستيراد الموديل. |

## أهم سكريبتات التشغيل

```bash
# تأكد من تثبيت البيئة أولاً
python -m pip install -e .

# اختبار الاستيراد
python test.py

# التدريب الرئيسي
python scripts/train_sgclip.py

# تقييم PyTorch
python scripts/eval_sgclip.py

# تقييم JAX
python scripts/eval_sgclip_jax.py

# استخراج masks بـ SAM2
python scripts/preprocess_masks_sam2.py

# GroundingDINO + SAM2 لمجموعة محددة
python scripts/preprocess_masks_gdsam2.py --dataset vidvrd
```

---

# 5. مجلد `demo/`

| الملف/المجلد | وظيفته |
| --- | --- |
| `inference.ipynb` | Notebook تفاعلي لتجربة SAM2/GroundingDINO وكتابة الفيديو وقراءة الموديل. |
| `llava_clip_model_v3.py` | compatibility wrapper للنوتبوك. |
| `vis_utils.py` | دوال مساعدة للعرض والمرئيات داخل الديمو. |
| `new_videos/`, `videos/`, `results/` | عينات فيديو ومدخلات ومخرجات GIF/MP4 لعرض النتائج. |

يحتوي دفتر الملاحظة على نماذج مكتوبة قديمة لها مسارات `/home/jianih/...`؛ لذلك قبل تشغيله بدقه يجب تحديث مسارات الفيديو والموديلات إلى مسارات الجهاز الحالي.

---

# 6. مجلد `environments/`

| الملف | وظيفته |
| --- | --- |
| `laser_env.yml` | Conda environment للبايثون والمكتبات الأساسية للتشغيل والتجربة. |
| `laser_train_env.yml` | بيئة Conda أكثر اكتمالاً للتدريب، وتحتوي نسخة الحزم المثبتة prefix. |
| `Dockerfile` | صورة Docker مبنية على PyTorch/CUDA، وتثبيت ffmpeg وOpenCV والحزم الأدنى للتشغيل. |

إنشاء بيئة Conda:

```bash
conda env create -f environments/laser_env.yml
conda activate laser_env
```

---

# 7. منطق التدريب بالتفصيل

`Trainer` في `scripts/train_sgclip.py` يقوم بالخطوات التالية لكل batch:

1. قراءة الفيديو والإطارات والأقنعة من `LLaVADataset`.
2. استخراج خصائص النص للكائنات والأفعال والعلاقات.
3. قص الكائنات وتهيئة صورها.
4. حساب تشابهات CLIP واستخدامها كبوابات احتمالية.
5. إرسال القائمة إلى Scallop.
6. تحويل STSL Specifications إلى بيانات Scallop.
7. حساب درجات المطابقة الإيجابية والسلبية.
8. استخدام نموذج anomaly/negative losses عند تفعيل الخصائص.
9. تحديث الأوزان عبر distributed training إن كان DDP مفعلاً.
10. حفظ checkpoints وتقارير كل فترة محددة.

الخسائر المتاحة تشمل:

- مطابقة المواصفة الإيجابية.
- negative specifications من بيانات مختلفة.
- negative entities.
- negative unary predicates.
- negative binary predicates.
- windowed temporal specifications.
- foreground loss.

---

# 8. بنية الداتا المتوقعة

المشروع لا يحمل المجموعات كاملة. المسارات المتوقعة نسبياً داخل مجلد `data/` هي:

```text
data/
├── LLaVA-Video-178K-v2/
│   ├── LLaVA_0_30_s.json
│   ├── gpt_specs1...
│   ├── gpt_specs2...
│   ├── nl2spec/
│   ├── models/
│   ├── reports/
│   └── checkpoints/
├── vidvrd-dataset/
├── openpvsg/
└── ActionGenome/
```

يكون تسجيل الداتا المتوقع عادةً:

```json
{
  "id": "video-id",
  "caption": "text description",
  "video": "path/to/video.mp4",
  "data_source": "dataset-name"
}
```

outputs الأقنعة محفوظة كـ `.pkl` وتحتوي object_id وmask/bbox لكل إطار.

---

# 9. التثبيت والتشغيل

متطلبات أساسية:

- Python 3.10 أو أحدث
- PyTorch وCUDA إن كانت هذه بيئة GPU
- OpenCV
- Transformers وCLIP
- Scallop
- JAX فقط عند استخدام ملفات JAX

التثبيت الحزمة:

```bash
python -m pip install -e .
python test.py
```

---

# 10. ملاحظة عن المسارات

المشروع يحتوي مسارات قديمة مرتبطة ببنى معدات أو بيئات مختلفة. قبل التشغيل، تحقق من:

- مسارات الداتا في `scripts/train_sgclip.py`.
- مسارات الداتا في `scripts/eval_sgclip.py`.
- checkpoint path في `scripts/convert_model.py`.
- SAM2 checkpoints في scripts preprocessing.
- مسارات GroundingDINO وSAM2 في `laser/preprocess`.
- مسارات `/home/...` داخل notebook لأن هذا الدليل نسبي لمحتوى أصلي وليس مساراً مضموناً.

---



---

# 4. OpenPVSG Object Classification (integrated)

The OpenPVSG classification stage uses the repository's existing video and panoptic-mask structure. It isolates each non-background instance crop and predicts its OpenPVSG category. The top-k predictions are fused into the existing per-object category map used by Quick-Vasion's scene-graph candidate selection.

## Models

- **CustomCNN:** custom CNN trained from scratch.
- **ResNet18:** transfer-learning comparison, initialized with ImageNet weights by default.
- The classifier output vocabulary is loaded dynamically from the OpenPVSG annotation JSON (thing + stuff classes), not hard-coded to ten classes.
- The classifier remains frozen when attached to the CLIP/Scallop pipeline. Existing CLIP category, unary, and binary branches remain active.

## Expected data layout

    data/openpvsg/
    ├── pvsg.json
    ├── VidOR/videos/ and VidOR/masks/
    ├── EpicKitchen/videos/ and EpicKitchen/masks/
    └── Ego4D/videos/ and Ego4D/masks/

The actual annotation filename may be passed through --annotation-file. Video and mask names must match the conventions used by OpenPVSGBaseDataset.

## Train both architectures

    python scripts/train_object_classifier.py --dataset-dir data/openpvsg --annotation-file pvsg.json --architectures custom_cnn resnet18 --epochs 50 --early-stopping-patience 5 --batch-size 32

Best and last checkpoints, class mapping, and epoch histories are saved under checkpoints/object_classifier/. Training runs for up to 50 epochs and uses early stopping with a default patience of 5 epochs based on validation loss. ResNet18 downloads ImageNet weights on its first run; use --no-pretrained to disable that.

## Evaluate a checkpoint

    python scripts/evaluate_object_classifier.py --dataset-dir data/openpvsg --annotation-file pvsg.json --checkpoint checkpoints/object_classifier/best_resnet18.pth --phase val --output-dir reports/object_classifier

Use --phase test only if the annotation JSON contains a test split. The report includes accuracy, top-5 accuracy, per-class precision/recall/F1, confusion matrix, and model-only latency.

## Fuse the trained classifier into Quick-Vasion

    python scripts/eval_sgclip.py --dataset openpvsg --object-classifier-checkpoint checkpoints/object_classifier/best_resnet18.pth --object-classifier-topk 5 --object-classifier-weight 0.5

The classifier option is disabled by default; omitting its checkpoint preserves the original CLIP-only behavior. Scores are fused at the object-category stage, before the existing category candidates are used to filter relation pairs.

**Note:** training and quality evaluation require the user's local OpenPVSG videos, masks, and annotation file. Classes without training examples are reported and cannot be learned in that run.
