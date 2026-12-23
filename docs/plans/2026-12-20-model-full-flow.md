# النموذج المعياري (`modular`) كاملًا: من دخول البيانات إلى خروج الناتج

شرح للمالك بتاريخ 2026-12-20، مكتوب بالعربية بطلبه (الاستثناء من قاعدة «الوثائق بالإنجليزية»). أسماء الملفات والمفاتيح كما هي في الكود.
الفرع المقروء: `claude/confident-brown-7mdxql` (مبني على `claude/keen-galileo-pw1tkd`). الأرقام أدناه قيم **افتراضية** ما لم يُذكر غير ذلك،
والأعداد (المعاملات، عدد الرموز) **قِيست بتشغيل النموذج فعلًا** على نافذة 32 شمعة و18 ميزة.

## 0. الخريطة في سطر واحد

```
شموع خام (OHLCV)
  -> [1] خط البيانات: ميزات (18 عمود) + نوافذ 32 شمعة + تسميات (عائد المستقبل)
  -> [2] المقياس  (train_std)            (B, 32, 18)
  -> [3] تقطيع إلى رقع + Linear + مواضع   (B, 15, 32)   <- المدخل (stem)
  -> [4] الجذع (محوّل 2 طبقة | GRU | MLP)  (B, 15, 32)
  -> [5] القراءة (آخر رمز + المتوسط)        (B, 32)       = h
  -> [6] أربعة أبراج MLP                    (B, 32) x 4
  -> [7] الرؤوس: NIG + ثقة + تصنيف لكل هدف
  -> 24 ناتجًا (3 أهداف x 8 قيم)
```
(B = حجم الدفعة. بعد كل سهم شكل التنسور. 15 رمزًا بالإعداد (4، 2)، انظر القسم 3.)

## 1. دخول البيانات (قبل النموذج)

مصدر الحقيقة: `src/nig_timenet_torch/data/` و`docs/DATA_ARTIFACT_CONTRACT.md`.

| العنصر | القيمة الافتراضية | الملف |
|---|---|---|
| الإطار الزمني | شمعة 1h في الإعداد الافتراضي؛ تجارب 4h تستعمل إطار 4h | `data/settings.py` |
| طول النافذة | **32 شمعة** (`window_sizes {"1h": 32}`) | `WindowSettings` |
| الخطوة بين نافذتين | 8 شموع | `WindowSettings.stride` |
| الميزات F | **18 عمودًا** (مؤشرات pandas_ta + عائلات مخصصة + أعمدة عبر الأصول)، مع استبعاد أعمدة خام وزائدة | `FeatureSettings` |
| الأهداف | `("high","low","close")` | `TargetSettings` |
| الأفق | 1 شمعة افتراضيًا (قابل للتغيير 6/24 كما في LONGHORIZON) | `TargetSettings.horizon` |

**التسمية (label):** بنمط `return`، لكل هدف عائده من **سعره الأخير الخاص به**:
`y_close_reg = (future_close - last_close) / last_close x 100`، وكذلك high بـ`future_high_max` وlow بـ`future_low_min`
(`core/schema.py: LAST_OF / FUTURE_OF`، `data/targets.py`). تسمية التصنيف `y_<t>_class` = 1 إذا كان العائد موجبًا.
النمط `+relative` (نموذج اللوحة النسبي) يطرح وسيط عوائد كل العملات في نفس الوقت من التسمية.

**ما يدخل النموذج:** تنسور `x` بشكل **(B, T=32, F=18)**. وفي تشغيلات اللوحة تُضاف قناة طابع زمني (`group`) تُفصل داخليًا
(`split_group`) لتعريف مجموعة الصفوف التي تخص نفس الوقت.

**التقسيم والتنقية:** تدريب/تحقق/اختبار بالزمن مع فجوة تنقية (purge) وحظر (embargo)، والتحقق المتتابع (walk-forward) على 7 طيّات.

## 2. المقياس (`stems.py`، `scalers.py`)

- `input_scaler = "train_std"`: يُضبط على صفوف **التدريب** فقط (متوسط وانحراف لكل ميزة)، ثم يُطبَّق على كل الصفوف.
  قبل أول تدريب يجب استدعاء `fit_scalers(model, x_train, y_train)`، وإلا يفشل أول تمرير.
- يحسب `fit_scalers` أيضًا **مقياس التسمية `s`** (انحراف التسمية في التدريب) وبذور الحالة الأخرى (حدود الصناديق، وحدة ridge إن وُجدت).
- اختياري عند المدخل: `cross_input="relative"` (لكل شمعة: قيمتها، الفرق عن متوسط المجموعة، z داخل المجموعة، متوسط المجموعة، فتتضاعف القنوات 4 مرات)،
  و`input_extra` (نسخة مقيسة بانحراف/رمس النافذة نفسها)، و`encode` (ترميز صناديق ple/slot). كلها **مغلقة** افتراضيًا.

الخرج: (B, 32, 18).

## 3. المدخل: التقطيع إلى رمزات (`stems.py: PatchLinearStem`)

1. حشو من الأمام بصفر (بعد القياس هو متوسط التدريب) إن لم تنطبق الخطوة، فتنتهي آخر رقعة **عند أحدث شمعة** دائمًا.
2. `unfold(patch_len=4, stride=2)`: رقع من 4 شموع بخطوة 2، كل رقعة تُسطَّح إلى 4 x 18 = 72 قيمة.
3. `Linear(72 -> d_model=32)`.
4. + **مواضع مطلقة متعلَّمة** (`pos`، شكلها (1، عدد الرموز، 32))، ثم dropout 0.1.

عدد الرموز على نافذة 32: **15** بالإعداد (4، 2)، و29 بـ(4، 1)، و**32** بـ(1، 1) أي رمز لكل شمعة.
الخرج: (B, 15, 32) افتراضيًا.

## 4. الجذع (`trunks.py`)

الأنواع المسجَّلة في `registry.TRUNKS`: `transformer` (الافتراضي)، `gru`، `mlp`.

**المحوّل الافتراضي:** 2 طبقة `nn.TransformerEncoderLayer` من المكتبة، 4 رؤوس، تطبيع قبل الطبقة (`norm_first`)، تفعيل GELU،
عرض الطبقة الأمامية 2 x 32 = 64، dropout 0.1. **لا SwiGLU ولا RMSNorm ولا انحياز موضع نسبي** (هذه في النموذج القديم فقط).
- `trunk.causal=True`: قناع سببي (كل رمز يرى نفسه والأسبق).
- **جديد (D-061)، مغلق افتراضيًا:** `trunk.attention="relative_gqa"` يستبدل الانتباه بـ`RelativeGQAttention`
  (انحياز موضع نسبي متعلَّم، `n_kv_heads` اختياري، `max_rel_pos` = 16)، والبنية الباقية كما هي.

**GRU:** `nn.GRU(32, 32, num_layers)`، سببي بطبيعته. **MLP:** تسطيح كل الرموز ثم طبقات Linear+GELU (مربوط بعدد الرموز).

بعد التسلسل: `LayerNorm(32)` ثم **القراءة** (تحويل (B, P, d) إلى (B, d)):
- `last_mean` (افتراضي): `Linear(2d -> d)` + GELU على `concat(z[:, -1], z.mean(dim=1))`.
- `last`: `z[:, -1]` وحده، بلا طبقة. وهذا ما طلبتَه (آخر عنصر في محور التسلسل).

الخرج: **h** بشكل (B, 32).

## 5. الأبراج (`towers.py`)

أربعة أبراج MLP صغيرة، كل منها: `concat(reads) -> grad_scale(trunk_grad) -> [Linear(32), GELU, Dropout(0.1)] x depth(1)`.
كلها تقرأ `h` افتراضيًا (`reads=("h",)`).

| البرج | يغذي | `trunk_grad` | المعنى |
|---|---|---|---|
| `mean` | رأس المتوسط mu | 1.0 | خسارته تدرّب الجذع |
| `uncertainty` | رأس الأدلة (nu, alpha, beta) | 0.0 | طبقاته وحدها تتعلم، لا يصل تدرجه إلى الجذع |
| `confidence` | رأس الثقة | 0.0 | كذلك |
| `classification` | رأس الصعود/الهبوط | 1.0 | يدرّب الجذع |
| `decision` (اختياري) | رأس القرار (long/short/flat) | 0.0 | عند `heads.decision=True` |

`trunk_grad` يضرب التدرج الراجع عند مدخل البرج. 0 يعني أن خسارة هذا البرج **لا تصل أبدًا** إلى الجذع (عزل مطلق).
`towers.split="per_target"` يبني برجًا مستقلًا لكل هدف.

## 6. الرؤوس (`head_parts.py`، `nig_layers.py`)

لكل هدف `t` في `heads.targets` (افتراضيًا high وlow وclose):

1. **المتوسط `mu`:** `Linear(32 -> 1)` على `z.mean`، ثم x `s` (مقياس التسمية). خيارات: `mean_layer` (linear/bayes)، `mean_init` (zero)،
   `mean_scale` (own_sd)، `mean_center` (`group_median` = XSCENTER)، و`ordered_means` (يغلق افتراضيًا).
2. **رأس الأدلة (NIG):** `Linear(32 -> 3)` على `z.uncertainty`:
   `nu = softplus + 0.1`، `alpha = softplus + 2.0`، `beta = (softplus + 0.01) x s^2`.
   من هذه تُشتق (معادلات Amini): `aleatoric = sqrt(beta/(alpha-1))`، `epistemic = sqrt(beta/(nu(alpha-1)))`، كلاهما مقصوص عند 20.
3. **الثقة:** `0.05 + 0.93 x sigmoid(Linear([z.confidence, log nu, log(alpha-1), log beta]))`، حيث المدخلات الثلاثة الأخيرة مفصولة (`detach`).
4. **التصنيف:** `sigmoid(Linear(32 -> 1))`: احتمال الصعود.
5. (اختياري) **القرار:** `Linear(32 -> 3)` بثلاث قيم خام بالترتيب (long, short, flat).

**الناتج: 24 مفتاحًا لثلاثة أهداف** (8 لكل هدف)، ولكل منها شكل (B, 1):
`y_<t>` (mu) · `y_<t>_nu` · `y_<t>_alpha` · `y_<t>_beta` · `y_<t>_epistemic` · `y_<t>_aleatoric` · `y_<t>_confidence` · `y_<t>_class_logits` (احتمال، رغم الاسم).
مثال: `y_close`، `y_close_nu`، ... `y_high_class_logits`.

وحدات المخرجات: `mu` بوحدة التسمية (عائد %)، و`beta` بتربيع الوحدة.

## 7. هدف الجذع الخاص به (`objectives.py`)

`trunk_objective.kind`: `none` (افتراضي) أو `difficulty`: رأس على `h` يتنبأ بـ`log(|label − ridge| + eps)`، حيث ridge انحدار خطي مغلق الصيغة
مضبوط على التدريب. تدرجه **يصل** إلى الجذع (وهذا مقصده)، فيتعلم الجذع التقلّب ويُحتمل أن يزاحم إشارة الاتجاه الضعيفة. تحذير مكتوب في الكود.

## 8. اختياري: خبراء ومُوجِّه ونظام السوق

`experts.n_routed` > 0 يضيف خبراء موجَّهين (preset `moe2/4` و`comp2/4` للتنافس الفائز يأخذ الكل و`wta4`)، و`regime` قناة إحصاءات السوق (`market`).
`stem.tail_bars` يمرر آخر شموع النافذة مباشرة إلى الأبراج (`x.tail` بلا معاملات). كلها **مغلقة** افتراضيًا وفشلت أغلب أذرعها (انظر المراجعة).

## 9. الخسائر (`trainer/tasks.py`)

- **انحدار NIG (evidential)** لكل هدف: `0.5 log(pi/nu) − alpha log Omega + (alpha+0.5) log(nu·err² + Omega) + lgamma(alpha) − lgamma(alpha+0.5)`
  مع `Omega = 2·beta·(1+nu)`، **زائد** عقوبة `lambda_reg x nig_regularizer(err, nu, alpha)`. خيارات: وزن beta-NLL، وخسارة معايرة الثقة.
- **تصنيف:** إنتروبيا ثنائية على الاحتمالات (مع قص epsilon 1e-7)، دقة بحد 0.5.
- **القرار** (`side_payoff_task_loss`) و**الصعوبة** (`difficulty_task_loss`) عند تفعيلهما، و`KL` للطبقة البيزية (`extra_loss`).
- **التجميع:** أوزان الأهداف والخسائر تُضبط في إعداد المدرّب (لم أقرأ كل التفاصيل: الجدولة وlambda وKendall وغيرها).
- **عزل التدرج:** عبر `trunk_grad` في الأبراج. وكل معامل في **مجموعة معاملات واحدة** بالضبط (`param_groups`).

## 10. بعد الناتج (التقييم والتداول)

المدخلات السابقة تنتج `mu` و`sigma` وثقة وتصنيفًا لكل عملة ووقت. ما يلي خارج النموذج:
- **الترتيب:** معامل IC الداخل زمنيًا بين `mu` والعائد الفعلي.
- **دفاتر التداول** (`readers/` في التدقيق): E5 (طويل/قصير بحجم `clip(mean s / s, 0.2, 5)`، احتفاظ 5 شموع)، وتكاليف maker/taker وfunding.
- **البوت الورقي:** `src/nig_timenet_torch/trade/` (ورقي فقط، `docs/trading/RUNBOOK.md`).

## 11. الأرقام المقاسة

| الإعداد | المعاملات | الرموز | مرور المدخل→المخرج |
|---|---|---|---|
| الافتراضي (نافذة 32، F=18، d=32، رقع 4/2) | **26,875** (المدخل 2,816، الجذع 19,232، أربعة أبراج 4 x 1,056، الرؤوس 603) | 15 | 24 ناتجًا سليمًا |
| ذراع مقترحة: رقعة 1/1، d=256، 8 رؤوس، `readout last`، `relative_gqa` | **1,099,755** (المدخل 13,056، الجذع 1,053,200، أبراج 4 x 8,224، الرؤوس 603) | 32 | 24 ناتجًا سليمًا |

الذراع المقترحة تبنى وتعمل عمليًا (شُغّلت)، لكنها **غير مُدرَّبة** ولا نتيجة لها. وهي أكبر 41 ضعفًا من الافتراضي، فخطر الإفراط في التعلّم مرتفع
والإشارة ضعيفة (IC حوالي 0.03).

## 12. الفرق بين هذا النموذج والنموذج القديم

النموذج القديم (`model/builder.py`، `nig_timenet_v2`) يستخدم كتلة يدوية: RMSNorm، `RelativeGQAttention`، SwiGLU، رؤوس NIG بنفس الفكرة.
المعياري بناء نظيف (D-055) بجذع المكتبة، وأبراج بعزل تدرج، وهدف جذع خاص. لا توجد ملاحظة تعلل سبب هذا الانتقال أو تقارنه بالقديم.

## 13. ما لم أتحقق منه

- لم أقرأ حلقة التدريب كاملة (المُحسِّن، الجدولة، الإيقاف المبكر، اختيار أفضل حقبة بـ`val_rank_ic_reg`).
- لم أتحقق من كل تفاصيل خط البيانات (مثل أسماء الـ18 ميزة).
- لم أفتح البوت (`trade/`) ولا قراءات E5.
- الأرقام في القسم 11 من تشغيل واحد على بيانات عشوائية، لإثبات الأشكال والمعاملات فقط، لا لأي نتيجة.

## 14. تحديث: الإعداد المسبق `close_trunk` (D-062)

بطلب المالك: جذع من **4 طبقات**، `trunk.causal=False`، وhigh وlow باقيان (رؤوسهما وخسائرهما ومخرجاتهما واختباراتهما كما هي)،
لكن **الجذع يتعلم من أبراج الإغلاق فقط**. التفعيل: `preset("close_trunk")` وهو يضبط
`trunk.n_layers=4` و`trunk.causal=False` و`towers.split="per_target"` و`towers.trunk_targets=("close",)`.
- في الوضع `per_target` لكل هدف أبراجه، وأبراج high وlow تأخذ `trunk_grad=0`: تتعلم هي ورؤوسها، ولا يصل تدرجها إلى المدخل ولا الجذع.
- هدف الجذع الخاص (`difficulty`) مغلق افتراضيًا، فلا شيء آخر يدرّب الجذع.
- برج التصنيف الخاص بالإغلاق ما زال يدرّب الجذع (`trunk_grad=1.0`). للانحدار وحده اضبط `towers.classification.trunk_grad=0`.
- مغلق افتراضيًا، فلا يتغير أي تشغيل سابق. ولم يُدرَّب.

---

## ملحق: أكواد الطبقات (منسوخة آليًا من المصدر)

هذه النصوص مستخرجة بـ`inspect.getsource` من الفرع نفسه، فهي مطابقة للكود وقت الكتابة. مسارها تحت `src/nig_timenet_torch/`.


### 3. المدخل (stem) — `model/modular/stems.py`

```python
class _Stem(nn.Module):
    """Scaler (+ input extras beside it) -> cross input (optional) -> encoder (optional) -> tokenise -> Linear ->
    + learned positions -> dropout."""

    def __init__(self, s: StemSettings, n_features: int, n_tokens: int, token_width: int):
        super().__init__()
        self.input_scaler = _input_scaler(s, n_features)
        self.extras = nn.ModuleList(WindowScaler(n_features, _EXTRA_KINDS[k]) for k in s.input_extra)  # no state
        cls = CROSS_INPUTS[s.cross_input]
        self.cross_input = None if cls is None else cls()
        self.encoder = None if s.encode == "none" else BinEncoder(self, _width(s, n_features), s.encode_bins, s.encode)
        self.n_tokens = n_tokens
        self.embed = nn.Linear(token_width, s.d_model)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, s.d_model) * 0.02)
        self.drop = nn.Dropout(s.dropout)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def reads_group(self) -> bool:
        return self.cross_input is not None

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, F) -> (B, T, F * (1 + extras)): the scaler's output, then each input extra of the RAW window."""
        z = x if self.input_scaler is None else self.input_scaler(x)
        return torch.cat([z, *(e(x) for e in self.extras)], dim=-1) if len(self.extras) else z

    def forward(self, x: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
        x = self.scale(x)
        if self.cross_input is not None:
            x = self.cross_input(x, group)
        if self.encoder is not None and self.encoder.mode == "slot":
            return self.drop(self._slot_embed(x) + self.pos)
        if self.encoder is not None:
            x = self.encoder(x)
        return self.drop(self.embed(self.tokens(x)) + self.pos)

    def _slot_embed(self, x: torch.Tensor) -> torch.Tensor:
        """``embed(tokens(encoder(x)))`` for the slot encoder without the dense (B, T, C * K) tensor: each value
        selects one column of ``embed.weight`` (its channel, slot and place in the patch) and scales it, a weighted
        embedding-bag sum. The same function of the same parameters (owner 2026-12-12: 1000 bins on the L4)."""
        enc, k = self.encoder, self.encoder.bins
        if not enc._checked and not torch.compiler.is_compiling():
            enc(x[:1, :1])                                                       # the fitted-edges check
        slot = enc.slot_index(x)
        length, stride, pad = getattr(self, "patch_len", 1), getattr(self, "stride", 1), getattr(self, "pad", 0)
        if pad:
            x, slot = F.pad(x, (0, 0, pad, 0)), F.pad(slot, (0, 0, pad, 0))
        xv = x.unfold(1, length, stride)                                         # (B, P, C, L)
        sv = slot.unfold(1, length, stride)
        c = torch.arange(x.shape[-1], device=x.device)[:, None]
        j = torch.arange(length, device=x.device)
        idx = (c * k + sv) * length + j                                          # the column of each value
        b, p = xv.shape[:2]
        out = F.embedding_bag(idx.reshape(b * p, -1), self.embed.weight.t(), mode="sum",
                              per_sample_weights=xv.reshape(b * p, -1).to(self.embed.weight.dtype))
        return (out + self.embed.bias).reshape(b, p, -1)
```

```python
class PatchLinearStem(_Stem):
    def __init__(self, s: StemSettings, n_features: int, seq_len: int):
        length, stride = s.patch_len, s.patch_stride
        span = max(seq_len, length)
        pad = (length - span) % stride + (span - seq_len)   # front padding so that whole strides fit
        super().__init__(s, n_features, (seq_len + pad - length) // stride + 1, length * _token_width(s, n_features))
        self.patch_len, self.stride, self.pad = length, stride, pad

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 0, self.pad, 0))
        return x.unfold(1, self.patch_len, self.stride).flatten(2)   # (B, P, F * patch_len)
```

```python
class LinearStem(_Stem):
    def __init__(self, s: StemSettings, n_features: int, seq_len: int):
        super().__init__(s, n_features, seq_len, _token_width(s, n_features))

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return x
```


### 4. الجذع (trunk) — `model/modular/trunks.py`

```python
class SequenceTrunk(nn.Module):
    """encode(tokens) -> LayerNorm -> readout: "last_mean" = concat(last, mean) -> Linear(2d -> d) -> GELU (today);
    "last" = the last token as it is (no layer: only the last cell reaches the outputs)."""

    def __init__(self, encoder: nn.Module, d_model: int, readout: str = TRUNK_READOUTS[0]):
        super().__init__()
        self.encoder = encoder
        self.norm = nn.LayerNorm(d_model)
        self.last_only = readout != TRUNK_READOUTS[0]
        if not self.last_only:
            self.readout = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU())

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        z = self.norm(self.encoder(tokens))
        if self.last_only:
            return z[:, -1]
        return self.readout(torch.cat([z[:, -1], z.mean(dim=1)], dim=-1))
```

```python
class RelativeBlock(nn.Module):
    """The torch layer's pre-norm structure with ``RelativeGQAttention`` as the attention:
    x = x + drop(attn(norm1(x))); x = x + drop(linear2(drop(gelu(linear1(norm2(x)))))). Causality lives inside the
    attention (its own mask), so the block is called without a mask."""

    def __init__(self, s: TrunkSettings, d_model: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = RelativeGQAttention(d_model, s.n_heads, s.n_kv_heads, s.max_rel_pos, causal=s.causal)
        self.ffn = nn.Sequential(nn.Linear(d_model, s.ffn_mult * d_model), nn.GELU(), nn.Dropout(s.dropout),
                                 nn.Linear(s.ffn_mult * d_model, d_model))
        self.drop1, self.drop2 = nn.Dropout(s.dropout), nn.Dropout(s.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x)))
        return x + self.drop2(self.ffn(self.norm2(x)))
```

```python
class _Blocks(nn.Module):
    def __init__(self, s: TrunkSettings, d_model: int):
        super().__init__()
        if d_model % s.n_heads:
            raise ValueError(f"transformer trunk: n_heads {s.n_heads} must divide d_model {d_model}")
        self.relative = s.attention == TRUNK_ATTENTIONS[1]
        self.layers = nn.ModuleList(
            RelativeBlock(s, d_model) if self.relative else
            nn.TransformerEncoderLayer(d_model, s.n_heads, dim_feedforward=s.ffn_mult * d_model, dropout=s.dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(s.n_layers))
        self.causal = s.causal

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.relative:
            for layer in self.layers:
                tokens = layer(tokens)
            return tokens
        mask = (nn.Transformer.generate_square_subsequent_mask(tokens.shape[1], device=tokens.device,
                                                              dtype=tokens.dtype) if self.causal else None)
        for layer in self.layers:
            tokens = layer(tokens, src_mask=mask, is_causal=self.causal)
        return tokens
```

```python
class _Gru(nn.Module):
    def __init__(self, s: TrunkSettings, d_model: int):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model, num_layers=s.n_layers, batch_first=True,
                          dropout=s.dropout if s.n_layers > 1 else 0.0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.gru(tokens)[0]
```

```python
class MlpTrunk(nn.Sequential):
    def __init__(self, s: TrunkSettings, d_model: int, n_tokens: int):
        layers: list[nn.Module] = [nn.Flatten()]
        width = n_tokens * d_model
        for _ in range(s.n_layers):
            layers += [nn.Linear(width, d_model), nn.GELU(), nn.Dropout(s.dropout)]
            width = d_model
        super().__init__(*layers)
```


### 4-ب. الانتباه النسبي — `model/layers.py`

```python
class RelativeGQAttention(nn.Module):
    """Grouped-query self-attention with a learned relative-position bias (source: model/transformer.py).

    wq/wk/wv/wo have no bias; k, v are repeated num_heads // num_kv_heads times along the head axis; scores =
    q k^T / sqrt(d_h) + rel_bias[clip(i - j, -max_rel_pos, max_rel_pos) + max_rel_pos]; optional causal (i >= j) /
    window (|i - j| <= window) mask fills with finfo.min; softmax; dropout; ctx = attn v; wo(ctx).
    After each forward, ``last_scores_pre_softmax`` / ``last_attn_weights`` hold the (B, H, T, T) tensors.
    """

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int | None = None, max_rel_pos: int = 16,
                 causal: bool = False, window: int | None = None, dropout: float = 0.0):
        super().__init__()
        num_kv_heads = num_kv_heads or num_heads
        if d_model % num_heads or num_heads % num_kv_heads:
            raise ValueError("d_model % num_heads and num_heads % num_kv_heads must both be 0")
        self.d_model, self.h, self.hkv = d_model, num_heads, num_kv_heads
        self.dh = d_model // num_heads
        self.max_rel_pos, self.causal, self.window = max_rel_pos, causal, window
        self.wq = nn.Linear(d_model, self.h * self.dh, bias=False)
        self.wk = nn.Linear(d_model, self.hkv * self.dh, bias=False)
        self.wv = nn.Linear(d_model, self.hkv * self.dh, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(2 * max_rel_pos + 1, num_heads))
        self.drop = nn.Dropout(dropout)
        self.last_scores_pre_softmax: torch.Tensor | None = None
        self.last_attn_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.wq(x).reshape(b, t, self.h, self.dh)
        k = self.wk(x).reshape(b, t, self.hkv, self.dh)
        v = self.wv(x).reshape(b, t, self.hkv, self.dh)
        if self.hkv != self.h:
            rep = self.h // self.hkv
            k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)  # == tf.repeat (not tile)
        q, k, v = (a.transpose(1, 2) for a in (q, k, v))  # (B, H, T, dh)

        scores = torch.matmul(q, k.transpose(-1, -2)) * (float(self.dh) ** -0.5)
        pos = torch.arange(t, device=x.device)
        rel = pos[:, None] - pos[None, :]
        idx = rel.clamp(-self.max_rel_pos, self.max_rel_pos) + self.max_rel_pos
        scores = scores + self.rel_bias[idx].permute(2, 0, 1)[None].to(scores.dtype)

        if self.causal or self.window is not None:
            allowed = torch.ones_like(rel, dtype=torch.bool)
            if self.causal:
                allowed = allowed & (rel >= 0)
            if self.window is not None:
                allowed = allowed & (rel.abs() <= self.window)
            scores = scores.masked_fill(~allowed[None, None], torch.finfo(scores.dtype).min)

        self.last_scores_pre_softmax = scores
        attn = torch.softmax(scores, dim=-1)
        self.last_attn_weights = attn
        ctx = torch.matmul(self.drop(attn), v).transpose(1, 2).reshape(b, t, self.d_model)
        return self.wo(ctx)
```


### 5. الأبراج (towers) — `model/modular/towers.py`

```python
class Tower(nn.Module):
    """concat(reads) -> grad_scale(trunk_grad) -> body."""

    def __init__(self, body: nn.Module, trunk_grad: float):
        super().__init__()
        self.body = body
        self.trunk_grad = float(trunk_grad)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.body(grad_scale(torch.cat(inputs, dim=-1), self.trunk_grad))
```

```python
def _mlp(s: TowerSettings, in_width: int, bayes: BayesSettings) -> tuple[nn.Module, int]:
    layers: list[nn.Module] = []
    width = in_width
    for _ in range(s.depth):
        layers += [nn.Linear(width, s.width), nn.GELU(), nn.Dropout(s.dropout)]
        width = s.width
    return nn.Sequential(*layers), width
```


### 6. الرؤوس (heads) — `model/modular/head_parts.py`

```python
class MeanHead(_LabelScaled):
    """Linear(z.mean -> n_targets) raw means in scaled units; ordered: high = close + softplus, low = close -
    softplus; times s."""

    def __init__(self, in_width: int, h: HeadSettings, bayes: BayesSettings, targets: tuple[str, ...] | None = None):
        super().__init__(h.label_scale)
        self.targets = tuple(h.targets if targets is None else targets)
        self.fc = MEAN_LAYER_BUILDERS[h.mean_layer](in_width, len(self.targets), bayes)
        MEAN_INIT_FNS[h.mean_init](self.fc)
        self.ordered = bool(h.ordered_means) and set(self.targets) == set(TARGET_COLUMNS)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        mu = self.fc(z)
        col = {t: mu[:, i:i + 1] for i, t in enumerate(self.targets)}
        if self.ordered:
            close = col["close"]
            col = {"high": close + F.softplus(col["high"]), "close": close, "low": close - F.softplus(col["low"])}
        s = self._s()
        return col if s is None else {t: s * v for t, v in col.items()}

    def epistemic(self, z: torch.Tensor) -> dict[str, torch.Tensor] | None:
        """Per target the sd of the mean under the layer's posterior, in label units (exact predictive, no sampling);
        None when the last layer is a plain Linear. With ordered means every target gets the close column's sd."""
        if not isinstance(self.fc, BayesLinear):
            return None
        sd = self.fc.predictive(z)[1].sqrt()
        col = {t: sd[:, i:i + 1] for i, t in enumerate(self.targets)}
        if self.ordered:
            col = dict.fromkeys(self.targets, col["close"])
        s = self._s()
        return col if s is None else {t: s * v for t, v in col.items()}
```

```python
class EvidenceHead(_LabelScaled):
    """Linear(z.uncertainty -> 3) -> nu = softplus + nu_min, alpha = softplus + alpha_min,
    beta = (softplus + beta_min) * s^2 (nu, alpha are unit-free)."""

    def __init__(self, in_width: int, h: HeadSettings):
        super().__init__(h.label_scale)
        self.nu_min, self.alpha_min, self.beta_min = h.nu_min, h.alpha_min, h.beta_min
        self.fc = nn.Linear(in_width, 3)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = self.fc(z)
        nu = F.softplus(p[:, 0:1]) + self.nu_min
        alpha = F.softplus(p[:, 1:2]) + self.alpha_min
        beta = F.softplus(p[:, 2:3]) + self.beta_min
        s = self._s()
        return nu, alpha, (beta if s is None else (s * s) * beta)
```

```python
class ConfidenceHead2(nn.Module):
    """0.05 + 0.93 * sigmoid(Linear([z.confidence, detached log nu, log(alpha - 1), log beta]))."""

    def __init__(self, in_width: int):
        super().__init__()
        self.fc = nn.Linear(in_width + 3, 1)

    def forward(self, z: torch.Tensor, nu, alpha, beta) -> torch.Tensor:
        u = torch.cat([torch.log(nu), torch.log(alpha - 1.0), torch.log(beta)], dim=-1).detach()
        return 0.05 + 0.93 * torch.sigmoid(self.fc(torch.cat([z, u], dim=-1)))
```

```python
class ClassHead(nn.Module):
    """Linear(z.classification -> 1) -> sigmoid probability of the up class."""

    def __init__(self, in_width: int):
        super().__init__()
        self.fc = nn.Linear(in_width, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(z))
```

```python
class DecisionHead(nn.Module):
    """Linear(z.decision -> 3): raw logits for the actions (long, short, flat), ``DECISION_ORDER``."""

    def __init__(self, in_width: int):
        super().__init__()
        self.fc = nn.Linear(in_width, len(DECISION_ORDER))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)
```

```python
class Heads(nn.Module):
    """shared: forward(z_mean, z_uncertainty, z_confidence[, z_classification]) -> the output dict. per_target:
    the same groups, each group's tensors one per target (heads.targets order), flattened into the call."""

    def __init__(self, widths: dict[str, int], h: HeadSettings, bayes: BayesSettings, per_target: bool = False):
        super().__init__()
        self.targets = tuple(h.targets)
        self.classification = bool(h.classification)
        self.per_target = bool(per_target)
        self.mean = (nn.ModuleDict({t: MeanHead(widths["mean"], h, bayes, (t,)) for t in self.targets})
                     if per_target else MeanHead(widths["mean"], h, bayes))
        self.evidence = nn.ModuleDict({t: EvidenceHead(widths["uncertainty"], h) for t in self.targets})
        self.confidence = nn.ModuleDict({t: ConfidenceHead2(widths["confidence"]) for t in self.targets})
        self.classes = nn.ModuleDict({t: ClassHead(widths["classification"]) for t in self.targets}
                                     if self.classification else {})
        self.unc = NIGUncertainty(h.unc_max)
        self.mean_unit = MEAN_SCALE_FNS[h.mean_scale]

    def output_names(self) -> list[str]:
        """Every key forward returns (HEAD_REGISTRY names)."""
        names = []
        for t in self.targets:
            spec = head_spec("nig_regression", t)
            names += [*spec.output_keys.values(), *spec.extra_output_keys.values()]
            if self.classification:
                names += list(head_spec("binary_classification", t).output_keys.values())
        return names

    def _split(self, zs: tuple) -> list[dict[str, torch.Tensor]]:
        """The call's tensors as one {target: z} per group (shared: every target reads the group's one tensor)."""
        if not self.per_target:
            return [dict.fromkeys(self.targets, z) for z in zs]
        n = len(self.targets)
        return [dict(zip(self.targets, zs[i:i + n], strict=True)) for i in range(0, len(zs), n)]

    def forward(self, *zs: torch.Tensor) -> dict[str, torch.Tensor]:
        groups = self._split(zs)
        z_mean, z_unc, z_conf = groups[:3]
        z_cls = groups[3] if self.classification else None
        if self.per_target:
            mus = {t: self.mean[t](z_mean[t])[t] for t in self.targets}
            sds = None if self.training else {t: self.mean[t].epistemic(z_mean[t]) for t in self.targets}
            sds = None if sds is None or any(v is None for v in sds.values()) else {t: v[t] for t, v in sds.items()}
        else:
            z = z_mean[self.targets[0]]
            mus = self.mean(z)
            sds = None if self.training else self.mean.epistemic(z)   # Bayesian mean layer: eval epistemic
        out: dict[str, torch.Tensor] = {}
        for t in self.targets:
            nu, alpha, beta = self.evidence[t](z_unc[t])
            s = (self.mean[t] if self.per_target else self.mean)._s()
            mus[t] = self.mean_unit(mus[t], s, nu, alpha, beta, self.unc)
            epistemic, aleatoric = self.unc(nu, alpha, beta)
            epistemic = epistemic if sds is None else sds[t]
            out.update(nig_outputs(head_spec("nig_regression", t), mus[t], nu, alpha, beta, epistemic, aleatoric,
                                   self.confidence[t](z_conf[t], nu, alpha, beta)))
            if self.classification:
                out.update(class_outputs(head_spec("binary_classification", t), self.classes[t](z_cls[t])))
        return out
```


### 6-ب. حساب عدم اليقين — `model/nig_layers.py`

```python
class NIGUncertainty(nn.Module):
    """Amini et al.: aleatoric = sqrt(beta / a1), epistemic = sqrt(beta / (nu a1)), a1 = max(alpha - 1,
    NIG_ALPHA_DEN_MIN); with unc_max set, non-finite values become unc_max and both are capped at unc_max.
    Returns (epistemic, aleatoric)."""

    def __init__(self, unc_max: float | None = 20.0):
        super().__init__()
        self.unc_max = None if unc_max is None else float(unc_max)

    def forward(self, nu, alpha, beta) -> tuple[torch.Tensor, torch.Tensor]:
        a1 = alpha_minus_one(alpha)
        aleatoric = torch.sqrt(beta / a1)
        epistemic = torch.sqrt(beta / (nu * a1))
        if self.unc_max is not None:
            cap = self.unc_max                     # a Python number: no tensor copied to the device each call
            aleatoric = torch.where(torch.isfinite(aleatoric), aleatoric, cap).clamp(max=cap)
            epistemic = torch.where(torch.isfinite(epistemic), epistemic, cap).clamp(max=cap)
        return epistemic, aleatoric
```


### 7. هدف الجذع (difficulty) — `model/modular/objectives.py`

```python
class DifficultyObjective(nn.Module):
    """(x, h) -> {pred: predicted log difficulty (B, 1), ridge: the ridge prediction (B, 1), detached}; (B, 1)
    like every output of the contract (docs/model_plugin_howto.md)."""

    def __init__(self, s: TrunkObjectiveSettings, seq_len: int, n_features: int, d_h: int,
                 input_scaler: nn.Module | None, head_kind: str):
        super().__init__()
        self.target = s.target
        self.label_key = reg_label_key(s.target)
        self.keys = head_spec(head_kind, s.target).output_keys
        self.ridge = RidgeBaseline(seq_len, n_features, s.ridge_l2, input_scaler)
        self.head = nn.Sequential(nn.Linear(d_h, s.width), nn.GELU(), nn.Linear(s.width, 1))

    def fit_from_rows(self, x_train, y_train: dict) -> dict:
        """Called by scalers.fit_scalers on the TRAIN rows: the ridge of the target's regression label."""
        return self.ridge.fit(x_train, torch.as_tensor(y_train[self.label_key]))

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            ridge = self.ridge(x)
        return {self.keys["pred"]: self.head(h), self.keys["ridge"]: ridge.unsqueeze(-1)}
```


### 9. الخسائر — `trainer/tasks.py`

```python
def evidential_task_loss(y_true, outputs, target_cfg, scheduled_vars, sample_weight=None):
    keys = target_cfg["output_keys"]
    w = None if sample_weight is None else _flat(sample_weight)
    y_true = _flat(y_true)
    gamma, nu, alpha, beta = (_flat(outputs[keys[k]]) for k in ("mu", "nu", "alpha", "beta"))

    error = y_true - gamma
    omega = torch.clamp_min(2.0 * beta * (1.0 + nu), 1e-6)
    nu = torch.clamp_min(nu, 1e-6)
    alpha = torch.clamp_min(alpha, 1.0)
    nig_base = (0.5 * torch.log(math.pi / nu) - alpha * torch.log(omega)
                + (alpha + 0.5) * torch.log(nu * error.square() + omega)
                + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
    nig_pen = nig_regularizer(error, nu, alpha)
    lambda_reg = float(scheduled_vars[target_cfg["lambda_reg_var"]])
    total = _wmean(_beta_nll_weighted(nig_base, nu, alpha, beta, target_cfg)
                   + torch.tensor(lambda_reg, dtype=torch.float32) * nig_pen, w)

    aleatoric = beta / (alpha - 1.0 + EVIDENTIAL_STAT_EPS)
    epistemic = beta / (nu * (alpha - 1.0) + EVIDENTIAL_STAT_EPS)
    stats = {"nig_base": _wmean(nig_base, w), "nig_pen": _wmean(nig_pen, w), "mae": _wmean(error.abs(), w),
             "aleatoric": _wmean(aleatoric, w), "epistemic": _wmean(epistemic, w),
             "confidence": _wmean(1.0 / (1.0 + aleatoric + epistemic), w), "calib_loss": torch.tensor(0.0)}
    if target_cfg["use_calibration_loss"] and "confidence" in keys:
        calib = compute_confidence_calibration_loss(y_true, gamma, outputs[keys["confidence"]], sample_weight=w)
        lambda_calib = float(scheduled_vars[target_cfg["lambda_calib_var"]])
        total = total + calib * torch.tensor(lambda_calib, dtype=torch.float32)
        stats["calib_loss"] = calib
    return total, stats
```

```python
def classification_task_loss(y_true, outputs, target_cfg, scheduled_vars, sample_weight=None):
    """Binary: Keras binary_crossentropy on PROBABILITIES (the head ends in sigmoid; the oracle's reshape drops
    Keras' cached logits, so it takes the clip-to-[eps, 1-eps] path, eps = 1e-7). Accuracy uses p >= 0.5.
    Multiclass (``binary=False``): the head ends in softmax, so Keras' from_logits=False path — probabilities
    renormalised, clipped to [eps, 1-eps], cross-entropy against the integer label (label_smoothing: one-hot *
    (1 - ls) + ls / K). Accuracy uses argmax."""
    keys = target_cfg["output_keys"]
    w = None if sample_weight is None else _flat(sample_weight)
    ls = float(target_cfg["label_smoothing"])
    if not target_cfg["binary"]:
        p = outputs[keys["logits"]]
        y = y_true.reshape(-1).to(torch.int64)
        q = torch.clamp(p / p.sum(dim=-1, keepdim=True), KERAS_EPSILON, 1.0 - KERAS_EPSILON)
        if ls > 0:
            k = p.shape[-1]
            soft = F.one_hot(y, k).to(p.dtype) * (1.0 - ls) + ls / k
            per = -(soft * torch.log(q)).sum(dim=-1)
        else:
            per = -torch.log_softmax(torch.log(q), dim=-1).gather(1, y[:, None])[:, 0]
        acc = _wmean((p.argmax(dim=-1) == y).to(torch.float32), w)
        return _wmean(per, w), {"accuracy": acc}
    y = _flat(y_true)
    p = _flat(outputs[keys["logits"]])
    y_loss = y * (1.0 - ls) + 0.5 * ls if ls > 0 else y
    pc = torch.clamp(p, KERAS_EPSILON, 1.0 - KERAS_EPSILON)
    per = -(y_loss * torch.log(pc) + (1 - y_loss) * torch.log(1 - pc))
    acc = _wmean(((p >= 0.5).to(torch.float32) == y).to(torch.float32), w)
    return _wmean(per, w), {"accuracy": acc}
```
