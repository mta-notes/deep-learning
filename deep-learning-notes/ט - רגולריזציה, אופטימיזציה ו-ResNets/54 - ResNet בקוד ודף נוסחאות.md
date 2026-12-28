---
publish: true
url: 09-training-and-resnets/54-resnet-code
description: "ResNet-50 שלמה ו-MiniEDSR בקוד שנבדק, Perceptual Loss ו-PSNR, שש שגיאות נפוצות ואיך מזהים אותן, הגדרות אימון, השוואה בין סיווג לשחזור תמונה, שאלות חזרה ודף נוסחאות."
---
# חלק 54: ‏ResNet בקוד ודף נוסחאות

כל החלקים כבר מוכרים. כאן הם הופכים לשתי רשתות שלמות: אחת שמסווגת, ואחת שמגדילה תמונות. אחריהן השגיאות שכמעט כולם עושים, ודף אחד לחזרה.

## 16.1 רשת שלמה בחמישים שורות

את [[ז - רשתות קונבולוציה/32 - ארכיטקטורות מפורסמות ומה הלאה#7.3 ResNet: קיצורי דרך|הבלוק הבסיסי]] כבר כתבנו. חסרים צוואר הבקבוק, והרשת שעורמת את הבלוקים.

> [!example]- הקוד: Bottleneck
> ```python
> import torch
> import torch.nn as nn
> import torch.nn.functional as F
>
> class Bottleneck(nn.Module):
>     expansion = 4                       # הפלט רחב פי 4 מהאמצע
>     def __init__(self, cin, ch, stride=1):
>         super().__init__()
>         cout = ch * self.expansion
>         self.body = nn.Sequential(
>             nn.Conv2d(cin, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
>             nn.Conv2d(ch, ch, 3, stride=stride, padding=1, bias=False),
>             nn.BatchNorm2d(ch), nn.ReLU(),
>             nn.Conv2d(ch, cout, 1, bias=False), nn.BatchNorm2d(cout))
>         self.shortcut = nn.Identity()
>         if stride != 1 or cin != cout:  # הצורה משתנה
>             self.shortcut = nn.Sequential(
>                 nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
>                 nn.BatchNorm2d(cout))
>     def forward(self, x):
>         return F.relu(self.body(x) + self.shortcut(x))
> ```
> כל הרעיון הוא השורה האחרונה. שימו לב לשלושה דברים. אין ReLU בסוף `body`, כי אחרת התיקון היה רק חיובי, ואי אפשר היה להקטין ערכים. הצעד 2 נמצא ב-$3 \times 3$ ולא ב-$1 \times 1$ הראשון: ‏$1 \times 1$ בצעד 2 היה מדלג על שלושה רבעים מהפיקסלים בלי להסתכל עליהם. ו-`expansion` אומר לרשת כמה ערוצים יוצאים מהבלוק.

> [!example]- הקוד: הרשת
> ```python
> class ResNet(nn.Module):
>     def __init__(self, block, num_blocks, num_classes=10):
>         super().__init__()
>         self.cin = 64
>         self.stem = nn.Sequential(      # גזע לתמונות קטנות
>             nn.Conv2d(3, 64, 3, padding=1, bias=False),
>             nn.BatchNorm2d(64), nn.ReLU())
>         self.stages = nn.Sequential(
>             self.make_stage(block, 64,  num_blocks[0], stride=1),
>             self.make_stage(block, 128, num_blocks[1], stride=2),
>             self.make_stage(block, 256, num_blocks[2], stride=2),
>             self.make_stage(block, 512, num_blocks[3], stride=2))
>         self.fc = nn.Linear(512 * block.expansion, num_classes)
>     def make_stage(self, block, ch, n, stride):
>         layers = []
>         for s in [stride] + [1] * (n - 1):   # רק הבלוק הראשון מקטין
>             layers.append(block(self.cin, ch, s))
>             self.cin = ch * block.expansion
>         return nn.Sequential(*layers)
>     def forward(self, x):
>         out = self.stages(self.stem(x))
>         return self.fc(out.mean(dim=(2, 3)))  # ממוצע על כל המפה
>
> resnet50 = ResNet(Bottleneck, [3, 4, 6, 3])
> print(resnet50(torch.randn(2, 3, 32, 32)).shape)          # (2, 10)
> print(sum(p.numel() for p in resnet50.parameters()))      # 23,520,842
> ```
> הלב הוא `make_stage`. ‏`self.cin` זוכר כמה ערוצים יצאו מהבלוק הקודם, וזה המקום שבו טועים: שוכחים להכפיל ב-`expansion`. הגזע כאן מתאים ל-CIFAR ($32 \times 32$). הגזע המקורי, עם $7 \times 7$ ו-Pooling, היה מקטין תמונה כזו ל-$8 \times 8$ עוד לפני הבלוק הראשון. ורוצים ResNet-18? מוסיפים ל-`BasicBlock` את השורה `expansion = 1`, וקוראים ל-`ResNet(BasicBlock, [2, 2, 2, 2])`.

> [!example]- הקוד: Pre-Activation
> ```python
> class PreActBlock(nn.Module):
>     def __init__(self, cin, cout, stride=1):
>         super().__init__()
>         self.bn1 = nn.BatchNorm2d(cin)
>         self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
>         self.bn2 = nn.BatchNorm2d(cout)
>         self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
>         self.proj = None
>         if stride != 1 or cin != cout:
>             self.proj = nn.Conv2d(cin, cout, 1, stride=stride, bias=False)
>     def forward(self, x):
>         pre = F.relu(self.bn1(x))
>         skip = x if self.proj is None else self.proj(pre)
>         out = self.conv2(F.relu(self.bn2(self.conv1(pre))))
>         return out + skip               # הכביש נשאר נקי
> ```
> ‏[[ט - רגולריזציה, אופטימיזציה ו-ResNets/51 - הבלוק מתפתח#13.1 Pre-Activation: לפנות את הכביש|ההבדל]] הוא בשורה האחרונה: מחזירים את הסכום כמו שהוא. בקיצור הדרך עובר `x` המקורי, לא `pre`, אלא אם צריך לשנות צורה.

בפרויקט אמיתי לא כותבים את זה. לוקחים רשת מאומנת, ומחליפים את השכבה האחרונה:

```python
from torchvision.models import resnet50, ResNet50_Weights
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(model.fc.in_features, 10)
```

‏`V2` היא אותה רשת בדיוק, שאומנה שוב במתכון מודרני: ‏80.9% במקום 76.1%. מכאן ממשיכים ל[[ז - רשתות קונבולוציה/31 - CNN בקוד — מ-NumPy ועד CIFAR-10#6.6 למידת העברה בשני שלבים|למידת העברה בשני שלבים]].

## 16.2 רשת להגדלת תמונה

> [!example]- הקוד: בלוק של EDSR ו-MiniEDSR
> ```python
> class EDSRBlock(nn.Module):
>     def __init__(self, ch=64, res_scale=0.1):
>         super().__init__()
>         self.body = nn.Sequential(      # בלי נרמול, אז ההטיה נשארת
>             nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
>             nn.Conv2d(ch, ch, 3, padding=1))
>         self.res_scale = res_scale
>     def forward(self, x):
>         return x + self.res_scale * self.body(x)
>
> class MiniEDSR(nn.Module):
>     def __init__(self, scale=2, n_blocks=8, ch=64):   # scale: 2 או 4
>         super().__init__()
>         self.scale = scale
>         self.head = nn.Conv2d(3, ch, 3, padding=1)
>         self.body = nn.Sequential(
>             *[EDSRBlock(ch) for _ in range(n_blocks)],
>             nn.Conv2d(ch, ch, 3, padding=1))
>         up = []
>         for _ in range(scale // 2):     # פי 4 = פעמיים פי 2
>             up += [nn.Conv2d(ch, 4 * ch, 3, padding=1), nn.PixelShuffle(2)]
>         self.tail = nn.Sequential(*up, nn.Conv2d(ch, 3, 3, padding=1))
>     def forward(self, lr):
>         base = F.interpolate(lr, scale_factor=self.scale,
>                              mode="bicubic", align_corners=False)
>         feat = self.head(lr)
>         feat = feat + self.body(feat)   # קיצור דרך מעל כל הבלוקים
>         return base + self.tail(feat)   # ושארית מעל ההגדלה
>
> print(MiniEDSR(scale=4)(torch.rand(2, 3, 48, 48)).shape)  # (2, 3, 192, 192)
> ```
> יש כאן שארית ב**שלוש** רמות: בתוך כל בלוק, מעל כל הבלוקים, ומעל ההגדלה כולה. כמעט כל העבודה נעשית על `lr` הקטנה. רוצים שהרשת תתחיל **בדיוק** מ-Bicubic? מאפסים את המשקלים ואת ההטיה של השכבה האחרונה ב-`tail`. (ל-EDSR המקורית אין את השורה של `base`. זו תוספת בסגנון VDSR, שעוזרת לרשת קטנה.)

> [!example]- הקוד: קשב על ערוצים, PSNR ו-Perceptual Loss
> ```python
> import torchvision.models as M
>
> class ChannelAttention(nn.Module):
>     def __init__(self, ch, reduction=16):
>         super().__init__()
>         self.weights = nn.Sequential(
>             nn.AdaptiveAvgPool2d(1),    # מספר אחד לכל ערוץ
>             nn.Conv2d(ch, ch // reduction, 1), nn.ReLU(),
>             nn.Conv2d(ch // reduction, ch, 1), nn.Sigmoid())
>     def forward(self, x):
>         return x * self.weights(x)
>
> def psnr(sr, hr):                       # פיקסלים בין 0 ל-1
>     mse = ((sr.clamp(0, 1) - hr) ** 2).mean(dim=(1, 2, 3))
>     return (10 * torch.log10(1 / mse)).mean()
>
> class PerceptualLoss(nn.Module):
>     def __init__(self, weights="IMAGENET1K_V1"):
>         super().__init__()
>         self.vgg = M.vgg16(weights=weights).features[:16].eval()
>         for p in self.vgg.parameters():
>             p.requires_grad = False     # משמשת סרגל, לא לומדת
>         mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
>         self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
>         self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
>     def features(self, x):
>         return self.vgg((x - self.mean) / self.std)
>     def forward(self, sr, hr):
>         return F.l1_loss(self.features(sr), self.features(hr).detach())
> ```
> את `ChannelAttention` שמים בסוף ה-`body` של הבלוק, וכך מקבלים גרסה קטנה של RCAN. ב-`PerceptualLoss` קופאים **המשקלים**, אבל הגרדיאנט חייב לעבור **דרכם** אל `sr`. לכן אסור לעטוף את `features(sr)` ב-`torch.no_grad()`: הטעות תחושב, והרשת לא תלמד כלום. בפועל משלבים: ‏`F.l1_loss(sr, hr)` ועוד משקל קטן של ה-Perceptual.

## 16.3 שש שגיאות נפוצות

| הסימן | הסיבה | התיקון |
| --- | --- | --- |
| `size of tensor a must match...` | הצורות של $x$ ו-$F(x)$ שונות | `padding=1`, ו-$1 \times 1$ בכל שינוי של צעד או ערוצים |
| הרשת לומדת גרוע, או `modified by an inplace operation` | `F.relu(x, inplace=True)` שינה את $x$ לפני החיבור | ‏`inplace` רק על `out`, אף פעם לא על $x$ |
| `NaN` ברשת בלי BN | סכום השאריות מתנפח | [[ט - רגולריזציה, אופטימיזציה ו-ResNets/53 - EDSR, מדדים ופונקציות טעות#15.2 Residual Scaling: כשהסכום מתנפח\|res_scale=0.1]], ו-Clipping |
| ‏VGG איטית, זוללת זיכרון או משתנה | לא הקפאתם אותה | `requires_grad = False` לכל המשקלים |
| ‏PSNR מוזר, צבעים שרופים | ערבוב של $[0,1]$ ו-$[0,255]$ | טווח אחד לאורך כל הדרך, ו-`clamp` לפני המדידה |
| תוצאה שמשתנה בין הרצות בבדיקה | שכחתם `model.eval()` | ‏`eval()` ו-`torch.no_grad()` בבדיקה |

השנייה היא הערמומית ביותר, כי היא לא תמיד זורקת שגיאה. ‏`inplace=True` כותב את התוצאה **על** הטנזור המקורי. נניח $x = [-1, 2]$. אחרי השורה הזו $x$ עצמו הוא $[0, 2]$, וזה מה שיעבור בקיצור הדרך. הזהות כבר אינה זהות.

והבדיקה שתופסת כמעט הכול לפני אימון ארוך: [[ט - רגולריזציה, אופטימיזציה ו-ResNets/39 - לאבחן לפני שמתקנים#1.5 בדיקות שפיות לפני אימון ארוך|לשנן אצווה אחת]].

## 16.4 סיווג מול שחזור

אותו $+\,x$, ושתי משימות עם דרישות כמעט הפוכות:

| | סיווג | הגדלת תמונה |
| --- | --- | --- |
| מה רוצים | להתעלם מתאורה וממיקום | לשמור על כל פיקסל |
| נרמול | BatchNorm | בלי |
| גודל המפה | קטן בהדרגה | קבוע, והגדלה בסוף |
| הבלוק | Bottleneck | ‏EDSR, עם 0.1 |
| הטעות | Cross-Entropy עם Label Smoothing | ‏L1, לפעמים עם Perceptual |
| אופטימייזר | ‏SGD עם Momentum, או AdamW | Adam |
| קצב למידה | 0.1, יורד ב-Cosine | $10^{-4}$, חצי כל 200 אלף צעדים |
| דאטה | חיתוך אקראי, היפוך, Mixup | חיתוכים של $48 \times 48$, היפוך וסיבוב ב-90° |
| מודלים | ‏ResNet-50, ‏ConvNeXt | ‏EDSR, ‏RCAN, ‏SwinIR |

(במצגת קצב הלמידה של EDSR הוא $10^{-3}$. במאמר הוא $10^{-4}$. ברשת קטנה כמו MiniEDSR גם $10^{-3}$ עבד לנו.)

**למה דווקא היפוך וסיבוב ב-90°?** כי הם רק מזיזים פיקסלים ממקום למקום. מקבלים 8 גרסאות מכל תמונה, וכל פיקסל נשאר מדויק. סיבוב ב-7° היה דורש אינטרפולציה, כלומר מטשטש את התמונה שאמורה לשמש כתשובה החדה.

בשתי המשימות [[ט - רגולריזציה, אופטימיזציה ו-ResNets/47 - הכול ביחד — מקרה בוחן ולולאה מלאה#9.2 AMP: אותו אימון, חצי זיכרון|AMP]] מאיץ את האימון כמעט בחינם.

## 16.5 שאלות חזרה

> [!שאלה]- האם ב-ResNet ייתכנו גרדיאנטים מתפוצצים?
> כן. קיצור הדרך מונע **דעיכה**, לא התפוצצות. עם 256 ערוצים, בלי BatchNorm ובלי Residual Scaling, כל בלוק מגדיל את הערכים, והגידול מצטבר. ב-32 בלוקים [[ט - רגולריזציה, אופטימיזציה ו-ResNets/53 - EDSR, מדדים ופונקציות טעות#15.2 Residual Scaling: כשהסכום מתנפח|מדדנו]] גידול של פי 31 מיליון. הטיפול: נרמול, הכפלה ב-0.1, אתחול של השכבה האחרונה בבלוק ב-0, או Clipping.

> [!שאלה]- מתי עדיף שרשור (DenseNet) על חיבור (ResNet)?
> כשצריך מעט **פרמטרים**, כשהדאטה קטן, או כשחשוב לשמור מאפיינים מוקדמים בנפרד, כמו ב-U-Net. המחיר הוא זיכרון באימון, כי מספר הערוצים גדל כל הזמן. ברשת עמוקה, בתמונות גדולות או כשהזיכרון מוגבל, חיבור הוא ברירת המחדל. הפירוט ב[[ט - רגולריזציה, אופטימיזציה ו-ResNets/51 - הבלוק מתפתח#13.6 DenseNet ו-U-Net: לשרשר במקום לחבר|השוואה]].

> [!שאלה]- ב-SRResNet יש קיצור דרך בתוך כל בלוק, ועוד אחד מעל כולם. למה צריך את שניהם?
> הם פותרים בעיות שונות. **המקומי** הוא על אימון: הוא מעביר גרדיאנט, ונותן לכל בלוק ברירת מחדל של "לא לשנות". **הגלובלי** הוא על חלוקת עבודה: המידע הגס כבר מגיע לסוף דרכו, אז כל הבלוקים יחד צריכים ללמוד רק פרטים עדינים.

> [!שאלה]- מה ההבדל בין מה ש-ResNet פתרה לבין מה ש-BatchNorm פתר?
> ‏BatchNorm שומר על **גודל** תקין של ערכים וגרדיאנטים. אבל רשת רגילה של 56 שכבות עם BatchNorm עדיין [[ט - רגולריזציה, אופטימיזציה ו-ResNets/48 - מרשת עמוקה יותר ללמידת שארית#10.2 קיר העומק|נתקעת]]. קיצור הדרך נותן לכל שכבה ברירת מחדל טובה (זהות), ושומר על גרדיאנט **עקבי** לעומק הרשת. לכן ב-ResNet המקורית יש את שניהם.

## 16.6 ציר זמן

| שנה | סיווג | הגדלת תמונה | הרעיון |
| --- | --- | --- | --- |
| 2014 | ‏VGG, ‏GoogLeNet | SRCNN | עמוק יותר, עד לקיר |
| 2015 | **ResNet** | | ללמוד שארית |
| 2016 | ‏Pre-Activation, ‏WRN | ‏VDSR, ‏PixelShuffle | כביש נקי. שארית מעל Bicubic |
| 2017 | ‏ResNeXt, ‏DenseNet | ‏SRResNet, ‏EDSR | קבוצות. בלי BatchNorm |
| 2018 | SE | RCAN | משקל לכל ערוץ |
| 2021 | | SwinIR | קשב, על אותו שלד |
| 2022 | ConvNeXt | | קונבולוציה מודרנית משתווה לטרנספורמר |

## 16.7 דף נוסחאות

> [!למבחן] כל החלק בטבלה אחת
> | מה | הנוסחה | הרעיון |
> | --- | --- | --- |
> | למידת שארית | $H(x) = x + F(x)$ | לומדים רק את ההפרש |
> | למה שתי שכבות | $Wx + x = (W+I)x$ | שכבה אחת לא מוסיפה כלום |
> | שינוי צורה | $y = F(x) + W_s x$ | ‏$1 \times 1$, רק כשחייבים |
> | פרישה | $x_L = x_l + \sum_{i=l}^{L-1} F_i(x_i)$ | סכום, לא מכפלה |
> | גרדיאנט | $\frac{\partial L}{\partial x_l} = \frac{\partial L}{\partial x_L}\left(1 + \frac{\partial}{\partial x_l}\sum F_i\right)$ | ה-1 הוא קו ישיר |
> | מסלולים | $2^n$ | הרבה רשתות קצרות |
> | פרמטרים ב-Conv | $k^2 \cdot C_{in} \cdot C_{out} / g$ | ‏$g$ הוא מספר הקבוצות |
> | Bottleneck | $256 \to 64 \to 64 \to 256$ | ‏69,632 במקום 1,179,648 |
> | Pre-Activation | $x_{l+1} = x_l + F(\text{ReLU}(\text{BN}(x_l)))$ | הכביש נקי |
> | ResNeXt | $x + \sum_{i=1}^{32} T_i(x)$ | ‏`groups=32` |
> | SE | $x + s \odot F(x)$ | משקל לכל ערוץ, לפי התמונה |
> | DenseNet | $x_l = H_l([x_0, \dots, x_{l-1}])$ | לשרשר, לא לחבר |
> | תמונה קטנה | $I_{LR} = (I_{HR} * k)\downarrow_s + \, n$ | אין פתרון יחיד |
> | VDSR | $\hat{I} = I_{Bicubic} + f_\theta(I_{Bicubic})$ | הרשת לומדת קצוות |
> | PixelShuffle | $(Cr^2, H, W) \to (C, rH, rW)$ | ערוצים הופכים לפיקסלים |
> | Residual Scaling | $x + 0.1 \cdot F(x)$ | במקום BatchNorm |
> | PSNR | $10\log_{10}(\text{MAX}^2/\text{MSE})$ | גבוה = נאמן לפיקסלים |
> | Perceptual | $\lVert \phi(\hat{I}) - \phi(I) \rVert_1$ | להשוות מאפיינים, לא פיקסלים |

> [!אמלק] אמל"ק
> - **הקוד של ResNet** הוא שורה אחת, ‏`body(x) + shortcut(x)`, ומסביבה דאגה לצורות.
> - **הבאג השקט:** ‏`inplace=True` על $x$ הורס את קיצור הדרך בלי הודעה.
> - **סיווג ושחזור** משתמשים באותו חיבור, ובבחירות הפוכות: נרמול, גודל המפה ופונקציית הטעות.
> - **לזכור רעיון אחד:** כשהתשובה דומה לקלט, לומדים רק את ההפרש.

## ראו גם

- [[ט - רגולריזציה, אופטימיזציה ו-ResNets/48 - מרשת עמוקה יותר ללמידת שארית|מרשת עמוקה יותר ללמידת שארית]]: תחילת החלק, והטבלה של מה מוסבר איפה.
- [[ט - רגולריזציה, אופטימיזציה ו-ResNets/47 - הכול ביחד — מקרה בוחן ולולאה מלאה|מקרה בוחן ולולאה מלאה]]: איך מאמנים את הרשת שכתבנו כאן.
- [[ז - רשתות קונבולוציה/31 - CNN בקוד — מ-NumPy ועד CIFAR-10|CNN בקוד]]: ‏CIFAR-10 עם רשת פשוטה, להשוואה.
- [[ז - רשתות קונבולוציה/32 - ארכיטקטורות מפורסמות ומה הלאה#7.8 דף נוסחאות|דף הנוסחאות של רשתות קונבולוציה]]: הנושא הקודם באותו מבנה.
